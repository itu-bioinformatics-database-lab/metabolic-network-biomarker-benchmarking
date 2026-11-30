"""Analyses that use the pairing of omics measured in the SAME individuals (row i of the gene table and row i of the
metabolite table come from one person or one specimen).

P1  Individual-level GEM predictions. For every individual i, TIMBR-AC weights are computed from that individual's
    expression against the control-group mean (for a control individual: the mean of the other controls, leave-one-out) (reaction fold change = GPR value of individual i / GPR value of the
    control mean), and the same LP as in the group analysis gives a production score s_i,m = (C - D)/(C + D) for each
    metabolite m (objective -> TIMBR-AC, internal flux -> E-TIMBR, active reactions -> TAMBOOR). Agreement with the
    measured level of m in the same individual: Spearman over individuals, (a) all individuals, (b) cases only.
P2  Pairing-shuffle null. The metabolite table is permuted between individuals WITHIN each group (cases with cases,
    controls with controls). This keeps every distribution and the group structure and destroys only the link between
    a person's transcriptome and the same person's metabolome; only paired data allow this control.
P3  Data-driven ceiling. Each metabolite's level is predicted from the same individuals' transcriptome: among the 5,000
    most variable genes, the k most correlated with the metabolite (k in 5/10/20/50, chosen by inner cross-validation) are
    selected inside each training fold and a ridge regression is fitted on them (penalty by efficient leave-one-out); outer 10-fold cross-validation repeated 3 times;
    out-of-fold Spearman. It is trained on metabolomics of other individuals of the same cohort, so it measures
    learnable information, not a target for knowledge-based methods (which never see metabolomics).
    The out-of-fold predictions also give a
    group-level ceiling: their case-control rank-biserial is compared with the measured one exactly like a GEM score.
    Null: the same procedure after the within-group pairing shuffle (20 shuffles).
P4  Mechanistic ceiling. For each mapped metabolite, the strongest |Spearman| between its level and the expression of
    the genes catalysing reactions that involve it, against random gene sets of the same size (1,000 draws)."""
from __future__ import print_function
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from . import gem, expr, lpmethods as lp, bench


def _rank_cols(A):
    A = A.astype(float)
    R = np.full(A.shape, np.nan)
    for j in range(A.shape[1]):
        ok = np.isfinite(A[:, j])
        if ok.any():
            R[ok, j] = rankdata(A[ok, j])
    return R


def colwise_spearman(S, L):
    """Spearman between matching columns of S and L (rows = individuals), NaN-aware."""
    out = np.full(S.shape[1], np.nan)
    for j in range(S.shape[1]):
        a, b = S[:, j], L[:, j]
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 8 and np.std(a[ok]) > 0 and np.std(b[ok]) > 0:
            out[j] = spearmanr(a[ok], b[ok])[0]
    return out


def shuffle_within(y, rng):
    idx = np.arange(len(y))
    for g in (True, False):
        w = np.where(y == g)[0]
        idx[w] = rng.permutation(w)
    return idx


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.any():
        pv = p[ok]
        o = np.argsort(pv)
        r = pv[o] * len(pv) / np.arange(1, len(pv) + 1)
        r = np.minimum.accumulate(r[::-1])[::-1]
        qq = np.empty_like(pv)
        qq[o] = np.minimum(r, 1.0)
        q[ok] = qq
    return q


def adjusted_effect(Xl, y, cov):
    """Covariate-adjusted case-control effect per metabolite: OLS of the rank-based inverse-normal transformed level on
    case status + covariates (age, sex, PMI, APOE e4; missing covariates imputed by the median). Returns the t value of
    case status (positive = higher in cases)."""
    from scipy.stats import norm
    C = cov[[c for c in ("age", "sex_male", "pmi", "apoe_e4") if c in cov.columns]].apply(pd.to_numeric, errors="coerce")
    C = C.loc[:, C.notna().mean() > 0.5]
    C = C.fillna(C.median())
    C = C.loc[:, C.std() > 0]
    Z = (C - C.mean()) / C.std()
    D = np.column_stack([np.ones(len(y)), y.astype(float), Z.values]) if Z.shape[1] else np.column_stack([np.ones(len(y)), y.astype(float)])
    out = np.full(Xl.shape[1], np.nan)
    for j in range(Xl.shape[1]):
        v = Xl.iloc[:, j].values.astype(float)
        ok = np.isfinite(v)
        if ok.sum() < D.shape[1] + 5:
            continue
        r = rankdata(v[ok])
        t = norm.ppf((r - 0.375) / (ok.sum() + 0.25))
        Dk = D[ok]
        beta, res, rank, _ = np.linalg.lstsq(Dk, t, rcond=None)
        dof = ok.sum() - Dk.shape[1]
        sigma2 = float(np.sum((t - Dk @ beta) ** 2) / dof)
        cov_b = sigma2 * np.linalg.pinv(Dk.T @ Dk)
        out[j] = beta[1] / np.sqrt(cov_b[1, 1]) if cov_b[1, 1] > 0 else np.nan
    return out, list(Z.columns)


# ------------------------------------------------------------------ P1 worker
def worker_individual(cf, relax, g2s, mean_control, samples, tasks):
    """samples: list of (sample index, {expression column: log2 value}); tasks: [(rxn, maxsec)].
    Returns rows (sample, rxn, objective/sum_internal/n_active for control and disease weights)."""
    M = lp._load(cf)
    E = lp.Engine(M, "ac", relax)
    trees = [expr.parse_gpr(r) for r in M.gpr]          # parsed once (identical to expr.ac_weights, which parses per call)
    lc = dict((g, 2.0 ** mean_control[sy]) for g, sy in g2s.items())
    a = np.array([expr.eval_minmax(t, lc) if t is not None else np.nan for t in trees])
    base = np.ones(len(M.rxn_ids))
    base[M.is_exchange] = 2.0
    out = []
    for item in samples:
        si, prof = item[0], item[1]
        a_i = a
        if len(item) > 2 and item[2] is not None:     # control individual: reference = mean of the OTHER controls
            lc_i = dict((g, 2.0 ** item[2][sy]) for g, sy in g2s.items())
            a_i = np.array([expr.eval_minmax(t, lc_i) if t is not None else np.nan for t in trees])
        ld = dict((g, 2.0 ** prof[sy]) for g, sy in g2s.items())
        b = np.array([expr.eval_minmax(t, ld) if t is not None else np.nan for t in trees])
        fc = np.ones(len(M.rxn_ids))
        ok = np.isfinite(a_i) & np.isfinite(b) & (a_i > 0) & (b > 0)
        fc[ok] = b[ok] / a_i[ok]
        wc, wd = base * fc, base / fc
        res = {}
        for cond, w in (("control", wc), ("disease", wd)):
            E.set_cost(np.asarray(w, dtype=float)[E.L.rxn])
            for j, mx in tasks:
                r = E.demand(int(j), lp.AC_FRACTION * mx, False)
                res[(j, cond)] = r
        for j, _ in tasks:
            rc, rd = res[(j, "control")], res[(j, "disease")]
            row = {"sample": si, "rxn": int(j)}
            for k in ("objective", "sum_internal", "n_active"):
                row[k + "_control"] = np.nan if rc is None else rc[k]
                row[k + "_disease"] = np.nan if rd is None else rd[k]
            out.append(row)
    return out


def individual_scores(rows, samples, rxns):
    t = pd.DataFrame(rows)
    out = {}
    for k, name in (("objective", "TIMBR-AC"), ("sum_internal", "E-TIMBR"), ("n_active", "TAMBOOR")):
        c, d = t[k + "_control"].values.astype(float), t[k + "_disease"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.where((c + d) != 0, (c - d) / (c + d), 0.0)
        s[~(np.isfinite(c) & np.isfinite(d))] = np.nan
        t[name] = s
        out[name] = t.pivot_table(index="sample", columns="rxn", values=name, dropna=False).reindex(index=list(samples), columns=rxns).values
    return out


def evaluate_individual(S, L, y, n_shuffle, rng):
    """S, L: individuals x metabolites (scores, measured levels). Returns per-metabolite table and summary."""
    res = {}
    for subset, mask in (("all individuals", np.ones(len(y), bool)), ("cases only", y.astype(bool))):
        s, l, yy = S[mask], L[mask], y[mask]
        rho = colwise_spearman(s, l)
        null_med, null_all = [], []
        Lr = l.copy()
        for _ in range(n_shuffle):
            idx = shuffle_within(yy, rng) if subset == "all individuals" else rng.permutation(len(yy))
            r0 = colwise_spearman(s, Lr[idx])
            null_med.append(np.nanmedian(r0))
            null_all.append(r0)
        null_all = np.array(null_all)
        p = np.array([(1 + np.sum(np.abs(null_all[:, j]) >= abs(rho[j]) - 1e-12)) / (1.0 + n_shuffle) if np.isfinite(rho[j]) else np.nan
                      for j in range(len(rho))])
        q = bh(p)
        med = np.nanmedian(rho) if np.isfinite(rho).any() else np.nan
        null_med = np.array(null_med)
        res[subset] = {"rho": rho, "p": p, "q": q, "median_rho": med,
                       "null_median_mean": float(np.nanmean(null_med)), "null_median_sd": float(np.nanstd(null_med)),
                       "p_median": float((1 + np.sum(np.abs(null_med) >= abs(med) - 1e-12)) / (1.0 + len(null_med))) if med == med else np.nan,
                       "n_q10": int(np.nansum(q < 0.10)), "n": int(mask.sum())}
    return res


# ------------------------------------------------------------------ P3 data-driven ceiling
def _fit_predict(Xtr, ytr, Xte, k, alphas):
    from sklearn.linear_model import RidgeCV
    v = (ytr - ytr.mean()) / ytr.std()
    r = np.abs(Xtr.T @ v) / len(ytr)
    sel = np.argsort(-r)[:k]
    return RidgeCV(alphas=alphas).fit(Xtr[:, sel], ytr).predict(Xte[:, sel])


def _oof_screened(X, Y, y, rs, n_folds, n_repeats, k_grid=(5, 10, 20, 50)):
    """Out-of-fold predictions. Inside each training fold the number of genes k is chosen by an inner 3-fold
    cross-validation; the k genes most correlated with the metabolite (in the training rows only) are then used in a
    ridge regression (penalty by efficient leave-one-out). Nothing from the test fold is used for any choice."""
    from sklearn.model_selection import StratifiedKFold, KFold
    alphas = np.logspace(-2, 4, 25)
    acc, cnt = np.zeros(Y.shape), np.zeros(Y.shape)
    for rep in range(n_repeats):
        cv = StratifiedKFold(n_folds, shuffle=True, random_state=(rs + rep) % (2 ** 31))
        for tr, te in cv.split(X, y):
            mu, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1.0
            Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            for j in range(Y.shape[1]):
                yt = Y[tr, j]
                ok = np.isfinite(yt)
                if ok.sum() < 15 or np.std(yt[ok]) == 0:
                    continue
                Xo, yo = Xtr[ok], yt[ok]
                inner = KFold(3, shuffle=True, random_state=(rs + 17 * rep + j) % (2 ** 31))
                score = {}
                for k in k_grid:
                    pr = np.zeros(len(yo))
                    for a, b in inner.split(Xo):
                        if np.std(yo[a]) == 0:
                            continue
                        pr[b] = _fit_predict(Xo[a], yo[a], Xo[b], k, alphas)
                    score[k] = np.corrcoef(pr, yo)[0, 1] if np.std(pr) > 0 else -1.0
                kbest = max(k_grid, key=lambda k: (np.nan_to_num(score[k], nan=-1.0), -k))
                acc[te, j] += _fit_predict(Xo, yo, Xte, kbest, alphas)
                cnt[te, j] += 1
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)


def ridge_ceiling(Xg, Lm, y, seed, n_repeats=3, n_folds=10, n_null=20, n_genes=5000):
    X = Xg.values.astype(float)
    v = np.nanvar(X, axis=0)
    X = X[:, np.argsort(-v)[:min(n_genes, X.shape[1])]]
    Y = Lm.astype(float)
    P = _oof_screened(X, Y, y, seed, n_folds, n_repeats)
    rho = colwise_spearman(P, Y)
    rng = np.random.default_rng(seed)
    nulls = []
    for b in range(n_null):
        idx = shuffle_within(y, rng)
        Yb = Y[idx]
        nulls.append(colwise_spearman(_oof_screened(X, Yb, y, seed + 1000 + b, n_folds, 1), Yb))
    nulls = np.array(nulls)
    pooled = nulls[np.isfinite(nulls)]
    p = np.array([(1 + np.sum(pooled >= r - 1e-12)) / (1.0 + len(pooled)) if np.isfinite(r) else np.nan for r in rho])
    return P, rho, p, nulls


# ------------------------------------------------------------------ P4 mechanistic ceiling
def enzyme_genes(M, g2s, species_mets):
    """expression columns of genes on reactions that involve any compartment form of the species."""
    rx = set()
    for i in species_mets:
        rx |= set(M.S[i, :].nonzero()[1].tolist())
    cols = set()
    for j in rx:
        for g in gem.gpr_genes(M.gpr[j]):
            if g in g2s:
                cols.add(g2s[g])
    return sorted(cols)


def mechanistic_ceiling(Xg, lev, gene_sets, rng, n_draw=1000):
    cols = list(Xg.columns)
    pos = dict((c, i) for i, c in enumerate(cols))
    Xr = _rank_cols(Xg.values.astype(float))
    Xr = (Xr - Xr.mean(0)) / np.where(Xr.std(0) > 0, Xr.std(0), 1.0)
    rows = []
    for name, (v, gs) in zip(lev.keys(), [(lev[k], gene_sets[k]) for k in lev]):
        ok = np.isfinite(v)
        if ok.sum() < 10 or not gs:
            rows.append({"metabolite": name, "n_enzyme_genes": len(gs), "max_abs_rho": np.nan, "p_vs_random_genes": np.nan})
            continue
        r = rankdata(v[ok])
        r = (r - r.mean()) / r.std()
        allr = (Xr[ok].T @ r) / ok.sum()                    # Spearman with every gene (rank Pearson)
        idx = [pos[g] for g in gs if g in pos]
        obs = float(np.nanmax(np.abs(allr[idx])))
        draws = np.array([np.nanmax(np.abs(allr[rng.choice(len(cols), len(idx), replace=False)])) for _ in range(n_draw)])
        rows.append({"metabolite": name, "n_enzyme_genes": len(idx), "max_abs_rho": obs,
                     "p_vs_random_genes": float((1 + np.sum(draws >= obs - 1e-12)) / (1.0 + n_draw))})
    return pd.DataFrame(rows)
