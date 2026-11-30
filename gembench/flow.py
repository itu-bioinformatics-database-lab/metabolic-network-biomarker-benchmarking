"""Where is the information lost? A three-link analysis of the path transcriptome -> model -> scores -> metabolome.

A  COVERAGE (both directions)
   forward  (infoflow.py): share of the transcriptomic signal that reaches model genes, reaction weights, optimal solutions.
   reverse  (here): share of the measured metabolite change (|rank-biserial|) that survives each step towards the model:
            identified -> found in the model -> has an exchange reaction -> producible under the medium (= scored), and the
            share of the transcriptomic signal on the genes of the reactions around the scored metabolites.
   taxonomy : for every measured metabolite, the step at which it is lost (written per cohort x model).
B  TRANSMISSION: does expression actually drive the scores? (primary model, TIMBR-AC / E-TIMBR / TAMBOOR)
   ablation : the reaction fold changes are permuted among the reactions that have a gene rule (same distribution of
              weights, wrong reactions) and the scores are recomputed (5 permutations). Network dominance =
              Spearman(real scores, scores with scrambled expression); near 1 means the network, not the data, sets the score.
   attribution: the LP objective is sum_j w_j v_j, so the score numerator C - D = sum_j (w_j^C v_j^C - w_j^D v_j^D) is split
              exactly over reactions and (equally over the genes of each reaction's rule) over genes. Effective number of
              reactions / genes = exp(Shannon entropy of the absolute contributions).
   alternative optima: the range of the internal flux sum (E-TIMBR measure) over all flux solutions with the optimal cost
              (objective constrained to <= optimum x (1 + 1e-6)); an E-TIMBR score whose range spans zero has an arbitrary sign.
C  RECEPTION: do the genes that drive a score relate to that metabolite in the same individuals?
   driver coupling: strongest |Spearman| between the metabolite level and the expression of its 10 top driver genes,
              against random sets of 10 genes (paired data; 5% expected by chance).
   distance : reaction graph without currency metabolites (the 1% most connected metabolites); for every metabolite the
              mean |moderated t| of the genes on reactions within network distance d (d = 1..4) of it, related to the size of
              its measured change (Spearman over metabolites), i.e. does local transcriptional change predict metabolite change,
              and does that weaken with distance?"""
from __future__ import print_function
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from . import gem, expr, lpmethods as lp, bench


# ------------------------------------------------------------------ A  reverse coverage + taxonomy
STEP_ORDER = ["unidentified feature", "not in model (or ambiguous / conflicting)", "in model, no exchange reaction",
              "exchange reaction, not producible under the medium", "duplicate of a better-supported name", "scored (accepted)"]


def taxonomy(aud, idx, M):
    ex_all = idx.exchange_of(M, list(np.where(M.is_exchange)[0]))
    out = []
    for _, r in aud.iterrows():
        st = r["status"]
        sp = str(r.get("species", "") or "")
        if st == "unidentified feature":
            cat = STEP_ORDER[0]
        elif st == "accepted":
            cat = STEP_ORDER[5]
        elif st.startswith("duplicate"):
            cat = STEP_ORDER[4]
        elif not sp or st in ("not in model", "ambiguous", "conflict") or st.startswith("skeleton"):
            cat = STEP_ORDER[1]
        elif sp not in ex_all:
            cat = STEP_ORDER[2]
        else:
            cat = STEP_ORDER[3]
        out.append(cat)
    return out


def _stats(v):
    v = np.abs(np.asarray(v, dtype=float))
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), "entropy": bench.norm_entropy(v) if len(v) > 1 else np.nan,
            "gini": bench.gini(v) if len(v) > 1 else np.nan, "total": float(v.sum())}


def reverse_flow(ck, name, aud, ref, idx, M, g2s, de):
    a = aud.copy()
    rb = ref.set_index("measured_name")["rank_biserial"]
    use = ref.set_index("measured_name")["usable"]
    a = a[a["measured_name"].map(use).fillna(False).astype(bool)].copy()
    a["abs_rb"] = np.abs(a["measured_name"].map(rb).astype(float))
    a["category"] = taxonomy(a, idx, M)
    tot = a["abs_rb"].sum()
    steps = [("1 measured (usable)", np.ones(len(a), bool)),
             ("2 identified", a["category"] != STEP_ORDER[0]),
             ("3 found in model", a["category"].isin(STEP_ORDER[2:])),
             ("4 has exchange reaction", a["category"].isin(STEP_ORDER[3:])),
             ("5 scored (producible, accepted)", a["category"] == STEP_ORDER[5])]
    rows = []
    for lab, m in steps:
        s = _stats(a.loc[m, "abs_rb"])
        rows.append(dict({"cohort": ck, "model": name, "stage": lab, "share_of_metabolomic_signal": s["total"] / tot if tot else np.nan}, **s))
    # transcriptomic signal on the genes around the scored metabolites
    acc = a[a["category"] == STEP_ORDER[5]]
    rx = set()
    for sp in acc["species"]:
        if sp in idx.species:
            for i in idx.species[sp]["mets"]:
                rx |= set(M.S[i, :].nonzero()[1].tolist())
    cols = set()
    for j in rx:
        for g in gem.gpr_genes(M.gpr[j]):
            if g in g2s:
                cols.add(g2s[g])
    t = de["t"].abs()
    model_cols = set(g2s.values()) & set(t.index)
    near = cols & set(t.index)
    rows.append({"cohort": ck, "model": name, "stage": "6 transcriptome on genes around scored metabolites",
                 "share_of_metabolomic_signal": np.nan, "n": len(near),
                 "share_of_transcriptomic_signal": float(t.loc[sorted(near)].sum() / t.sum()) if len(near) else 0.0,
                 "share_of_model_gene_signal": float(t.loc[sorted(near)].sum() / t.loc[sorted(model_cols)].sum()) if model_cols else np.nan,
                 "share_of_genes": len(near) / float(len(t))})
    tax = a.groupby("category").agg(metabolites=("measured_name", "count"), signal=("abs_rb", "sum")).reindex(STEP_ORDER).fillna(0)
    tax["share_of_metabolites"] = tax["metabolites"] / max(len(a), 1)
    tax["share_of_metabolomic_signal"] = tax["signal"] / tot if tot else np.nan
    tax = tax.reset_index().rename(columns={"index": "category"})
    tax.insert(0, "model", name)
    tax.insert(0, "cohort", ck)
    return rows, tax, a[["cohort", "model", "measured_name", "category", "abs_rb"]]


# ------------------------------------------------------------------ B  ablation and attribution (LP workers)
def _scores_from_rows(rows):
    out = {}
    for k, nm in (("objective", "TIMBR-AC"), ("sum_internal", "E-TIMBR"), ("n_active", "TAMBOOR")):
        s = {}
        for r in rows:
            c, d = r["%s_control" % k], r["%s_disease" % k]
            s[r["rxn"]] = float(lp.production_score(c, d)) if np.isfinite(c) and np.isfinite(d) else np.nan
        out[nm] = s
    return out


def scramble_fc(M, fc, rng):
    has = np.array([bool(str(r).strip()) for r in M.gpr]) & ~M.is_exchange
    f = fc.copy()
    f[has] = rng.permutation(fc[has])
    return f


def worker_ablation(cf, relax, fc, tasks, seeds):
    """Scores with the reaction fold changes permuted among gene-rule reactions, once per seed."""
    M = lp._load(cf)
    base = np.ones(len(M.rxn_ids))
    base[M.is_exchange] = 2.0
    out = []
    for sd in seeds:
        f = scramble_fc(M, np.asarray(fc, dtype=float), np.random.default_rng(sd))
        rows, _ = lp.worker_demand(cf, "ac", relax, base * f, base / f, tasks)
        out.append((sd, _scores_from_rows(rows)))
    return out


def internal_range(E, j, required, rel_tol=1e-6):
    """Optimal demand solution, then min/max of the internal flux sum over all solutions with the optimal cost."""
    import highspy
    L, h = E.L, E.h
    f, b = int(L.fwd[j]), int(L.bwd[j])
    h.changeColBounds(f, float(required), float(max(L.col_ub[f], required)))
    E._run()
    if not E._status_ok():
        h.changeColBounds(f, float(L.col_lb[f]), float(L.col_ub[f]))
        return None
    opt = float(h.getInfo().objective_function_value)
    x0 = np.asarray(h.getSolution().col_value, dtype=float)
    nz = np.where(E.cost != 0)[0].astype(np.int32)
    h.addRow(-highspy.kHighsInf, opt + rel_tol * max(1.0, abs(opt)), len(nz), nz, E.cost[nz].astype(float))
    r = np.array([h.getNumRow() - 1], dtype=np.int32)
    internal = (~E.is_ex_col).astype(float)
    h.changeColsCost(L.n_col, E.idx, internal)
    res = []
    for sense in (highspy.ObjSense.kMinimize, highspy.ObjSense.kMaximize):
        h.changeObjectiveSense(sense)
        E._run()
        res.append(float(h.getInfo().objective_function_value) if E._status_ok() else np.nan)
    h.changeObjectiveSense(highspy.ObjSense.kMinimize)
    h.deleteRows(1, r)
    h.changeColsCost(L.n_col, E.idx, E.cost)
    h.changeColBounds(f, float(L.col_lb[f]), float(L.col_ub[f]))
    return {"objective": opt, "x": x0, "internal_at_solution": float(x0[~E.is_ex_col].sum()),
            "internal_min": res[0], "internal_max": res[1]}


def worker_attribution(cf, relax, wc, wd, tasks, gene_cols_of_rxn, top=10):
    """Exact split of C - D over reactions and genes, effective numbers, and the E-TIMBR range at the optimum."""
    M = lp._load(cf)
    E = lp.Engine(M, "ac", relax)
    res = {}
    for cond, w in (("C", wc), ("D", wd)):
        E.set_cost(np.asarray(w, dtype=float)[E.L.rxn])
        for j, mx in tasks:
            r = internal_range(E, int(j), lp.AC_FRACTION * mx)
            if r is not None:
                contrib = np.zeros(len(M.rxn_ids))
                np.add.at(contrib, E.L.rxn, E.cost * r["x"])
                r["contrib"] = contrib
                del r["x"]
            res[(j, cond)] = r
    out = []
    for j, _ in tasks:
        rc, rd = res[(j, "C")], res[(j, "D")]
        row = {"rxn": int(j)}
        if rc is None or rd is None:
            out.append(row)
            continue
        d = rc["contrib"] - rd["contrib"]
        ad = np.abs(d)
        tot = ad.sum()
        g = {}
        nogene = 0.0
        for k in np.nonzero(ad > 1e-12)[0]:
            cols = gene_cols_of_rxn.get(int(k), [])
            if cols:
                for c in cols:
                    g[c] = g.get(c, 0.0) + d[k] / len(cols)
            else:
                nogene += ad[k]
        gv = np.abs(np.array(list(g.values()))) if g else np.array([])

        def eff(v):
            v = v[v > 0]
            if not len(v):
                return 0.0
            p = v / v.sum()
            return float(np.exp(-(p * np.log(p)).sum()))
        topg = sorted(g.items(), key=lambda t: -abs(t[1]))[:top]
        ic = (rc["internal_min"], rc["internal_max"])
        idd = (rd["internal_min"], rd["internal_max"])
        lo = (ic[0] - idd[1]) / (ic[0] + idd[1]) if (ic[0] + idd[1]) > 0 else np.nan
        hi = (ic[1] - idd[0]) / (ic[1] + idd[0]) if (ic[1] + idd[0]) > 0 else np.nan
        row.update({"C": rc["objective"], "D": rd["objective"], "reactions_contributing": int((ad > 1e-12).sum()),
                    "effective_reactions": eff(ad), "genes_contributing": len(g), "effective_genes": eff(gv),
                    "share_without_gene": float(nogene / tot) if tot > 0 else np.nan,
                    "top_genes": ";".join(c for c, _ in topg),
                    "etimbr_at_solution": float(lp.production_score(rc["internal_at_solution"], rd["internal_at_solution"])),
                    "etimbr_min": lo, "etimbr_max": hi,
                    "etimbr_sign_ambiguous": bool(np.isfinite(lo) and np.isfinite(hi) and lo < -1e-9 and hi > 1e-9)})
        out.append(row)
    return out


# ------------------------------------------------------------------ C  reception
def driver_coupling(Xg, Xl, table, rng, n_draw=1000):
    """table: rows with measured_name and top_genes; returns per-metabolite coupling of driver genes vs random genes."""
    cols = list(Xg.columns)
    pos = dict((c, i) for i, c in enumerate(cols))
    G = Xg.values.astype(float)
    Gr = np.apply_along_axis(rankdata, 0, G)
    Gr = (Gr - Gr.mean(0)) / np.where(Gr.std(0) > 0, Gr.std(0), 1.0)
    out = []
    for _, r in table.iterrows():
        genes = [g for g in str(r.get("top_genes", "") or "").split(";") if g in pos]
        v = Xl[r["measured_name"]].values.astype(float)
        ok = np.isfinite(v)
        if len(genes) < 2 or ok.sum() < 10:
            out.append({"measured_name": r["measured_name"], "driver_genes": len(genes), "max_abs_rho": np.nan, "p_vs_random": np.nan})
            continue
        z = rankdata(v[ok])
        z = (z - z.mean()) / z.std()
        allr = np.abs(Gr[ok].T @ z) / ok.sum()
        obs = float(allr[[pos[g] for g in genes]].max())
        draws = np.array([allr[rng.choice(len(cols), len(genes), replace=False)].max() for _ in range(n_draw)])
        out.append({"measured_name": r["measured_name"], "driver_genes": len(genes), "max_abs_rho": obs,
                    "p_vs_random": float((1 + np.sum(draws >= obs - 1e-12)) / (1.0 + n_draw))})
    return pd.DataFrame(out)


def reaction_graph(M, currency_quantile=0.99):
    """Reaction adjacency through shared metabolites, without the most connected (currency) metabolites."""
    import scipy.sparse as sp
    S = (M.S != 0).astype(np.int8).tocsr()
    deg = np.asarray(S.sum(axis=1)).ravel()
    thr = np.quantile(deg[deg > 0], currency_quantile)
    keep = deg <= thr
    Sk = S[keep, :]
    A = (Sk.T @ Sk).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    D = sp.diags((~M.is_exchange).astype(float))             # exchanges are not paths
    A = (D @ A @ D).tocsr()
    A.eliminate_zeros()
    return A, keep


def distance_profile(M, A, species_mets, rxn_abs_t, max_d=4):
    """Mean |t| of the gene-rule reactions at network distance exactly d (shells) and within d (balls) of a metabolite."""
    start = set()
    for i in species_mets:
        start |= set(M.S[i, :].nonzero()[1].tolist())
    start = [j for j in start if not M.is_exchange[j]]
    if not start:
        return None
    dist = {j: 1 for j in start}
    frontier = list(start)
    for d in range(2, max_d + 1):
        nxt = []
        for j in frontier:
            for k in A.indices[A.indptr[j]:A.indptr[j + 1]]:
                if k not in dist:
                    dist[k] = d
                    nxt.append(k)
        frontier = nxt
    out = {}
    for d in range(1, max_d + 1):
        shell = [j for j, dd in dist.items() if dd == d and np.isfinite(rxn_abs_t[j])]
        ball = [j for j, dd in dist.items() if dd <= d and np.isfinite(rxn_abs_t[j])]
        out["shell%d" % d] = float(np.mean(rxn_abs_t[shell])) if shell else np.nan
        out["ball%d" % d] = float(np.mean(rxn_abs_t[ball])) if ball else np.nan
        out["n_ball%d" % d] = len(ball)
    return out


def reaction_abs_t(M, g2s, de):
    t = de["t"].abs().to_dict()
    out = np.full(len(M.rxn_ids), np.nan)
    for j, rule in enumerate(M.gpr):
        v = [t[g2s[g]] for g in gem.gpr_genes(rule) if g in g2s and g2s[g] in t]
        if v:
            out[j] = float(np.mean(v))
    return out
