"""Disease-group analyses (added on top of the main benchmark; nothing in the main benchmark is changed).

1. Disease groups. Each cohort is assigned to 'neurological', 'cancer' or 'other' from its name (cancer keywords are
   checked first, so e.g. glioma counts as cancer), or from datasets/disease_groups.csv (columns cohort,group) or the
   --groups option, which take precedence. The assignment is written to S2_disease_groups.csv.

2. Group-stratified pooling. The concordance of every model x method x variant x metric is pooled within each group
   exactly as in the main meta-analysis (cohorts sharing control samples are first averaged into one family on the
   Fisher-z scale; random effects, Hartung-Knapp interval). A group with one independent family gives that family's
   estimate, flagged 'single family'. Neurological vs cancer: difference of the pooled Fisher-z values,
   z = (z1 - z2) / sqrt(se1^2 + se2^2), t reference distribution with min(k1, k2) - 1 degrees of freedom; only tested
   when both groups have at least two independent families.

3. Pairwise cohort analyses, for every ordered pair A -> B (A != B), in the shared model universe of B's mapped
   metabolites (joined through the model species, so different platform names do not matter):
   - measured replication: Spearman(rank-biserial in A, rank-biserial in B) over species measured in both. This is
     the ceiling for any marker transfer between the two cohorts.
   - predicted transfer: Spearman(score computed from A's transcriptome, rank-biserial in B), with permutation p;
     next to it the own-cohort value Spearman(score of B, rank-biserial in B).
   - top-k direction transfer: share of A's k highest-|score| metabolites whose predicted sign matches the measured
     sign in B; permutation null (scores shuffled over the universe).
   - classification transfer (primary model): cross-validated AUC in B of a logistic regression on B's metabolomics
     restricted to (i) A's top-k predicted markers, (ii) B's own top-k predicted markers, (iii) A's top-k MEASURED
     markers (largest |rank-biserial| in A), against (iv) random k-sets of the same universe (empirical p).
   Shared control samples (identical control rows in both cohorts' metabolomics) would make A and B look alike by
   construction and would leak information in (iii). For such pairs the shared controls are split at random into two
   disjoint halves, one used only for A and one only for B, in every quantity that uses metabolomics of both cohorts
   (measured replication: averaged over repeated splits; classification: one fixed split for all marker sets, plus
   the spread of (iii) over repeated splits). Predicted markers use no metabolomics of A.

4. Within-group vs cross-group transfer. Statistic: mean Fisher-z of predicted-transfer rho over within-group pairs
   minus that over cross-group pairs (neurological/cancer only). Exact permutation test over all relabellings of the
   cohorts that keep the group sizes (random 10,000 if there are more), i.e. the cohort, not the pair, is the unit."""
from __future__ import print_function
import os, re, math, itertools, logging
import numpy as np
import pandas as pd
from scipy import stats
from . import bench
LOG = logging.getLogger("gembench")

CANCER = ("cancer", "carcin", "tumor", "tumour", "oma", "brca", "coad", "colon", "colorect", "crc", "rcc", "renal", "kidney",
          "pdac", "pancrea", "prost", "lung", "luad", "lusc", "liver", "hcc", "gastric", "stad", "glioma", "gbm", "leuk",
          "ovar", "endomet", "bladder", "thyroid", "breast", "hnsc", "esca", "skcm")
NEURO = ("alzheimer", "alz", "mci", "dement", "parkinson", "neuro", "brain", "rosmap", "adni", "huntington", "sclerosis",
         "ftd", "lbd", "epilep", "schizo", "autism", "als")
NEURO_TOKENS = {"ad", "adplus", "pd", "ms", "hd", "mci", "psp", "pa", "ftd", "lbd", "dlb"}


def guess_group(name):
    s = str(name).lower()
    if any(k in s for k in CANCER):
        return "cancer"
    toks = set(t for t in re.split(r"[^a-z0-9]+", s) if t)
    if toks & NEURO_TOKENS or any(k in s for k in NEURO) or re.match(r"^(ad|mci)(\b|[_\-+\d]|plus)", s):
        return "neurological"
    return "other"


def assign_groups(cohorts, datasets_dir, cli=""):
    g = dict((ck, guess_group(ck)) for ck in cohorts)
    src = dict((ck, "name") for ck in cohorts)
    f = os.path.join(datasets_dir, "disease_groups.csv")
    if os.path.isfile(f):
        t = pd.read_csv(f, dtype=str)
        for ck, grp in zip(t.iloc[:, 0], t.iloc[:, 1]):
            for k in cohorts:
                if k.lower() == str(ck).strip().lower():
                    g[k], src[k] = str(grp).strip().lower(), "disease_groups.csv"
    for part in [p for p in str(cli or "").split(",") if "=" in p]:
        ck, grp = part.split("=", 1)
        for k in cohorts:
            if k.lower() == ck.strip().lower():
                g[k], src[k] = grp.strip().lower(), "--groups"
    for k in g:
        if g[k].startswith("neuro"):
            g[k] = "neurological"
    return g, pd.DataFrame([{"cohort": k, "group": g[k], "assigned_by": src[k]} for k in sorted(cohorts)])


# ------------------------------------------------------------------ 2. group-stratified pooling
def _pool(df, metric):
    """Same pooling as the main meta-analysis, also returning Fisher-z, SE and df."""
    g = df.dropna(subset=[metric]).groupby("family").agg(z=(metric, lambda x: float(np.mean(np.arctanh(np.clip(x, -0.999, 0.999))))),
                                                           n=("n", "mean"))
    if not len(g):
        return {"k": 0}
    out = bench.meta_random(np.tanh(g["z"].values), g["n"].values)
    k = out.get("k", 0)
    if k:
        z = np.arctanh(np.clip(np.tanh(g["z"].values), -0.999999, 0.999999))
        v = 1.06 / (g["n"].values - 3.0)
        wr = 1.0 / (v + out.get("tau2", 0.0))
        zr = float(np.sum(wr * z) / np.sum(wr))
        se = math.sqrt(max(np.sum(wr * (z - zr) ** 2) / ((k - 1) * np.sum(wr)), 1e-12)) if k > 1 else math.sqrt(1.0 / np.sum(wr))
        out.update({"z": zr, "se": se, "df": k - 1})
    out["families"] = ";".join(sorted(g.index.astype(str)))
    return out


def group_meta(conc, groups):
    rows, tests = [], []
    c = conc[~conc["variant"].astype(str).str.startswith("swap:")].copy()
    c["group"] = c["cohort"].map(groups)
    for (name, m, var), grp in c.groupby(["model", "method", "variant"]):
        for metric in ("rho_signed", "rho_abs"):
            if metric not in grp or not grp[metric].notna().any():
                continue
            res = {}
            for gname in ("neurological", "cancer"):
                gg = grp[grp["group"] == gname]
                if not len(gg) or not gg[metric].notna().any():
                    continue
                r = _pool(gg, metric)
                r.update({"model": name, "method": m, "variant": var, "metric": metric, "group": gname,
                          "cohorts": int(gg[metric].notna().sum()), "note": "single family (not a pooled estimate)" if r.get("k") == 1 else ""})
                rows.append(r)
                res[gname] = r
            a, b = res.get("neurological"), res.get("cancer")
            if a and b and a.get("k", 0) >= 2 and b.get("k", 0) >= 2:
                d = (a["z"] - b["z"]) / math.sqrt(a["se"] ** 2 + b["se"] ** 2)
                dfree = min(a["k"], b["k"]) - 1
                tests.append({"model": name, "method": m, "variant": var, "metric": metric, "rho_neurological": a["rho_pooled"],
                              "rho_cancer": b["rho_pooled"], "k_neurological": a["k"], "k_cancer": b["k"], "t": d, "df": dfree,
                              "p_difference": float(2 * stats.t.sf(abs(d), dfree))})
            elif a and b:
                tests.append({"model": name, "method": m, "variant": var, "metric": metric, "rho_neurological": a.get("rho_pooled"),
                              "rho_cancer": b.get("rho_pooled"), "k_neurological": a.get("k"), "k_cancer": b.get("k"),
                              "t": np.nan, "df": np.nan, "p_difference": np.nan,
                              "note": "not testable: a group has fewer than two independent families"})
    return pd.DataFrame(rows), pd.DataFrame(tests)


# ------------------------------------------------------------------ 3. pairwise analyses
def _row_keys(X):
    V = np.asarray(X, dtype=float)
    return [hash(tuple(np.round(r, 6))) for r in np.where(np.isfinite(V), V, -999.0)]


def shared_controls(ca, cb):
    """Indices (in A and in B) of control rows that are identical in both metabolomics tables."""
    common = [c for c in ca["Xr"].columns if c in set(cb["Xr"].columns)]      # rows compared on the shared metabolites
    if len(common) < 5:
        return np.array([], dtype=int), np.array([], dtype=int)
    ka, kb = _row_keys(ca["Xr"][common].values), _row_keys(cb["Xr"][common].values)
    ya, yb = ca["ym"], cb["ym"]
    pos_b = {}
    for j, k in enumerate(kb):
        if not yb[j]:
            pos_b.setdefault(k, []).append(j)
    ia, ib = [], []
    for i, k in enumerate(ka):
        if not ya[i] and pos_b.get(k):
            ia.append(i)
            ib.append(pos_b[k].pop(0))
    return np.array(ia, dtype=int), np.array(ib, dtype=int)


def _species_table(c, name):
    mp = c["map"][name]
    ref = c["ref"].set_index("measured_name")
    t = pd.DataFrame({"species": mp["species"].values, "measured_name": mp["measured_name"].values, "rxn": mp["rxn"].values})
    t["rb"] = ref.loc[t["measured_name"], "rank_biserial"].values
    return t.drop_duplicates("species").set_index("species")


def _rb_subset(c, cols, keep):
    X = c["Xl"][cols].values[keep]
    return bench.rank_biserial(X, c["ym"][keep])


def _splits(n_shared, rng):
    p = rng.permutation(n_shared)
    return p[: n_shared // 2], p[n_shared // 2:]


def pair_job(A, B, ca, cb, name, methods, signed, primary, k_grid, n_perm, n_null, n_rep, cv_repeats, seed, group_a, group_b):
    rng = np.random.default_rng(seed)
    out, cls = [], []
    if name not in ca["scores"] or name not in cb["map"]:
        return out, cls
    tb = _species_table(cb, name)
    ta = _species_table(ca, name)
    sa, sb = ca["scores"][name].set_index("rxn"), cb["scores"][name].set_index("rxn")
    tb = tb[tb["rxn"].isin(sb.index)]
    ia, ib = shared_controls(ca, cb)
    nsh = len(ia)
    cat = ("within " + group_a) if group_a == group_b else "cross-group"
    base = {"cohort_A": A, "cohort_B": B, "group_A": group_a, "group_B": group_b, "pair_type": cat, "model": name,
            "shared_control_samples": nsh}
    # measured replication over species measured in both cohorts (split shared controls if any)
    both = ta.index.intersection(tb.index)
    rho_meas = np.nan
    if len(both) >= 5:
        colsA, colsB = list(ta.loc[both, "measured_name"]), list(tb.loc[both, "measured_name"])
        if nsh >= 4:
            vals = []
            for _ in range(n_rep):
                hA, hB = _splits(nsh, rng)
                keepA = np.ones(len(ca["ym"]), bool)
                keepA[ia[hB]] = False
                keepB = np.ones(len(cb["ym"]), bool)
                keepB[ib[hA]] = False
                vals.append(bench.spearman(_rb_subset(ca, colsA, keepA), _rb_subset(cb, colsB, keepB))[0])
            rho_meas = float(np.tanh(np.nanmean(np.arctanh(np.clip(vals, -0.999, 0.999)))))
        else:
            rho_meas = bench.spearman(ta.loc[both, "rb"].values, tb.loc[both, "rb"].values)[0]
    base.update({"n_species_measured_in_both": int(len(both)), "rho_measured_replication": rho_meas,
                 "measured_replication_with_split_controls": bool(nsh >= 4)})
    rbB = tb["rb"].values
    for m in methods:
        if m not in sa.columns or m not in sb.columns:
            continue
        xa = sa[m].reindex(tb["rxn"]).values.astype(float)
        xb = sb[m].reindex(tb["rxn"]).values.astype(float)
        sg = signed.get(m, True)
        a1, b1 = (xa, rbB) if sg else (np.abs(xa), np.abs(rbB))
        a2 = xb if sg else np.abs(xb)
        rt, pt, n = bench.perm_spearman(a1, b1, n_perm, rng)
        ro = bench.spearman(a2, b1)[0]
        row = dict(base, method=m, metric="rho_signed" if sg else "rho_abs", n_universe=n, rho_transfer_A_to_B=rt,
                   p_transfer=pt, rho_own_B=ro, score_agreement_A_B=bench.spearman(xa, xb)[0])
        for k in k_grid:
            ok = np.isfinite(xa) & np.isfinite(rbB) & (np.abs(xa) > bench.ZERO_TOL) & (rbB != 0)
            if not sg or ok.sum() < 2 * k:
                continue
            idx = np.where(ok)[0]
            top = idx[np.argsort(-np.abs(xa[idx]), kind="stable")[:k]]
            acc = float(np.mean(np.sign(xa[top]) == np.sign(rbB[top])))
            null = []
            for _ in range(min(n_perm, 2000)):
                perm = rng.permutation(xa[idx])
                t2 = np.argsort(-np.abs(perm), kind="stable")[:k]
                null.append(np.mean(np.sign(perm[t2]) == np.sign(rbB[idx][t2])))
            null = np.array(null)
            row["top%d_direction_accuracy" % k] = acc
            row["top%d_direction_null_mean" % k] = float(null.mean())
            row["top%d_direction_p" % k] = float((1 + np.sum(null >= acc - 1e-12)) / (1.0 + len(null)))
        out.append(row)
    # classification transfer (primary model only)
    if name != primary:
        return out, cls
    yB = cb["ym"].copy()
    keepB = np.ones(len(yB), bool)
    keepA = np.ones(len(ca["ym"]), bool)
    if nsh >= 4:
        hA, hB = _splits(nsh, np.random.default_rng(seed + 1))
        keepB[ib[hA]] = False
        keepA[ia[hB]] = False
    XB = cb["Xl"][list(tb["measured_name"])].values[keepB]
    XB = np.where(np.isfinite(XB), XB, np.nanmedian(XB, axis=0))
    yy = yB[keepB]
    if min(yy.sum(), (~yy).sum()) < 5:
        return out, cls
    splits = bench.cv_splits(yy, min(10, int(min(yy.sum(), (~yy).sum()))), cv_repeats, seed % (2 ** 31))
    P = XB.shape[1]
    rbA_sub = None
    inA = np.array([s in ta.index for s in tb.index])
    if inA.sum() >= 2 * min(k_grid):
        rbA_sub = _rb_subset(ca, list(ta.loc[tb.index[inA], "measured_name"]), keepA)
    for k in k_grid:
        if k > P // 2:
            continue
        sets = [np.sort(rng.choice(P, k, replace=False)) for _ in range(n_null)]
        nullv = np.array(bench.null_batch(XB, yy, splits, sets))
        entries = []
        for m in methods:
            if m not in sa.columns or m not in sb.columns:
                continue
            for lab, x in (("predicted markers of A (transfer)", sa[m].reindex(tb["rxn"]).values.astype(float)),
                           ("predicted markers of B (own)", sb[m].reindex(tb["rxn"]).values.astype(float))):
                s = np.abs(x)
                s[~np.isfinite(s)] = -1
                entries.append((m, lab, np.sort(np.argsort(-s, kind="stable")[:k])))
        if rbA_sub is not None and inA.sum() >= 2 * k:
            pos = np.where(inA)[0]
            r = np.abs(rbA_sub)
            r[~np.isfinite(r)] = -1
            entries.append(("(measured)", "measured markers of A", np.sort(pos[np.argsort(-r, kind="stable")[:k]])))
        for m, lab, top in entries:
            auc = bench.cv_auc(XB[:, top], yy, splits)
            cls.append(dict(base, k=k, method=m, marker_set=lab, universe=P, n_eval_cases=int(yy.sum()),
                            n_eval_controls=int((~yy).sum()), auc=auc, null_mean=float(nullv.mean()),
                            null_q95=float(np.percentile(nullv, 95)),
                            p_greater=float((1.0 + np.sum(nullv >= auc - 1e-12)) / (1.0 + len(nullv)))))
        if rbA_sub is not None and nsh >= 4 and inA.sum() >= 2 * k:        # stability of measured markers over splits
            aucs = []
            for rr in range(min(n_rep, 10)):
                hA2, hB2 = _splits(nsh, np.random.default_rng(seed + 100 + rr))
                kB = np.ones(len(yB), bool)
                kB[ib[hA2]] = False
                kA = np.ones(len(ca["ym"]), bool)
                kA[ia[hB2]] = False
                Xb = cb["Xl"][list(tb["measured_name"])].values[kB]
                Xb = np.where(np.isfinite(Xb), Xb, np.nanmedian(Xb, axis=0))
                r = np.abs(_rb_subset(ca, list(ta.loc[tb.index[inA], "measured_name"]), kA))
                r[~np.isfinite(r)] = -1
                top = np.sort(np.where(inA)[0][np.argsort(-r, kind="stable")[:k]])
                aucs.append(bench.cv_auc(Xb[:, top], yB[kB], bench.cv_splits(yB[kB], min(10, int(min(yB[kB].sum(), (~yB[kB]).sum()))), 1, seed + rr)))
            cls.append(dict(base, k=k, method="(measured)", marker_set="measured markers of A, repeated control splits",
                            universe=P, auc=float(np.mean(aucs)), auc_sd=float(np.std(aucs, ddof=1)) if len(aucs) > 1 else np.nan))
    return out, cls


# ------------------------------------------------------------------ 4. within- vs cross-group transfer
def transfer_group_test(pairs, groups, n_max=10000, seed=1):
    rows = []
    gl = dict((k, v) for k, v in groups.items() if v in ("neurological", "cancer"))
    ck = sorted(gl)
    if len(set(gl.values())) < 2:
        return pd.DataFrame()
    n_neuro = sum(1 for v in gl.values() if v == "neurological")
    combos = list(itertools.combinations(range(len(ck)), n_neuro))
    rng = np.random.default_rng(seed)
    if len(combos) > n_max:
        combos = [tuple(sorted(rng.choice(len(ck), n_neuro, replace=False))) for _ in range(n_max)]
    for (name, m), g in pairs[pairs["cohort_A"].isin(ck) & pairs["cohort_B"].isin(ck)].groupby(["model", "method"]):
        z = np.arctanh(np.clip(g["rho_transfer_A_to_B"].values.astype(float), -0.999, 0.999))
        okz = np.isfinite(z)
        A, B = g["cohort_A"].values, g["cohort_B"].values

        def stat(lab):
            w = np.array([lab[a] == lab[b] for a, b in zip(A, B)])
            if not (w & okz).any() or not (~w & okz).any():
                return np.nan
            return float(np.mean(z[w & okz]) - np.mean(z[~w & okz]))
        obs = stat(gl)
        null = []
        for cmb in combos:
            lab = dict((c, "neurological" if i in cmb else "cancer") for i, c in enumerate(ck))
            null.append(stat(lab))
        null = np.array([v for v in null if np.isfinite(v)])
        w = np.array([gl[a] == gl[b] for a, b in zip(A, B)])
        rows.append({"model": name, "method": m, "pairs_within": int((w & okz).sum()), "pairs_cross": int((~w & okz).sum()),
                     "mean_rho_within": float(np.tanh(np.mean(z[w & okz]))) if (w & okz).any() else np.nan,
                     "mean_rho_cross": float(np.tanh(np.mean(z[~w & okz]))) if (~w & okz).any() else np.nan,
                     "difference_fisher_z": obs, "n_relabellings": int(len(null)),
                     "p_exact_permutation": float(np.mean(np.abs(null) >= abs(obs) - 1e-12)) if len(null) and np.isfinite(obs) else np.nan})
    return pd.DataFrame(rows)
