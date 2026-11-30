"""Statistical comparison of the algorithms with each other: all comparisons, neurological, cancer, and the
transcriptome and proteome arms separately, plus transcriptome vs proteome for each algorithm.
Metrics (one value per comparison x algorithm, primary model):
  concordance        signed Spearman rho with the measured change (B1, primary variant), primary model; the same for every
                     other model as 'concordance [model]' 
  kcurve_gain_elbow  out-of-fold AUC minus the random-set median at the algorithm's own elbow K (nearest grid K)
  kcurve_gain_mean   the same averaged over all K
  shift_vs_null      mean shift of controls towards disease (K = 20) minus the random-direction null, mean over classifiers
Tests: Friedman test over algorithms (comparisons as blocks); pairwise Wilcoxon signed-rank tests with Holm correction;
transcriptome vs proteome: Wilcoxon signed-rank over matched comparisons for each algorithm.
Usage: python -m gembench.algcompare <results transcriptome> <results proteome> <datasets dir> <out dir>"""
from __future__ import print_function
import os, sys, itertools
import numpy as np
import pandas as pd
from scipy import stats
from . import groups

METHODS = ["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR"]


def metrics(rdir, arm):
    T = os.path.join(rdir, "tables")
    rows = []
    b = os.path.join(T, "B1_concordance.csv")
    if os.path.isfile(b):
        c = pd.read_csv(b)
        import json
        cfg = json.load(open(os.path.join(rdir, "summary.json"))).get("config", {})
        if isinstance(cfg, dict):
            pm = cfg.get("primary")
        else:
            pm = str(cfg).split("'primary': '")[1].split("'")[0] if "'primary': '" in str(cfg) else None
        if pm is None:
            raise SystemExit("primary model not found in %s/summary.json" % rdir)
        c = c[(c.variant == "primary") & c.method.isin(METHODS)]
        for _, r in c.iterrows():
            name = "concordance" if r["model"] == pm else "concordance [%s]" % r["model"]
            rows.append({"comparison": r["cohort"], "method": r["method"], "metric": name, "value": r["rho_signed"]})
    k = os.path.join(T, "K2_classification_k_curve.csv")
    if os.path.isfile(k):
        kc = pd.read_csv(k)
        for (ck, m), g in kc.groupby(["cohort", "method"]):
            el = g["elbow_k"].iloc[0]
            gg = g.iloc[(g["k"] - el).abs().argsort()[:1]] if np.isfinite(el) else g.iloc[:0]
            if len(gg):
                rows.append({"comparison": ck, "method": m, "metric": "kcurve_gain_elbow", "value": float(gg["auc_gain_over_random_median"].iloc[0])})
            rows.append({"comparison": ck, "method": m, "metric": "kcurve_gain_mean", "value": float(g["auc_gain_over_random_median"].mean())})
    p = os.path.join(T, "K1_perturbation_summary.csv")
    if os.path.isfile(p):
        ps = pd.read_csv(p)
        ps = ps[(ps.K == (20 if (ps.K == 20).any() else ps.K.max())) & ps.shifted_group.str.startswith("controls")]
        for (ck, m), g in ps.groupby(["cohort", "method"]):
            rows.append({"comparison": ck, "method": m, "metric": "shift_vs_null",
                         "value": float((g["mean_shift_towards_target_algorithm"] - g["mean_shift_null_direction"]).mean())})
    t = pd.DataFrame(rows)
    t["arm"] = arm
    t["comparison_base"] = t["comparison"].str.replace(r"_prot$", "", regex=True)
    return t


def holm(p):
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, p[j] * (len(p) - i)))
        out[j] = run
    return out


def compare(t, label):
    res, pair = [], []
    for metric, g in t.groupby("metric"):
        w = g.pivot_table(index="comparison", columns="method", values="value").reindex(columns=METHODS).dropna(how="any")
        if len(w) >= 3 and w.shape[1] >= 3:
            fr = stats.friedmanchisquare(*[w[m].values for m in w.columns])
            res.append({"stratum": label, "metric": metric, "comparisons": len(w), "friedman_chi2": fr.statistic, "friedman_p": fr.pvalue,
                        **dict(("median_" + m, float(w[m].median())) for m in w.columns)})
            pr = []
            for a, b in itertools.combinations(w.columns, 2):
                d = w[a] - w[b]
                try:
                    pv = stats.wilcoxon(w[a], w[b]).pvalue if (d != 0).any() else 1.0
                except ValueError:
                    pv = np.nan
                pr.append({"stratum": label, "metric": metric, "method_a": a, "method_b": b, "comparisons": len(w),
                           "median_difference_a_minus_b": float(d.median()), "p_wilcoxon": pv})
            if pr:
                hp = holm([x["p_wilcoxon"] if np.isfinite(x["p_wilcoxon"]) else 1.0 for x in pr])
                for x, h in zip(pr, hp):
                    x["p_holm"] = float(h)
                pair += pr
        for m in METHODS:                                          # is each algorithm better than nothing?
            v = g.loc[g.method == m, "value"].dropna()
            if len(v) >= 3:
                try:
                    pv = stats.wilcoxon(v).pvalue if (v != 0).any() else 1.0
                except ValueError:
                    pv = np.nan
                res.append({"stratum": label, "metric": metric, "method": m, "comparisons": len(v), "median": float(v.median()),
                            "p_wilcoxon_vs_zero": pv})
    return res, pair


def main(t_dir, p_dir, datasets, out):
    os.makedirs(out, exist_ok=True)
    A = pd.concat([metrics(t_dir, "transcriptome"), metrics(p_dir, "proteome")], ignore_index=True)
    names = sorted(set(A["comparison_base"]))
    grp, _ = groups.assign_groups(names, datasets)
    A["group"] = A["comparison_base"].map(grp)
    A.to_csv(os.path.join(out, "C0_algorithm_metrics.csv"), index=False)
    res, pair = [], []
    for label, sub in (("all, transcriptome", A[A.arm == "transcriptome"]), ("all, proteome", A[A.arm == "proteome"]),
                       ("neurological, transcriptome", A[(A.arm == "transcriptome") & (A.group == "neurological")]),
                       ("cancer, transcriptome", A[(A.arm == "transcriptome") & (A.group == "cancer")]),
                       ("neurological, proteome", A[(A.arm == "proteome") & (A.group == "neurological")])):
        r, p = compare(sub, label)
        res += r
        pair += p
    pd.DataFrame(res).to_csv(os.path.join(out, "C1_algorithm_tests.csv"), index=False)
    pd.DataFrame(pair).to_csv(os.path.join(out, "C2_algorithm_pairwise.csv"), index=False)
    arm = []
    for (metric, m), g in A.groupby(["metric", "method"]):
        w = g.pivot_table(index="comparison_base", columns="arm", values="value").dropna()
        if {"transcriptome", "proteome"} <= set(w.columns) and len(w) >= 2:
            d = w["proteome"] - w["transcriptome"]
            try:
                pv = stats.wilcoxon(w["proteome"], w["transcriptome"]).pvalue if len(w) >= 3 and (d != 0).any() else np.nan
            except ValueError:
                pv = np.nan
            arm.append({"metric": metric, "method": m, "matched_comparisons": len(w), "median_transcriptome": float(w["transcriptome"].median()),
                        "median_proteome": float(w["proteome"].median()), "median_difference_proteome_minus_transcriptome": float(d.median()),
                        "p_wilcoxon": pv})
    pd.DataFrame(arm).to_csv(os.path.join(out, "C3_transcriptome_vs_proteome.csv"), index=False)
    print("algorithm comparison written to", out)


if __name__ == "__main__":
    main(*sys.argv[1:5])
