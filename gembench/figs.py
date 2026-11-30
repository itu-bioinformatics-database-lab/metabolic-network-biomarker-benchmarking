# -*- coding: utf-8 -*-
"""Figures (PDF + PNG). Each figure is independent; a failure is logged and does not stop the run."""
from __future__ import print_function
import os, logging, traceback
import numpy as np
from . import flow
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG = logging.getLogger("gembench")
ORDER = ["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR", "NEIGHBOUR", "REPORTER"]
COL = {"TIMBR": "#1b6ca8", "TIMBR-AC": "#5aa9e6", "E-TIMBR": "#c8553d", "TAMBOOR": "#3a7d44", "NEIGHBOUR": "#6c6c6c", "REPORTER": "#b08900"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def _save(ctx, fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(ctx["figures"], name + "." + ext), bbox_inches="tight")
    plt.close(fig)
    LOG.info("  figure %s", name)


def _heat(ax, mat, title, vmin=-0.5, vmax=0.5, star=None):
    im = ax.imshow(mat.values.astype(float), vmin=vmin, vmax=vmax, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels(mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if np.isfinite(v):
                s = "%.2f" % v
                if star is not None and bool(star.values[i, j]):
                    s += "*"
                ax.text(j, i, s, ha="center", va="center", fontsize=6, color="w" if abs(v) > 0.6 * vmax else "k")
    ax.set_title(title)
    return im


def fig_concordance(ctx, R):
    c = R["conc"]
    prim = c[(c.variant == "primary") & (c.model == ctx["cfg"].primary) & c.method.isin(ORDER)]
    meta = R.get("meta")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 0.33 * (prim.cohort.nunique() + 2) + 1.6))
    for ax, metric, qcol, title in ((axes[0], "rho_signed", "q_signed", "Signed score vs measured direction"),
                                    (axes[1], "rho_abs", "q_abs", "|score| vs |measured effect|")):
        if metric not in prim.columns:
            continue
        mat = prim.pivot_table(index="cohort", columns="method", values=metric).reindex(columns=[m for m in ORDER if m in prim.method.unique()])
        star = prim.pivot_table(index="cohort", columns="method", values=qcol).reindex(columns=mat.columns) < 0.05 if qcol in prim.columns else None
        if meta is not None and len(meta):
            mm = meta[(meta.model == ctx["cfg"].primary) & (meta.variant == "primary") & (meta.metric == metric)].set_index("method")
            pooled = pd.DataFrame([mm["rho_pooled"].reindex(mat.columns)], index=["POOLED (random effects)"])
            pst = pd.DataFrame([(mm["p"].reindex(mat.columns) < 0.05)], index=["POOLED (random effects)"])
            mat = pd.concat([mat, pooled])
            star = pd.concat([star, pst]) if star is not None else None
        im = _heat(ax, mat, title, star=star)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Spearman rho")
    fig.suptitle("Concordance with matched metabolomics, model %s (* q < 0.05; pooled row: p < 0.05)" % ctx["cfg"].primary, y=1.02, fontsize=8)
    fig.tight_layout()
    _save(ctx, fig, "Fig1_concordance_primary_model")


def fig_models(ctx, R):
    meta = R["meta"]
    m = meta[(meta.variant == "primary") & meta.method.isin(ORDER)]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 0.4 * m.model.nunique() + 1.8))
    for ax, metric, title in ((axes[0], "rho_signed", "Pooled signed concordance"), (axes[1], "rho_abs", "Pooled magnitude concordance")):
        mm = m[m.metric == metric]
        if not len(mm):
            continue
        mat = mm.pivot_table(index="model", columns="method", values="rho_pooled").reindex(columns=[x for x in ORDER if x in mm.method.unique()])
        star = mm.pivot_table(index="model", columns="method", values="p").reindex(columns=mat.columns) < 0.05
        im = _heat(ax, mat, title, vmin=-0.3, vmax=0.3, star=star)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="pooled Spearman rho")
    fig.suptitle("Effect of the genome-scale model (random-effects pooling over independent cohorts; * p < 0.05)", y=1.02, fontsize=8)
    fig.tight_layout()
    _save(ctx, fig, "Fig2_model_comparison")


def fig_forest(ctx, R):
    meta = R["meta"]
    m = meta[(meta.variant == "primary") & (meta.model == ctx["cfg"].primary) & meta.method.isin(ORDER)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=True)
    for ax, metric, title in ((axes[0], "rho_signed", "signed"), (axes[1], "rho_abs", "magnitude")):
        mm = m[m.metric == metric].set_index("method")
        ys = []
        for i, meth in enumerate([x for x in ORDER if x in mm.index]):
            r = mm.loc[meth]
            ax.plot([r["ci_lo"], r["ci_hi"]], [i, i], color=COL[meth], lw=1.6)
            ax.plot(r["rho_pooled"], i, "D", color=COL[meth], ms=5)
            ys.append((i, "%s (k=%d)" % (meth, r["k"])))
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks([a for a, _ in ys]); ax.set_yticklabels([b for _, b in ys])
        ax.set_xlabel("pooled Spearman rho (95% CI, Hartung-Knapp)"); ax.set_title(title)
        ax.set_xlim(-0.5, 0.5)
    axes[0].invert_yaxis()
    fig.tight_layout()
    _save(ctx, fig, "Fig3_pooled_forest_primary_model")


def fig_labelperm(ctx, R):
    nul, c = R["labelperm_points"], R["conc"]
    own = c[(c.variant == "primary") & (c.model == ctx["cfg"].primary)]
    meths = [m for m in ORDER if m in nul.method.unique()]
    cks = list(dict.fromkeys(nul.cohort))
    fig, axes = plt.subplots(1, len(meths), figsize=(2.4 * len(meths), 0.3 * len(cks) + 1.6), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], meths):
        for i, ck in enumerate(cks):
            v = nul[(nul.cohort == ck) & (nul.method == m)]["rho_signed"].values
            ax.plot(v, [i] * len(v), "|", color="#999999", ms=7)
            o = own[(own.cohort == ck) & (own.method == m)]
            if len(o) and "rho_signed" in o:
                ax.plot(o["rho_signed"].values, [i], "o", color=COL[m], ms=4)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_title(m); ax.set_xlabel("Spearman rho (signed)")
        ax.set_yticks(range(len(cks))); ax.set_yticklabels(cks)
    axes[0][0].invert_yaxis()
    fig.suptitle("Observed concordance (dots) vs scores recomputed after shuffling transcriptome labels (grey ticks)", y=1.03, fontsize=8)
    fig.tight_layout()
    _save(ctx, fig, "Fig4_label_permutation_null")


def fig_invariance(ctx, R):
    inv = pd.read_csv(os.path.join(ctx["tables"], "B5_cross_disease_score_correlation.csv"))
    inv = inv[inv.model == ctx["cfg"].primary]
    meths = [m for m in ORDER if m in inv.method.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, col, title in ((axes[0], "spearman_signed", "signed score"), (axes[1], "spearman_abs", "|score|")):
        data = [inv[inv.method == m][col].dropna().values for m in meths]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6)
        for patch, m in zip(bp["boxes"], meths):
            patch.set_facecolor(COL[m]); patch.set_alpha(0.7)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(1, len(meths) + 1)); ax.set_xticklabels(meths, rotation=45, ha="right")
        ax.set_ylabel("Spearman rho between unrelated cohorts"); ax.set_title(title)
    fig.suptitle("Disease specificity of scores (%s): correlation of the same method between different diseases" % ctx["cfg"].primary, y=1.03, fontsize=8)
    fig.tight_layout()
    _save(ctx, fig, "Fig5_disease_specificity")


def fig_classification(ctx, R):
    c, nul = R["classification"], R["classification_null"]
    k = int(c.k.max())
    c, nul = c[c.k == k], nul[nul.k == k]
    cks = list(dict.fromkeys(c.cohort))
    fig, ax = plt.subplots(figsize=(0.75 * len(cks) + 2.2, 2.8))
    for i, ck in enumerate(cks):
        v = nul[nul.cohort == ck].auc.values
        if len(v) > 2:
            vp = ax.violinplot([v], positions=[i], widths=0.8, showextrema=False)
            for b in vp["bodies"]:
                b.set_facecolor("#cccccc"); b.set_edgecolor("none"); b.set_alpha(1)
        for j, m in enumerate([x for x in ORDER if x in c.method.unique()]):
            r = c[(c.cohort == ck) & (c.method == m)]
            if len(r):
                ax.plot(i + (j - 2.5) * 0.11, r.iloc[0]["auc"], "o", color=COL[m], ms=3.5, label=m if i == 0 else None)
    ax.set_xticks(range(len(cks))); ax.set_xticklabels(cks, rotation=45, ha="right")
    ax.set_ylabel("cross-validated ROC-AUC"); ax.legend(frameon=False, ncol=2, loc="lower right")
    ax.set_title("Top-%d prioritised measured metabolites vs random sets of %d (grey)" % (k, k))
    fig.tight_layout()
    _save(ctx, fig, "Fig6_classification_vs_random_sets")


def fig_information(ctx, R):
    fl = R["information"]["flow"]
    d = fl[fl["stage"] != "5 metabolite scores"].groupby(["model", "stage"], as_index=False)[["entropy", "gini"]].median()
    sc = fl[fl["stage"] == "5 metabolite scores"].groupby(["model", "method"], as_index=False)[["entropy", "gini", "share_zero"]].median()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, g in d.groupby("model"):
        axes[0].plot(range(len(g)), g["entropy"].values, marker="o", label=name)
        axes[0].set_xticks(range(len(g)))
        axes[0].set_xticklabels([x.split(" ", 1)[1] for x in g["stage"]], rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("normalised entropy of |signal| (median over cohorts)")
    axes[0].set_title("Signal concentration along the pipeline")
    axes[0].legend(fontsize=7)
    for name, g in sc.groupby("model"):
        axes[1].scatter(g["entropy"], g["gini"], label=name)
        for _, r in g.iterrows():
            axes[1].annotate(r["method"], (r["entropy"], r["gini"]), fontsize=7)
    axes[1].set_xlabel("normalised entropy of |score|")
    axes[1].set_ylabel("Gini of |score|")
    axes[1].set_title("Metabolite scores per method")
    _save(ctx, fig, "F7_information_flow")


# ============================================================================ one-page summary of the whole benchmark
def _nodata(ax, title):
    ax.set_title(title, loc="left", fontweight="bold")
    ax.text(0.5, 0.5, "no data", ha="center", va="center", color="0.5", transform=ax.transAxes)
    ax.set_axis_off()


def _panel_label(ax, k):
    ax.text(-0.02, 1.07, k, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom", ha="right")


def fig_summary(ctx, R):
    """Fig0: the benchmark on one page.
    A per-cohort and pooled concordance (primary model); B pooled concordance in every model; C own-disease concordance
    against two negative controls; D agreement with five metabolomics references; E how much signal survives each
    step; F mapping coverage and verification; bottom line: automatically generated take-home sentences."""
    cfg = ctx["cfg"]
    P = cfg.primary
    conc, meta = R.get("conc"), R.get("meta")
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42, left=0.07, right=0.98, top=0.90, bottom=0.16)
    methods = [m for m in ORDER if conc is not None and m in set(conc["method"])]
    msig = [m for m in methods if m != "REPORTER"]          # REPORTER is unsigned
    pm = meta[(meta.model == P) & (meta.variant == "primary")] if meta is not None and len(meta) else None

    # ---- A: concordance per cohort + pooled (primary model)
    ax = fig.add_subplot(gs[0, 0])
    _panel_label(ax, "A")
    try:
        pr = conc[(conc.variant == "primary") & (conc.model == P) & conc.method.isin(msig)]
        mat = pr.pivot_table(index="method", columns="cohort", values="rho_signed").reindex(msig)
        star = (pr.pivot_table(index="method", columns="cohort", values="q_signed").reindex(index=mat.index, columns=mat.columns) < 0.05)
        if pm is not None:
            mm = pm[pm.metric == "rho_signed"].set_index("method")
            mat["POOLED"] = mm["rho_pooled"].reindex(mat.index)
            star["POOLED"] = (mm["p"].reindex(mat.index) < 0.05)
        im = _heat(ax, mat, "", star=star)
        ax.axvline(mat.shape[1] - 1.5, color="k", lw=1.2)
        ax.set_title("Does the predicted direction match the measured change?\nSpearman rho, score vs rank-biserial (* q < 0.05)",
                     loc="left", fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    except Exception as e:
        LOG.warning("summary panel A: %s", e)
        _nodata(ax, "Concordance")

    # ---- B: pooled concordance across genome-scale models
    ax = fig.add_subplot(gs[0, 1])
    _panel_label(ax, "B")
    try:
        mt = meta[(meta.variant == "primary") & (meta.metric == "rho_signed") & meta.method.isin(msig)]
        models = sorted(mt.model.unique(), key=lambda x: (x != P, x))
        mk = ["o", "s", "^", "D", "v", "P", "X"]
        off = np.linspace(-0.28, 0.28, max(len(models), 1))
        for k, mo in enumerate(models):
            d = mt[mt.model == mo].set_index("method").reindex(msig)
            y = np.arange(len(msig)) + off[k]
            ax.errorbar(d["rho_pooled"], y, xerr=[d["rho_pooled"] - d["ci_lo"], d["ci_hi"] - d["rho_pooled"]], fmt=mk[k % len(mk)],
                        ms=5 if mo == P else 4, lw=1.4 if mo == P else 0.7, color="k" if mo == P else "0.55",
                        mfc="k" if mo == P else "w", label=mo + (" (primary)" if mo == P else ""), capsize=0)
        ax.axvline(0, color="r", lw=0.8, ls="--")
        ax.set_yticks(range(len(msig)))
        ax.set_yticklabels(msig)
        ax.invert_yaxis()
        ax.set_xlabel("pooled Spearman rho (random effects, 95% CI)")
        ax.set_title("Is the result the same in every genome-scale model?", loc="left", fontweight="bold")
        ax.legend(loc="lower right", frameon=False, fontsize=6)
    except Exception as e:
        LOG.warning("summary panel B: %s", e)
        _nodata(ax, "Models")

    # ---- C: own disease vs negative controls
    ax = fig.add_subplot(gs[0, 2])
    _panel_label(ax, "C")
    try:
        lp_m = [m for m in ["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR"] if m in msig]
        own = conc[(conc.variant == "primary") & (conc.model == P)]
        sw = conc[conc["variant"].astype(str).str.startswith("swap:")]
        lpp = R.get("labelperm_points")
        rng = np.random.default_rng(0)
        for i, m in enumerate(lp_m):
            for k, (vals, col, lab) in enumerate((
                    (own.loc[own.method == m, "rho_signed"].values, COL.get(m, "k"), "own disease"),
                    (sw.loc[(sw.method == m) & (sw.model == P), "rho_signed"].values if sw is not None and len(sw) else np.array([]), "0.6", "scores of another disease"),
                    (lpp.loc[lpp.method == m, "rho_signed"].values if lpp is not None and len(lpp) else np.array([]), "0.8", "transcriptome labels shuffled"))):
                vals = vals[np.isfinite(vals)]
                x = i + (k - 1) * 0.27
                if len(vals):
                    ax.boxplot([vals], positions=[x], widths=0.22, showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=col, alpha=0.35 if k else 0.6, lw=0.6), medianprops=dict(color="k", lw=1),
                               whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
                    ax.scatter(x + rng.uniform(-0.07, 0.07, len(vals)), vals, s=6 if k else 12, color=col if k == 0 else "0.35",
                               zorder=3, label=lab if i == 0 else None)
        ax.axhline(0, color="r", lw=0.8, ls="--")
        ax.set_xticks(range(len(lp_m)))
        ax.set_xticklabels(lp_m)
        ax.set_ylabel("Spearman rho (signed)")
        ax.set_title("Is the signal specific to the disease?\nown disease vs two negative controls", loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=6, loc="upper right")
    except Exception as e:
        LOG.warning("summary panel C: %s", e)
        _nodata(ax, "Negative controls")

    # ---- D: agreement with five references (pooled, primary model)
    ax = fig.add_subplot(gs[1, 0])
    _panel_label(ax, "D")
    try:
        refs = [("primary", "rho_signed", "rank-biserial\n(direction)"), ("ref:shap_logistic", "rho_signed", "SHAP logistic\n(direction)"),
                ("primary", "rho_abs", "|rank-biserial|\n(magnitude)"), ("ref:shap_forest", "rho_abs", "SHAP forest\n(magnitude)"),
                ("ref:rfe_logistic", "rho_abs", "RFE\n(magnitude)")]
        mt = meta[meta.model == P]
        mat = pd.DataFrame(index=methods, columns=[r[2] for r in refs], dtype=float)
        st = pd.DataFrame(False, index=methods, columns=mat.columns)
        for v, metric, lab in refs:
            d = mt[(mt.variant == v) & (mt.metric == metric)].set_index("method")
            for m in methods:
                if metric == "rho_signed" and m == "REPORTER":
                    continue
                if m in d.index:
                    mat.loc[m, lab] = d.loc[m, "rho_pooled"]
                    st.loc[m, lab] = d.loc[m, "p"] < 0.05
        im = _heat(ax, mat, "", star=st)
        ax.axvline(1.5, color="k", lw=1.2)
        ax.set_title("Does the conclusion depend on the reference?\npooled rho over cohorts (* p < 0.05)", loc="left", fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    except Exception as e:
        LOG.warning("summary panel D: %s", e)
        _nodata(ax, "References")

    # ---- E: information funnel (primary model, median over cohorts)
    ax = fig.add_subplot(gs[1, 1])
    _panel_label(ax, "E")
    try:
        bars = []
        gsum, msum = ctx.get("gsum"), ctx.get("msum")
        if gsum is not None and len(gsum):
            bars.append(("measured genes that are in the model", float(gsum.loc[gsum.model == P, "rate_expression_genes_used"].median())))
        inf = R.get("information")
        if inf is not None and len(inf.get("flow", [])):
            fl = inf["flow"]
            fl = fl[fl.model == P]
            bars.append(("|DE signal| carried by model genes", float(fl.loc[fl.stage == "2 model genes", "share_carried"].median())))
            bars.append(("reaction-weight signal on reactions\nused by the optimal solutions", float(fl.loc[fl.stage == "4 optimal solutions", "share_carried"].median())))
        if msum is not None and len(msum):
            bars.append(("identified metabolites mapped to\na producible exchange", float(msum.loc[msum.model == P, "rate_accepted"].median())))
        labs = [b[0] for b in bars]
        vals = [100 * b[1] for b in bars]
        ax.barh(range(len(vals)), vals, color=["#4c72b0", "#4c72b0", "#c44e52", "#55a868"][:len(vals)], height=0.45)
        for i, (v, lab) in enumerate(zip(vals, labs)):
            ax.text(v + 1, i, "%.1f%%" % v, va="center", fontsize=8, fontweight="bold")
            ax.text(0, i - 0.32, lab.replace("\n", " "), va="bottom", fontsize=7)
        ax.set_yticks([])
        ax.set_ylim(len(vals) - 0.5, -0.9)
        ax.set_xlim(0, 110)
        ax.set_xlabel("%% (median over cohorts, %s)" % P)
        ax.set_title("How much information reaches the scores?", loc="left", fontweight="bold")
    except Exception as e:
        LOG.warning("summary panel E: %s", e)
        _nodata(ax, "Information flow")

    # ---- F: coverage per cohort + verification
    ax = fig.add_subplot(gs[1, 2])
    _panel_label(ax, "F")
    try:
        cov = R.get("coverage")
        cv = cov[cov.model == P].sort_values("cohort")
        tiers = [("tier1_exact_name", "exact name", "#2b8cbe"), ("tier2_identifier", "database identifier", "#7bccc4"),
                 ("tier3_canonical_name", "canonical name", "#bae4bc"), ("tier4_skeleton_plus", "InChIKey skeleton + 2nd evidence", "#f0f9e8")]
        left = np.zeros(len(cv))
        for c, lab, col in tiers:
            if c in cv:
                ax.barh(range(len(cv)), cv[c].values, left=left, color=col, edgecolor="0.4", lw=0.3, label=lab, height=0.6)
                left += cv[c].values
        if conc is not None:
            md = conc[(conc.variant == "primary") & (conc.model == P)].groupby("cohort")["min_detectable_rho_80pct"].first()
            for i, (ck, n) in enumerate(zip(cv.cohort, left)):
                r = md.get(ck, np.nan)
                ax.text(n + 1, i, "n=%d%s" % (n, ("  |rho| detectable >= %.2f" % r) if np.isfinite(r) else ""), va="center", fontsize=6.5)
        ax.set_yticks(range(len(cv)))
        ax.set_yticklabels(cv.cohort)
        ax.invert_yaxis()
        ax.set_xlim(0, max(left.max() * 1.9, 10))
        ax.set_xlabel("measured metabolites usable in the benchmark")
        ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
                  title="mapping evidence", title_fontsize=6)
        vtxt = ""
        ver = R.get("verification")
        if ver is not None and len(ver):
            t = ver[ver["pass"].isin([True, False])]
            parts = []
            for grp in ("V1", "V2", "V3"):
                g = t[t.test.str.startswith(grp)]
                if len(g):
                    parts.append("%s %s %d/%d" % (grp, {"V1": "toy network", "V2": "sign symmetry", "V3": "planted"}[grp],
                                                  int((g["pass"] == True).sum()), len(g)))
            ok = int((t["pass"] == True).sum()) == len(t)
            vtxt = "\nCode verification: %d/%d checks passed\n(%s)" % (int((t["pass"] == True).sum()), len(t), "; ".join(parts))
        ax.set_title("What was tested, and was the code verified?" + vtxt, loc="left", fontweight="bold")
    except Exception as e:
        LOG.warning("summary panel F: %s", e)
        _nodata(ax, "Coverage")

    # ---- take-home lines, generated from the numbers
    lines = []
    try:
        if pm is not None and len(pm):
            s = pm[(pm.metric == "rho_signed") & pm.method.isin(msig)].sort_values("rho_pooled", ascending=False)
            if len(s):
                b = s.iloc[0]
                sig = s[(s.ci_lo > 0) | (s.ci_hi < 0)]
                lines.append("Direction (primary model %s): highest pooled rho = %s %.2f (95%% CI %.2f to %.2f, %d cohort families); "
                             "methods whose CI excludes 0: %s." % (P, b.method, b.rho_pooled, b.ci_lo, b.ci_hi, int(b.k),
                                                                   ", ".join("%s (%.2f)" % (r.method, r.rho_pooled) for r in sig.itertuples()) or "none"))
        f = os.path.join(ctx["tables"], "B2_swap_control_summary.csv")
        ss = pd.read_csv(f) if os.path.isfile(f) else None
        if ss is not None and len(ss):
            s2 = ss[(ss.model == P) & (ss.metric == "rho_signed")]
            if len(s2):
                lines.append("Disease specificity: own-disease minus other-disease rho = " + "; ".join(
                    "%s %+.2f (p=%.2g)" % (r.method, r.mean_difference, r.p_wilcoxon) for r in s2.itertuples()) + ".")
        inf = R.get("information")
        if inf is not None and len(inf.get("specificity", [])):
            sp = inf["specificity"]
            sp = sp[sp.model == P].groupby("method")["spearman_scores"].median()
            if len(sp):
                lines.append("Scores of unrelated diseases correlate with each other (median rho): " +
                             ", ".join("%s %.2f" % (k, v) for k, v in sp.reindex([m for m in ORDER if m in sp.index]).items()) +
                             "  (values near 1 = score set by the network, not by the disease).")
    except Exception as e:
        LOG.warning("summary take-home lines: %s", e)
    fig.text(0.07, 0.015, "\n".join(lines), fontsize=8, va="bottom", ha="left", wrap=True)
    n_c = conc.cohort.nunique() if conc is not None else 0
    n_m = conc.model.nunique() if conc is not None else 0
    fig.suptitle("Benchmark of transcriptome-based metabolite biomarker prediction: %d cohorts, %d genome-scale models, %d methods"
                 % (n_c, n_m, len(methods)), fontsize=13, fontweight="bold", x=0.07, ha="left", y=0.975)
    fig.text(0.07, 0.94, "Positive score = production predicted to be easier in disease. Reference = measured metabolomics of the same "
             "cohort. Negative controls: scores computed for another disease, and scores computed after shuffling the transcriptome labels.",
             fontsize=8, color="0.3")
    _save(ctx, fig, "Fig0_benchmark_summary")


def fig_groups(ctx, R):
    """Fig8: neurological vs cancer and transfer between cohorts (primary model)."""
    G = R["groups"]
    P = ctx["cfg"].primary
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.4, left=0.07, right=0.98, top=0.9, bottom=0.08)
    # A: pooled concordance per group
    ax = fig.add_subplot(gs[0, 0])
    gm = G.get("meta")
    if gm is not None and len(gm):
        d = gm[(gm.model == P) & (gm.variant == "primary") & (gm.metric == "rho_signed")]
        ms = [m for m in ORDER if m in set(d.method)]
        for k, (g, col) in enumerate((("neurological", "#7b3294"), ("cancer", "#e66101"))):
            e = d[d.group == g].set_index("method").reindex(ms)
            y = np.arange(len(ms)) + (k - 0.5) * 0.3
            ax.errorbar(e["rho_pooled"], y, xerr=[e["rho_pooled"] - e["ci_lo"], e["ci_hi"] - e["rho_pooled"]], fmt="o", color=col,
                        label="%s (k=%s)" % (g, ",".join(sorted(set(str(int(x)) for x in e["k"].dropna())))))
        ax.axvline(0, color="r", ls="--", lw=0.8)
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels(ms)
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=6)
        ax.set_xlabel("pooled Spearman rho (95% CI)")
    ax.set_title("A  Concordance by disease group", loc="left", fontweight="bold")
    pairs = G.get("pairs")
    # B: measured replication between cohorts
    ax = fig.add_subplot(gs[0, 1])
    if pairs is not None and len(pairs):
        p0 = pairs[(pairs.model == P)].drop_duplicates(["cohort_A", "cohort_B"])
        order = list(G["groups"].sort_values(["group", "cohort"])["cohort"])
        mat = p0.pivot_table(index="cohort_A", columns="cohort_B", values="rho_measured_replication").reindex(index=order, columns=order)
        im = _heat(ax, mat, "", vmin=-0.8, vmax=0.8)
        fig.colorbar(im, ax=ax, fraction=0.04)
        ax.set_xlabel("cohort B")
        ax.set_ylabel("cohort A")
    ax.set_title("B  Measured metabolite changes: A vs B\n(the ceiling for any transfer)", loc="left", fontweight="bold")
    # C: within vs cross transfer
    ax = fig.add_subplot(gs[0, 2])
    tt = G.get("transfer_test")
    if pairs is not None and len(pairs):
        p1 = pairs[(pairs.model == P) & (pairs.metric == "rho_signed")]
        ms = [m for m in ORDER if m in set(p1.method)]
        cats = [c for c in ("within neurological", "within cancer", "cross-group") if c in set(p1.pair_type)]
        cc = {"within neurological": "#7b3294", "within cancer": "#e66101", "cross-group": "0.6"}
        for j, c in enumerate(cats):
            for i, m in enumerate(ms):
                v = p1[(p1.pair_type == c) & (p1.method == m)]["rho_transfer_A_to_B"].dropna().values
                x = i + (j - (len(cats) - 1) / 2.0) * 0.25
                if len(v):
                    ax.boxplot([v], positions=[x], widths=0.2, showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=cc[c], alpha=0.5, lw=0.5), medianprops=dict(color="k"))
                    ax.scatter(np.full(len(v), x), v, s=5, color="k", zorder=3)
            ax.plot([], [], "s", color=cc[c], label=c)
        if tt is not None and len(tt):
            t2 = tt[tt.model == P].set_index("method")
            for i, m in enumerate(ms):
                if m in t2.index and np.isfinite(t2.loc[m, "p_exact_permutation"]):
                    ax.text(i, ax.get_ylim()[1] if False else 0.95, "p=%.2g" % t2.loc[m, "p_exact_permutation"], ha="center", fontsize=6,
                            transform=ax.get_xaxis_transform())
        ax.axhline(0, color="r", ls="--", lw=0.8)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms, rotation=30, ha="right")
        ax.set_ylabel("rho(scores of A, measured change in B)")
        ax.legend(frameon=False, fontsize=6, loc="lower left")
    ax.set_title("C  Do predictions transfer between cohorts?\n(p: within vs cross, exact permutation)", loc="left", fontweight="bold")
    # D: neurological pairs: ceiling vs own vs transfer
    ax = fig.add_subplot(gs[1, 0:2])
    nb = G.get("neuro_pairs")
    if nb is not None and len(nb):
        n0 = nb[(nb.model == P) & (nb.metric == "rho_signed")]
        prs = list(dict.fromkeys(zip(n0.cohort_A, n0.cohort_B)))
        ms = [m for m in ORDER if m in set(n0.method)]
        w = 0.8 / max(len(prs), 1)
        for j, (a, b) in enumerate(prs):
            e = n0[(n0.cohort_A == a) & (n0.cohort_B == b)].set_index("method").reindex(ms)
            x = np.arange(len(ms)) + (j - (len(prs) - 1) / 2.0) * w
            ax.bar(x - w * 0.25, e["rho_own_B"], width=w * 0.45, color="0.75", edgecolor="0.3", lw=0.4,
                   label="own predictions of B" if j == 0 else None)
            ax.bar(x + w * 0.25, e["rho_transfer_A_to_B"], width=w * 0.45, color=plt.cm.Purples(0.45 + 0.4 * j / max(len(prs) - 1, 1)),
                   edgecolor="0.3", lw=0.4, label="%s -> %s (transfer)" % (a, b))
            r = e["rho_measured_replication"].dropna()
            if len(r):
                ax.hlines(r.iloc[0], x.min() - w / 2, x.max() + w / 2, colors=plt.cm.Purples(0.45 + 0.4 * j / max(len(prs) - 1, 1)),
                          linestyles=":", lw=1)
        ax.axhline(0, color="r", lw=0.8)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels(ms)
        ax.set_ylabel("Spearman rho with measured change in B")
        ax.legend(frameon=False, fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.08))
        ax.set_title("D  Neurological cohorts: own predictions vs predictions transferred from the other cohort "
                     "(dotted: measured A vs B, the ceiling)", loc="left", fontweight="bold")
    else:
        ax.set_title("D  Neurological cohorts: fewer than two cohorts", loc="left", fontweight="bold")
        ax.set_axis_off()
    # E: marker transfer AUC
    ax = fig.add_subplot(gs[1, 2])
    cl = G.get("classification")
    if cl is not None and len(cl):
        k0 = min(cl["k"].dropna().unique()) if cl["k"].notna().any() else None
        c0 = cl[(cl.k == k0) & cl.marker_set.isin(["predicted markers of A (transfer)", "predicted markers of B (own)", "measured markers of A"])]
        sets = [("measured markers of A", "measured A"), ("predicted markers of A (transfer)", "predicted A"), ("predicted markers of B (own)", "predicted B")]
        cats = [c for c in ("within neurological", "within cancer", "cross-group") if c in set(c0.pair_type)]
        cc = {"within neurological": "#7b3294", "within cancer": "#e66101", "cross-group": "0.6"}
        for j, c in enumerate(cats):
            for i, (s_, lab) in enumerate(sets):
                v = (c0[(c0.pair_type == c) & (c0.marker_set == s_)]["auc"] - c0[(c0.pair_type == c) & (c0.marker_set == s_)]["null_mean"]).dropna().values
                x = i + (j - (len(cats) - 1) / 2.0) * 0.25
                if len(v):
                    ax.boxplot([v], positions=[x], widths=0.2, showfliers=False, patch_artist=True,
                               boxprops=dict(facecolor=cc[c], alpha=0.5, lw=0.5), medianprops=dict(color="k"))
            ax.plot([], [], "s", color=cc[c], label=c)
        ax.axhline(0, color="r", ls="--", lw=0.8)
        ax.set_xticks(range(len(sets)))
        ax.set_xticklabels([s[1] for s in sets])
        ax.set_ylabel("AUC in B minus random-set AUC (k=%s)" % k0)
        ax.legend(frameon=False, fontsize=6)
    ax.set_title("E  Markers from A used to classify B", loc="left", fontweight="bold")
    fig.suptitle("Disease groups and transfer between cohorts (model %s)" % P, fontsize=12, fontweight="bold", x=0.07, ha="left")
    _save(ctx, fig, "Fig8_disease_groups_and_transfer")


def fig_paired(ctx, R):
    """Fig9: what the transcriptome can tell about the metabolome of the same individuals, and what the GEM methods recover."""
    PR = R["paired"]
    s1, s3, pm = PR.get("individual"), PR.get("ceiling"), PR.get("ceiling_per_metabolite")
    i1 = PR.get("individual_per_metabolite")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    ax = axes[0]
    cks = sorted(s3["cohort"]) if s3 is not None and len(s3) else []
    data, labels, cols = [], [], []
    for k, ck in enumerate(cks):
        v = pm[(pm.cohort == ck) & pm.mapped_to_model]["oof_rho"].dropna().values
        data.append(v); labels.append(ck); cols.append("#4c72b0")
        if i1 is not None and len(i1):
            w = i1[(i1.cohort == ck) & (i1.method == "TIMBR-AC") & (i1.subset == "all individuals")]["rho"].dropna().values
            data.append(w); labels.append(""); cols.append("#c44e52")
    if data:
        bp = ax.boxplot([d if len(d) else [np.nan] for d in data], patch_artist=True, showfliers=False)
        for b, c in zip(bp["boxes"], cols):
            b.set_facecolor(c); b.set_alpha(0.6)
        ax.set_xticks(np.arange(1, len(data) + 1, 2) + 0.5)
        ax.set_xticklabels(cks, rotation=30, ha="right")
        ax.axhline(0, color="k", lw=0.8)
        ax.plot([], [], "s", color="#4c72b0", label="supervised ceiling (learned from other individuals)")
        ax.plot([], [], "s", color="#c44e52", label="TIMBR-AC, individual level")
        ax.legend(frameon=False, fontsize=7)
    ax.set_ylabel("Spearman rho with the same individual's metabolite level")
    ax.set_title("A  Individual level: per-metabolite agreement", loc="left", fontweight="bold")
    ax = axes[1]
    if s3 is not None and len(s3):
        conc = R.get("conc")
        P = ctx["cfg"].primary
        gem = conc[(conc.variant == "primary") & (conc.model == P)] if conc is not None else None
        x = np.arange(len(s3))
        ax.bar(x - 0.2, s3["group_ceiling_rho_mapped"], 0.4, color="#4c72b0", label="supervised ceiling (uses metabolomics)")
        if gem is not None and len(gem):
            best = gem[gem.method.isin(["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR"])].groupby("cohort")["rho_signed"].max()
            ax.bar(x + 0.2, best.reindex(s3["cohort"]).values, 0.4, color="#c44e52", label="best GEM method")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(s3["cohort"], rotation=30, ha="right")
        ax.set_ylabel("rho(predicted vs measured case-control change)")
        ax.legend(frameon=False, fontsize=7)
    ax.set_title("B  Group level: ceiling vs GEM methods", loc="left", fontweight="bold")
    ax = axes[2]
    if s3 is not None and "mech_share_enzymes_beat_random_p05" in s3:
        ax.bar(np.arange(len(s3)), 100 * s3["mech_share_enzymes_beat_random_p05"], color="#55a868")
        ax.axhline(5, color="r", ls="--", lw=0.8, label="expected by chance (5%)")
        ax.set_xticks(np.arange(len(s3)))
        ax.set_xticklabels(s3["cohort"], rotation=30, ha="right")
        ax.set_ylabel("% metabolites whose own enzymes correlate more than random genes")
        ax.legend(frameon=False, fontsize=7)
    ax.set_title("C  Enzyme-metabolite coupling", loc="left", fontweight="bold")
    _save(ctx, fig, "Fig9_paired_individuals")


def fig_flow(ctx, R):
    """Fig10: the information-flow chain."""
    FL = R["flow"]
    P = ctx["cfg"].primary
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    ax = axes[0, 0]
    rv = FL.get("reverse")
    if rv is not None and len(rv):
        r = rv[(rv.model == P) & rv.stage.str.match(r"^[1-5] ")].groupby("stage")["share_of_metabolomic_signal"].median()
        ax.barh(range(len(r)), 100 * r.values, color="#55a868")
        for i, v in enumerate(r.values):
            ax.text(100 * v + 1, i, "%.0f%%" % (100 * v), va="center", fontsize=8)
        ax.set_yticks(range(len(r)))
        ax.set_yticklabels([x.split(" ", 1)[1] for x in r.index], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 115)
        ax.set_xlabel("% of the measured metabolite change retained")
    ax.set_title("A  Metabolome -> model (reverse coverage)", loc="left", fontweight="bold")
    ax = axes[0, 1]
    tx = FL.get("taxonomy")
    if tx is not None and len(tx):
        t = tx[tx.model == P].groupby("category")["share_of_metabolites"].median().reindex(flow.STEP_ORDER).fillna(0)
        ax.barh(range(len(t)), 100 * t.values, color="#8172b2")
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t.index, fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("% of measured metabolites")
    ax.set_title("A  Where measured metabolites are lost", loc="left", fontweight="bold")
    ax = axes[0, 2]
    ab = FL.get("ablation")
    if ab is not None and len(ab):
        ms = [m for m in ("TIMBR-AC", "E-TIMBR", "TAMBOOR") if m in set(ab.method)]
        ax.boxplot([ab[ab.method == m]["network_dominance_median"].dropna().values for m in ms], patch_artist=True)
        ax.set_xticks(range(1, len(ms) + 1))
        ax.set_xticklabels(ms)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_ylim(-1, 1.05)
        ax.set_ylabel("Spearman(real scores, scores with scrambled expression)")
    ax.set_title("B  Network dominance (ablation)", loc="left", fontweight="bold")
    ax = axes[1, 0]
    at = FL.get("attribution")
    if at is not None and len(at):
        ax.hist(np.log10(at["effective_genes"].replace(0, np.nan).dropna() + 1), bins=30, color="#4c72b0")
        ax.set_xlabel("log10(effective number of genes driving a score + 1)")
        ax.set_ylabel("metabolites")
    ax.set_title("B  How many genes actually drive a score?", loc="left", fontweight="bold")
    ax = axes[1, 1]
    s = FL.get("attribution_summary")
    if s is not None and len(s):
        x = np.arange(len(s))
        ax.bar(x - 0.2, 100 * s["share_etimbr_sign_ambiguous"], 0.4, color="#c44e52", label="E-TIMBR sign set by the solver")
        if "driver_genes_beat_random_p05" in s:
            ax.bar(x + 0.2, 100 * s["driver_genes_beat_random_p05"], 0.4, color="#dd8452", label="driver genes beat random (p<0.05)")
        ax.axhline(5, color="k", ls="--", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(s["cohort"], rotation=30, ha="right")
        ax.set_ylabel("% of metabolites")
        ax.legend(frameon=False, fontsize=7)
    ax.set_title("B/C  Arbitrary optima and driver-gene coupling", loc="left", fontweight="bold")
    ax = axes[1, 2]
    ds = FL.get("distance_summary")
    if ds is not None and len(ds):
        d = ds[(ds.model == P) & (ds.neighbourhood == "shell")]
        for ck, g in d.groupby("cohort"):
            ax.plot(g["distance"], g["rho"], marker="o", lw=1, alpha=0.7, label=ck)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("network distance from the metabolite (reaction steps)")
        ax.set_ylabel("rho(local |t|, |measured change|)")
        ax.legend(frameon=False, fontsize=6, ncol=2)
    ax.set_title("C  Does local transcriptional change predict metabolite change?", loc="left", fontweight="bold")
    fig.tight_layout()
    _save(ctx, fig, "Fig10_information_flow_chain")


def fig_kcurve(ctx, R):
    """Fig12: classification with the algorithm's top-K metabolites vs random K-sets, over K (10-fold CV, leakage-free)."""
    kc = R["perturb"]["kcurve"]
    cks = sorted(kc["cohort"].unique())
    nc = 4
    nr = int(np.ceil(len(cks) / float(nc)))
    fig, axes = plt.subplots(nr, nc, figsize=(4.2 * nc, 3.4 * nr), squeeze=False)
    for i, ck in enumerate(cks):
        ax = axes[i // nc][i % nc]
        g = kc[kc.cohort == ck]
        n0 = g.drop_duplicates("k").sort_values("k")
        ax.fill_between(n0["k"], n0["null_q025"], n0["null_q975"], color="0.85", label="random sets (95%)")
        ax.plot(n0["k"], n0["null_median"], color="0.5", lw=1, ls="--")
        for m, gm in g.groupby("method"):
            gm = gm.sort_values("k")
            ln = ax.plot(gm["k"], gm["auc"], marker="o", ms=3, lw=1.2, color=COL.get(m), label=m)
            el = gm["elbow_k"].iloc[0]
            if np.isfinite(el):
                ax.axvline(el, color=ln[0].get_color(), lw=0.6, ls=":")
        ax.set_xscale("log")
        ax.set_title(ck, fontsize=9)
        ax.set_xlabel("K (top metabolites)")
        ax.set_ylabel("out-of-fold AUC")
        if i == 0:
            ax.legend(frameon=False, fontsize=6)
    for j in range(len(cks), nr * nc):
        axes[j // nc][j % nc].set_axis_off()
    fig.suptitle("Top-K predicted metabolites vs random K-sets (dotted: each algorithm's elbow K)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(ctx, fig, "Fig12_classification_k_curves")


def fig_perturb(ctx, R):
    """Fig13: in-silico perturbation - does the predicted direction move individuals towards the other group?"""
    s = R["perturb"]["summary"]
    K = 20 if (s.K == 20).any() else int(s.K.max())
    s = s[s.K == K]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, grp in zip(axes, ["controls -> disease direction", "cases -> control direction"]):
        g = s[s.shifted_group == grp].groupby("method")[["mean_shift_towards_target_algorithm", "mean_shift_null_direction",
                                                          "mean_shift_null_set", "mean_shift_oracle"]].median()
        x = np.arange(len(g))
        w = 0.2
        for k, (col, lab, c) in enumerate((("mean_shift_towards_target_algorithm", "algorithm direction", "#c44e52"),
                                           ("mean_shift_null_direction", "random direction", "0.6"),
                                           ("mean_shift_null_set", "random metabolites", "0.8"),
                                           ("mean_shift_oracle", "measured direction (upper bound)", "#4c72b0"))):
            ax.bar(x + (k - 1.5) * w, g[col].values, w, color=c, label=lab)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(g.index)
        ax.set_ylabel("change of predicted probability towards the target group")
        ax.set_title(grp.replace("->", "shifted in the"), fontsize=10, loc="left", fontweight="bold")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("In-silico perturbation of the top-%d metabolites by 1 SD (median over cohorts and classifiers; 10-fold CV)" % K,
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    _save(ctx, fig, "Fig13_in_silico_perturbation")


FIGURE_DATA = {
    "Fig0_benchmark_summary": ["B1_concordance.csv", "B3_meta_analysis.csv", "B2_swap_control.csv", "B4_label_permutation_null_points.csv",
                               "S6_information_flow.csv", "S3_gene_mapping_rates.csv", "S3_metabolite_mapping_rates.csv", "B0_coverage.csv",
                               "S5_verification.csv", "S6_disease_specificity.csv", "B2_swap_control_summary.csv"],
    "Fig1_concordance": ["B1_concordance.csv"], "Fig2_models": ["B3_meta_analysis.csv"], "Fig3_forest": ["B3_meta_analysis.csv"],
    "Fig4_label_permutation": ["B4_label_permutation_null_points.csv", "B1_concordance.csv"],
    "Fig5_disease_specificity": ["B5_cross_disease_summary.csv"], "Fig6_classification": ["B7_classification_utility.csv", "B7_classification_null.csv"],
    "F7_information_flow": ["S6_information_flow.csv"],
    "Fig8_disease_groups": ["G1_group_meta_analysis.csv", "G2_pairwise_transfer.csv", "G3_within_vs_cross_group_transfer.csv",
                            "G4_neurological_pairs.csv", "G5_marker_transfer_classification.csv"],
    "Fig9_paired": ["P1_individual_level_per_metabolite.csv", "P3_ceiling_summary.csv", "P3_ceiling_per_metabolite.csv", "B1_concordance.csv"],
    "Fig10_information_flow_chain": ["F1_reverse_flow.csv", "F1_coverage_taxonomy.csv", "F2_ablation_network_dominance.csv",
                                     "F3_attribution_per_metabolite.csv", "F3_attribution_summary.csv", "F5_distance_summary.csv"],
    "Fig12_classification_k_curves": ["K2_classification_k_curve.csv"],
    "Fig13_in_silico_perturbation": ["K1_perturbation_summary.csv"],
    "Extra_secretion_vs_pool": ["X1_pool_concordance.csv", "X1_pool_meta.csv", "X1_pool_per_metabolite.csv"],
    "Extra_metabolite_classes": ["X2_metabolite_classes.csv"],
    "Extra_equivalence": ["Q1_equivalence_lp_formulation.csv", "Q2_equivalence_rule_logic.csv"]}


def export_figure_data(ctx):
    """figure_data/<figure>/<table>.csv: every table each figure is drawn from, so all figures can be redrawn."""
    import shutil
    root = os.path.join(ctx["out"], "figure_data")
    rows = []
    for figname, tabs in FIGURE_DATA.items():
        for t in tabs:
            src = os.path.join(ctx["tables"], t)
            if os.path.isfile(src):
                d = os.path.join(root, figname)
                os.makedirs(d, exist_ok=True)
                shutil.copy2(src, os.path.join(d, t))
                rows.append({"figure": figname, "table": t})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(root, "INDEX.csv"), index=False)


def make_all(ctx, R):
    for name, fn, need in (("summary", fig_summary, ["conc"]), ("concordance", fig_concordance, ["conc"]), ("models", fig_models, ["meta"]), ("forest", fig_forest, ["meta"]),
                           ("labelperm", fig_labelperm, ["labelperm_points", "conc"]), ("invariance", fig_invariance, ["invariance"]),
                           ("classification", fig_classification, ["classification", "classification_null"]),
                           ("information", fig_information, ["information"]), ("groups", fig_groups, ["groups"]), ("paired", fig_paired, ["paired"]), ("flow", fig_flow, ["flow"]), ("kcurve", fig_kcurve, ["perturb"]),
                           ("perturbation", fig_perturb, ["perturb"])):
        if any(R.get(k) is None or len(R.get(k)) == 0 for k in need):
            LOG.info("  figure %s skipped (no data)", name)
            continue
        try:
            fn(ctx, R)
        except Exception as e:
            LOG.error("figure %s failed: %s\n%s", name, e, traceback.format_exc())
    try:
        export_figure_data(ctx)
    except Exception as e:
        LOG.error("figure data export failed: %s", e)
