"""Draws every main and supplementary figure of the manuscript from the pipeline results (300 dpi PDF and PNG).
Usage:  python make_figures.py <results folder> <output folder>      e.g.  python scripts/make_figures.py results figures"""
import os, sys, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "savefig.dpi": 300, "pdf.fonttype": 42})
P = "HumanGEM-1.11.0"
MODELS = ["HumanGEM-1.0.2", "HumanGEM-1.11.0", "HumanGEM-2.0.0", "HumanGEM-2.1.1", "Recon3D"]
METH = ["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR", "NEIGHBOUR"]
LP = ["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR"]
CT, CP, CN, CC = "#3b6fb6", "#e08a3c", "#7b4fa0", "#2a9d8f"
COH = ["breast", "ccRCC3", "ccRCC4", "coad", "pdac", "prostat", "ROSMAP_AD", "ROSMAP_MCI", "Mayo_AD", "Mayo_PSP"]
LAB = {"breast": "Breast", "ccRCC3": "ccRCC-3", "ccRCC4": "ccRCC-4", "coad": "Colon", "pdac": "PDAC", "prostat": "Prostate",
       "ROSMAP_AD": "ROSMAP AD", "ROSMAP_MCI": "ROSMAP MCI", "Mayo_AD": "Mayo AD", "Mayo_PSP": "Mayo PSP"}


def T(arm, f):
    return pd.read_csv(os.path.join(R, arm, "tables", f))


def base(c):
    return str(c).replace("_prot", "")


def tag(ax, s, x=None, y=None):
    """Panel letter written in front of the panel title, so that letters and titles can never overlap."""
    t = ax.get_title(loc="left")
    ax.set_title(r"$\bf{%s}$   %s" % (s, t), loc="left", pad=6)


def legends_outside(fig):
    """Every legend is placed below its own axes, outside the plotting area."""
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is None:
            continue
        h, l = ax.get_legend_handles_labels()
        title = leg.get_title().get_text()
        leg.remove()
        if not h:
            continue
        ax.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2 if len(h) > 2 else len(h), fontsize=5.3,
                  title=title or None, title_fontsize=5.3, frameon=False, handlelength=1.4, columnspacing=1.0)


def overlaps(fig, name):
    """Reports text or legend boxes of different panels that intersect (titles, axis labels, tick labels, legends)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = []
    for k, ax in enumerate(fig.axes):
        items = [ax.title, ax._left_title, ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels()
        if ax.get_legend():
            items.append(ax.get_legend())
        for it in items:
            try:
                if it.get_visible() and (not hasattr(it, "get_text") or it.get_text()):
                    boxes.append((k, it.get_window_extent(r)))
            except Exception:
                pass
    bad = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][0] != boxes[j][0] and boxes[i][1].overlaps(boxes[j][1]):
                bad += 1
    if bad:
        print("OVERLAP", name, bad)


def save(fig, name):
    legends_outside(fig)
    overlaps(fig, name)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("figure", name)


def heat(ax, mat, qmat=None, vmax=0.35, cmap="RdBu_r"):
    im = ax.imshow(mat.values.astype(float), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if np.isfinite(v):
                s = "%.2f" % v + ("*" if qmat is not None and np.isfinite(qmat.values[i, j]) and qmat.values[i, j] < 0.05 else "")
                ax.text(j, i, s, ha="center", va="center", fontsize=5.0, color="white" if abs(v) > 0.6 * vmax else "black")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([LAB.get(base(c), base(c)) for c in mat.columns], rotation=40, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    ax.spines[:].set_visible(False)
    return im


def conc(arm, model=P, variant="primary"):
    c = T(arm, "B1_concordance.csv")
    return c[(c.variant == variant) & (c.model == model)]


# ===================================================================================== Figure 1: design
def fig1():
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.25], width_ratios=[1.1, 1.0], hspace=0.38, wspace=0.42)
    ax = fig.add_subplot(gs[0, :])
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    steps = [("Paired omics", "10 comparisons\n848 paired\ntranscriptomes\n412 paired\nproteomes", "#dbe7f5"),
             ("Models", "5 consensus GEMs\nHuman-GEM 1.0.2\nto 2.1.1, Recon3D\n+ 10 tissue models", "#eeeeee"),
             ("Algorithms", "TIMBR, TIMBR-AC\nE-TIMBR, TAMBOOR\nbaselines:\nNEIGHBOUR, REPORTER", "#f9e3d0"),
             ("Evaluation", "group level\nindividual level\nclassification\nperturbation\nnegative controls", "#dff0ea"),
             ("Explanation", "omics information\ncoverage\ntransmission\nreception\ncode equivalence", "#ece2f3")]
    w, gap = 0.158, 0.04
    for k, (head, body, col) in enumerate(steps):
        x0 = 0.012 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x0, 0.04), w, 0.80, boxstyle="round,pad=0.008,rounding_size=0.02", fc=col, ec="0.45", lw=0.7))
        ax.text(x0 + w / 2, 0.75, head, ha="center", va="center", fontsize=7.4, fontweight="bold")
        ax.text(x0 + w / 2, 0.38, body, ha="center", va="center", fontsize=5.6, linespacing=1.3)
        if k < len(steps) - 1:
            ax.annotate("", xy=(x0 + w + gap - 0.004, 0.44), xytext=(x0 + w + 0.004, 0.44), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="0.3"))
    ax.set_title("Benchmark design", loc="left")
    tag(ax, "a")
    ax = fig.add_subplot(gs[1, 0])
    s = T("transcriptome", "S2_cohorts.csv").set_index("cohort").reindex(COH)
    sp = T("proteome", "S2_cohorts.csv")
    sp["base"] = sp.cohort.map(base)
    sp = sp.set_index("base")
    y = np.arange(len(COH))
    ax.barh(y, s.expr_cases, color=[CC if i < 6 else CN for i in range(len(COH))], height=0.62)
    ax.barh(y, -s.expr_controls, color="0.68", height=0.62)
    for i, ck in enumerate(COH):
        if ck in sp.index:
            ax.text(s.expr_cases.iloc[i] + 3, i, "+ proteome", va="center", fontsize=5.6, color=CP)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([LAB[c] for c in COH])
    ax.invert_yaxis()
    ax.set_xlim(-60, 150)
    ax.set_xticks([-50, 0, 50, 100])
    ax.set_xticklabels(["50", "0", "50", "100"])
    ax.set_xlabel("controls  |  cases (individuals)")
    ax.set_title("Cohorts (teal: cancer, purple: neurodegeneration)", loc="left", fontsize=7.2)
    tag(ax, "b")
    ax = fig.add_subplot(gs[1, 1])
    g = T("transcriptome", "S3_gene_mapping_rates.csv")
    mk = {"HumanGEM-1.0.2": ("o", "#8da0cb"), "HumanGEM-1.11.0": ("D", "k"), "HumanGEM-2.0.0": ("s", "#66c2a5"),
          "HumanGEM-2.1.1": ("^", "#fc8d62"), "Recon3D": ("v", "#c0392b")}
    for md, (m_, col) in mk.items():
        d = g[g.model == md].set_index("cohort").reindex(COH)
        ax.scatter(100 * d.rate_model_genes_matched, y, marker=m_, s=14, color=col, label=md.replace("HumanGEM-", "Human-GEM "), zorder=3)
    for i in range(len(COH)):
        ax.axhline(i, color="0.92", lw=0.6, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("model genes matched to expression (%)")
    ax.legend()
    ax.set_title("Gene mapping, all five models", loc="left", fontsize=7.2)
    tag(ax, "c")
    save(fig, "Fig1_design")


# ===================================================================================== Figure 2: benchmark
def fig2():
    fig = plt.figure(figsize=(7.4, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.6, 1.15, 1.5], wspace=0.55)
    for k, (arm, ttl) in enumerate((("transcriptome", "Transcriptome input"), ("proteome", "Proteome input"))):
        c = conc(arm)
        c = c[c.method.isin(METH + ["REPORTER"])].copy()
        cols = [x for x in COH if x in set(c.cohort.map(base))]
        c = c.assign(b=c.cohort.map(base))
        rep_ = c.method == "REPORTER"
        c.loc[rep_, "rho_signed"] = c.loc[rep_, "rho_abs"]
        c.loc[rep_, "q_signed"] = c.loc[rep_, "q_abs"]
        rows = METH + ["REPORTER"]
        m = c.pivot_table(index="method", columns="b", values="rho_signed").reindex(index=rows, columns=cols)
        q = c.pivot_table(index="method", columns="b", values="q_signed").reindex(index=rows, columns=cols)
        m.index = METH + ["REPORTER (|rho|)"]
        ax = fig.add_subplot(gs[0, k])
        im = heat(ax, m, q)
        if k == 1:
            ax.set_yticklabels([])
        ax.set_title(ttl, loc="left")
        tag(ax, "ab"[k], -0.25 if k == 0 else -0.08)
    cax = fig.add_axes([0.13, -0.16, 0.36, 0.025])
    fig.colorbar(im, cax=cax, orientation="horizontal", label="Spearman rho, predicted vs measured change (* q < 0.05)")
    ax = fig.add_subplot(gs[0, 2])
    m = T("transcriptome", "B3_meta_analysis.csv")
    mr = m[(m.variant == "primary") & (m.metric == "rho_abs") & (m.method == "REPORTER")]
    m = pd.concat([m[(m.variant == "primary") & (m.metric == "rho_signed") & m.method.isin(METH)], mr])
    off = np.linspace(-0.3, 0.3, len(MODELS))
    METH2 = METH + ["REPORTER"]
    for j, md in enumerate(MODELS):
        d = m[m.model == md].set_index("method").reindex(METH2)
        col = "#c0392b" if md == "Recon3D" else ("k" if md == P else "0.6")
        ax.errorbar(d.rho_pooled, np.arange(len(METH2)) + off[j], xerr=[d.rho_pooled - d.ci_lo, d.ci_hi - d.rho_pooled], fmt="o", ms=2.8,
                    lw=0.8, color=col, label=md.replace("HumanGEM-", "Human-GEM "))
    ax.axvline(0, color="k", lw=0.5, ls="--")
    ax.set_yticks(range(len(METH2)))
    ax.set_yticklabels(METH + ["REPORTER (|rho|)"])
    ax.invert_yaxis()
    ax.set_xlabel("pooled rho (95% CI, 8 families)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.18), ncol=2, fontsize=5.8)
    ax.set_title("Pooled, five models", loc="left")
    tag(ax, "c", -0.32)
    save(fig, "Fig2_benchmark")


# ===================================================================================== Figure 3: direction and utility
def fig3():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), gridspec_kw={"wspace": 0.45, "hspace": 1.0})
    axes = [axes[0, 0], axes[0, 1], axes[1, 1], axes[1, 0]]
    ax = axes[0]
    w = 0.2
    for k, (arm, col) in enumerate((("transcriptome", CT), ("proteome", CP))):
        s = T(arm, "K1_perturbation_summary.csv")
        s = s[(s.K == 20) & s.shifted_group.str.startswith("controls")]
        g = s.groupby("method")[["mean_shift_towards_target_algorithm", "mean_shift_null_direction", "mean_shift_oracle"]].median().reindex(LP)
        x = np.arange(len(LP)) + (k - 0.5) * 0.42
        ax.bar(x - w / 2, 100 * (g.mean_shift_towards_target_algorithm - g.mean_shift_null_direction), w, color=col, label="%s: predicted direction" % arm)
        ax.bar(x + w / 2, 100 * (g.mean_shift_oracle - g.mean_shift_null_direction), w, color=col, alpha=0.35, label="%s: measured direction" % arm)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(LP)))
    ax.set_xticklabels(LP, rotation=30, ha="right")
    ax.set_ylabel("extra shift towards disease\n(probability points vs random direction)")
    ax.legend(fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    ax.set_title("In-silico perturbation (top 20, 1 SD)", loc="left")
    tag(ax, "a", -0.28)
    ax = axes[1]
    for arm, ls in (("transcriptome", "-"), ("proteome", "--")):
        k = T(arm, "K2_classification_k_curve.csv")
        for m, col in zip(LP, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]):
            g = k[k.method == m].groupby("k")["auc_gain_over_random_median"].median()
            ax.plot(g.index, g.values, ls=ls, color=col, lw=1.1, marker="o", ms=2, label=m if arm == "transcriptome" else None)
            if arm == "transcriptome":
                el = k[k.method == m]["elbow_k"].median()
                ax.axvline(el, color=col, lw=0.5, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("K (top predicted metabolites)")
    ax.set_ylabel("AUC gain over random K-sets\n(median over comparisons)")
    ax.legend(fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, title="solid: transcriptome, dashed: proteome; dotted: data-driven K", title_fontsize=5.2)
    ax.set_title("Classification vs random sets", loc="left")
    tag(ax, "b", -0.25)
    ax = axes[2]
    c = T("transcriptome", "B1_concordance.csv")
    own = c[(c.variant == "primary") & (c.model == "Recon3D") & (c.method == "TIMBR-AC")].rho_signed.values
    sw = T("transcriptome", "B2_swap_control.csv")
    oth = sw[(sw.model == "Recon3D") & (sw.method == "TIMBR-AC")].rho_signed.dropna().values
    ax.boxplot([own, oth], widths=0.5, showfliers=False, medianprops=dict(color="k"))
    rng = np.random.default_rng(1)
    ax.scatter(1 + rng.uniform(-0.1, 0.1, len(own)), own, s=8, color="#c0392b", zorder=3)
    ax.scatter(2 + rng.uniform(-0.15, 0.15, len(oth)), oth, s=3, color="0.55", zorder=3)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["same\ndisease", "other\ndisease"])
    ax.set_ylabel("rho with measured change")
    s = T("transcriptome", "B2_swap_control_summary.csv")
    p = s[(s.model == "Recon3D") & (s.method == "TIMBR-AC") & (s.metric == "rho_signed")].p_wilcoxon.iloc[0]
    ax.set_title("Recon3D, TIMBR-AC (p = %.3f)" % p, loc="left")
    tag(ax, "d")
    ax = axes[3]
    k = T("proteome", "K2_classification_k_curve.csv")
    g = k[k.cohort == "ROSMAP_AD_prot"]
    n0 = g.drop_duplicates("k").sort_values("k")
    ax.fill_between(n0.k, n0.null_q025, n0.null_q975, color="0.88", label="random K-sets (95%)")
    ax.plot(n0.k, n0.null_median, color="0.5", lw=0.8, ls="--")
    for m, col in zip(LP, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]):
        h = g[g.method == m].sort_values("k")
        ax.plot(h.k, h.auc, color=col, lw=1.1, marker="o", ms=2.5, label=m)
        sig = h[h.p_vs_random < 0.05]
        ax.scatter(sig.k, sig.auc, s=22, facecolors="none", edgecolors=col, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("K (top predicted metabolites)")
    ax.set_ylabel("out-of-fold AUC")
    ax.legend()
    ax.set_title("ROSMAP AD, proteome input (circles: p < 0.05)", loc="left")
    tag(ax, "c")
    save(fig, "Fig3_direction")


# ===================================================================================== Figure 4: information exists
def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8), gridspec_kw={"width_ratios": [2.2, 0.9, 1.2], "wspace": 0.55})
    ax = axes[0]
    rows = []
    for arm in ("transcriptome", "proteome"):
        s = T(arm, "P3_ceiling_summary.csv")
        p1 = T(arm, "P1_individual_level_summary.csv")
        g = p1[(p1.subset == "all individuals") & (p1.method == "TIMBR-AC")].set_index("cohort").median_rho
        for _, r in s.iterrows():
            rows.append((base(r.cohort), arm, r.median_oof_rho, r.null_median_oof_rho, g.get(r.cohort, np.nan)))
    D = pd.DataFrame(rows, columns=["c", "arm", "ceil", "null", "gem"])
    D["o"] = D.c.map(lambda x: COH.index(x)) + D.arm.map({"transcriptome": 0, "proteome": 0.5})
    D = D.sort_values("o").reset_index(drop=True)
    x = np.arange(len(D))
    ax.bar(x - 0.27, D.ceil, 0.27, color=[CT if a == "transcriptome" else CP for a in D.arm], label="learned from expression (supervised)")
    ax.bar(x, D.null, 0.27, color="0.75", label="pairing shuffled within groups")
    ax.bar(x + 0.27, D.gem, 0.27, color="#c0392b", label="TIMBR-AC, per individual")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([LAB[c] + (" (P)" if a == "proteome" else "") for c, a in zip(D.c, D.arm)], rotation=55, ha="right", fontsize=6)
    ax.set_ylabel("median rho with the same\nindividual's metabolite level")
    ax.legend(fontsize=5.4, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3)
    ax.set_title("Same-individual prediction", loc="left")
    tag(ax, "a", -0.13)
    ax = axes[1]
    for k, (arm, col) in enumerate((("transcriptome", CT), ("proteome", CP))):
        s = T(arm, "P3_ceiling_summary.csv")
        v = 100 * s.share_metabolites_q10.values
        ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.12, 0.12, len(v)), v, s=10, color=col)
        ax.hlines(np.median(v), k - 0.25, k + 0.25, color="k", lw=1)
        ax.text(k, np.median(v) + 3, "%.0f%%" % np.median(v), ha="center", fontsize=6.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["transcr.", "proteome"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("% metabolites predictable (FDR < 10%)")
    ax.set_title("Share predictable", loc="left")
    tag(ax, "b", -0.45)
    ax = axes[2]
    g = T("transcriptome", "G4_neurological_pairs.csv")
    g = g[(g.model == P) & (g.cohort_A == "ROSMAP_AD") & (g.cohort_B == "Mayo_AD")]
    meas = g.rho_measured_replication.iloc[0]
    c = conc("transcriptome")
    ax.bar(0, meas, 0.55, color="#2e8b57")
    ax.text(0, meas + 0.02, "%.2f" % meas, ha="center", fontsize=6.5)
    for i, m in enumerate(LP):
        for k, (ck, col) in enumerate((("ROSMAP_AD", "#8c564b"), ("Mayo_AD", "#c0392b"))):
            v = float(c[(c.cohort == ck) & (c.method == m)].rho_signed.iloc[0])
            ax.bar(1 + i + (k - 0.5) * 0.36, v, 0.34, color=col, label=("predicted, %s" % LAB[ck]) if i == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["measured\nROSMAP vs Mayo"] + LP, rotation=40, ha="right", fontsize=6)
    ax.set_ylabel("Spearman rho")
    ax.legend(fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=1)
    ax.set_title("Two AD cohorts agree", loc="left")
    tag(ax, "c", -0.3)
    save(fig, "Fig4_information")


# ===================================================================================== Figure 5: information flow
def fig5():
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.6), gridspec_kw={"wspace": 0.5, "hspace": 1.05})
    axes = axes.ravel()
    ax = axes[0]
    st = ["1 transcriptome", "2 model genes", "3 reaction weights", "4 optimal solutions"]
    for arm, col in (("transcriptome", CT), ("proteome", CP)):
        f = T(arm, "S6_information_flow.csv")
        f = f[f.model == P]
        e = f[f.stage.isin(st)].groupby("stage").entropy.median().reindex(st)
        me = f[f.stage == "6 measured metabolites"].entropy.median()
        ax.plot(range(4), e.values, marker="o", ms=3, color=col, label=arm)
        ax.plot([3, 4], [e.values[-1], me], ls=":", color=col)
        ax.scatter([4], [me], marker="D", s=14, color=col, zorder=3)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["input", "genes", "weights", "fluxes", "metab."], fontsize=6)
    ax.set_ylabel("normalised entropy")
    ax.legend(fontsize=5.6, loc="lower left")
    ax.set_title("Signal concentration", loc="left")
    tag(ax, "a", -0.38)
    ax = axes[1]
    vals = []
    for arm in ("transcriptome", "proteome"):
        f = T(arm, "S6_information_flow.csv")
        f = f[f.model == P]
        vals.append((100 * f[f.stage == "2 model genes"].share_carried.median(), 100 * f[f.stage == "4 optimal solutions"].share_carried.median()))
    x = np.arange(2)
    ax.bar(x - 0.18, [vals[0][0], vals[0][1]], 0.36, color=CT, label="transcriptome")
    ax.bar(x + 0.18, [vals[1][0], vals[1][1]], 0.36, color=CP, label="proteome")
    for k in range(2):
        for i in range(2):
            ax.text(i + (k - 0.5) * 0.36, vals[k][i] + 1, "%.0f" % vals[k][i], ha="center", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(["on model\ngenes", "in optimal\nfluxes"], fontsize=6.3)
    ax.set_ylabel("% of signal carried forward")
    ax.legend(fontsize=5.6)
    ax.set_title("Signal carried forward", loc="left")
    tag(ax, "b", -0.38)
    ax = axes[2]
    meths = ["TIMBR-AC", "E-TIMBR", "TAMBOOR"]
    for k, (arm, col) in enumerate((("transcriptome", CT), ("proteome", CP))):
        a = T(arm, "F2_ablation_network_dominance.csv")
        for i, m in enumerate(meths):
            v = a[a.method == m]
            xs = i + (k - 0.5) * 0.36
            ax.scatter(np.full(len(v), xs - 0.07), v.concordance_real, s=6, color=col, label=("%s, real" % arm) if i == 0 else None)
            ax.scatter(np.full(len(v), xs + 0.07), v.concordance_scrambled_median, s=9, marker="x", lw=0.6, color=col,
                       label=("%s, scrambled" % arm) if i == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(3))
    ax.set_xticklabels(meths, fontsize=6.3)
    ax.set_ylabel("rho with measured change")
    ax.legend(fontsize=5.0, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.set_title("Real vs scrambled expression", loc="left")
    tag(ax, "c", -0.38)
    eff, amb = [], []
    for arm in ("transcriptome", "proteome"):
        f = T(arm, "F3_attribution_summary.csv")
        eff.append(f.median_effective_genes.values)
        amb.append(100 * f.share_etimbr_sign_ambiguous.values)
    for ax, data, ttl, yl, t in ((axes[3], eff, "Genes driving each score", "effective genes per score", "d"),
                                 (axes[4], amb, "E-TIMBR sign set by solver", "% of metabolites", "e")):
        for k, (v, col) in enumerate(zip(data, (CT, CP))):
            ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-0.12, 0.12, len(v)), v, s=10, color=col)
            ax.hlines(np.median(v), k - 0.25, k + 0.25, color="k", lw=1)
            ax.text(k + 0.3, np.median(v), "%.0f" % np.median(v), fontsize=6.5, va="center")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["transcriptome", "proteome"], fontsize=6.3)
        ax.set_xlim(-0.6, 1.8)
        ax.set_ylabel(yl)
        ax.set_title(ttl, loc="left")
        tag(ax, t, -0.38)
    ax = axes[5]
    lab, v2, c2 = [], [], []
    for arm, col in (("transcriptome", CT), ("proteome", CP)):
        s = T(arm, "P3_ceiling_summary.csv")
        f = T(arm, "F3_attribution_summary.csv")
        lab += ["own\nenzymes", "score\ndrivers"]
        v2 += [100 * s.mech_share_enzymes_beat_random_p05.median(), 100 * f.driver_genes_beat_random_p05.median()]
        c2 += [col, col]
    ax.bar(range(4), v2, color=c2)
    ax.axhline(5, color="#c0392b", ls="--", lw=0.8, label="expected by chance (5%)")
    for i, v in enumerate(v2):
        ax.text(i, v + 0.3, "%.1f" % v, ha="center", fontsize=6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(lab, fontsize=5.4)
    ax.legend()
    ax.set_ylabel("% coupled beyond random genes")
    ax.set_title("Enzyme-metabolite coupling", loc="left")
    tag(ax, "f", -0.38)
    save(fig, "Fig5_flow")


# ===================================================================================== Figure 6: trust
def fig6():
    fig, axes = plt.subplots(1, 3, figsize=(7.8, 2.8), gridspec_kw={"wspace": 0.85})
    ax = axes[0]
    for arm, col in (("transcriptome", CT), ("proteome", CP)):
        q = T(arm, "Q1_equivalence_lp_formulation.csv")
        ax.scatter(q.network_demand_original_formulation, q.network_demand_pipeline, s=8, color=col, label="%s (max rel. diff %.0e)" % (arm, q.relative_difference.max()))
    lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lim, lim, "k--", lw=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("network demand, original formulation")
    ax.set_ylabel("network demand, this study")
    ax.legend(fontsize=5.3, loc="upper left")
    ax.set_title("Equivalence with original TIMBR", loc="left")
    tag(ax, "a", -0.3)
    ax = axes[1]
    t1 = pd.read_csv(os.path.join(R, "tissue_comparison", "T1_generic_vs_tissue_per_cohort.csv"))
    t1 = t1[t1.method.isin(METH)]
    for m, col in zip(METH, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "0.4"]):
        g = t1[t1.method == m]
        ax.scatter(g.rho_generic, g.rho_tissue, s=9, color=col, label=m)
    ax.plot([-0.35, 0.35], [-0.35, 0.35], "k--", lw=0.5)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.axvline(0, color="0.8", lw=0.5)
    ax.set_xlim(-0.35, 0.35)
    ax.set_ylim(-0.35, 0.35)
    ax.set_xlabel("rho, generic Human-GEM 1.11.0")
    ax.set_ylabel("rho, cohort-specific tissue model")
    ax.legend(fontsize=5.3, loc="upper left")
    ax.set_title("Generic vs tissue models", loc="left")
    tag(ax, "b", -0.3)
    ax = axes[2]
    gm = T("transcriptome", "X1_pool_meta.csv")
    tm = pd.read_csv(os.path.join(R, "tissue_comparison", "T3_tissue_secretion_vs_pool_meta.csv"))
    scores = ["production", "consumption", "net_pool"]
    for k, (d, lab, col) in enumerate(((gm, "generic", "k"), (tm, "tissue", "#c0392b"))):
        e = d[d.method == "TIMBR-AC"].set_index("score").reindex(scores)
        y = np.arange(3) + (k - 0.5) * 0.3
        ax.errorbar(e.rho_pooled, y, xerr=[e.rho_pooled - e.ci_lo, e.ci_hi - e.rho_pooled], fmt="o", ms=3, color=col, lw=0.8, label=lab)
    ax.axvline(0, color="k", lw=0.5, ls="--")
    ax.set_yticks(range(3))
    ax.set_yticklabels(["production\n(secretion)", "consumption", "net pool"])
    ax.invert_yaxis()
    ax.set_xlabel("pooled rho (TIMBR-AC, 95% CI)")
    ax.legend(fontsize=5.8, loc="upper right")
    ax.set_title("Secretion vs tissue pool", loc="left")
    tag(ax, "c", -0.45)
    save(fig, "Fig6_trust")


# ===================================================================================== supplementary figures
def figS1():
    tx = T("transcriptome", "F1_coverage_taxonomy.csv")
    tx = tx[tx.model == P]
    cats = ["scored (accepted)", "exchange reaction, not producible under the medium", "in model, no exchange reaction",
            "not in model (or ambiguous / conflicting)", "duplicate of a better-supported name", "unidentified feature"]
    cols = ["#2a9d8f", "#8ecae6", "#ffb703", "#e76f51", "0.7", "0.4"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.6})
    for ax, val, ttl in ((axes[0], "share_of_metabolites", "share of measured metabolites"),
                         (axes[1], "share_of_metabolomic_signal", "share of measured metabolic change")):
        m = tx.pivot_table(index="cohort", columns="category", values=val).reindex(index=COH, columns=cats).fillna(0)
        left = np.zeros(len(m))
        for c, col in zip(cats, cols):
            ax.barh(range(len(m)), 100 * m[c], left=left, color=col, label=c, height=0.7)
            left += 100 * m[c].values
        ax.set_yticks(range(len(m)))
        ax.set_yticklabels([LAB[c] for c in m.index])
        ax.invert_yaxis()
        ax.set_xlabel("%")
        ax.set_title(ttl, loc="left")
    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.3, -0.18), ncol=3, fontsize=5.5)
    save(fig, "FigS1_mapping_taxonomy")


def figS2():
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.4), gridspec_kw={"hspace": 0.85, "wspace": 0.35})
    for ax, md in zip(axes.ravel(), [m for m in MODELS if m != P]):
        c = conc("transcriptome", md)
        c = c[c.method.isin(METH)]
        m = c.pivot_table(index="method", columns="cohort", values="rho_signed").reindex(index=METH, columns=COH)
        q = c.pivot_table(index="method", columns="cohort", values="q_signed").reindex(index=METH, columns=COH)
        heat(ax, m, q)
        ax.set_title(md.replace("HumanGEM-", "Human-GEM "), loc="left")
    save(fig, "FigS2_all_models")


def figS3():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), gridspec_kw={"wspace": 0.5})
    c = conc("transcriptome")
    sw = T("transcriptome", "B2_swap_control.csv")
    sw = sw[sw.model == P]
    lp = T("transcriptome", "B4_label_permutation_null_points.csv")
    for ax, null, ttl in ((axes[0], sw, "other disease"), (axes[1], lp, "permuted labels")):
        for i, m in enumerate(LP):
            a = c[c.method == m].rho_signed.values
            b = null[null.method == m].rho_signed.dropna().values
            ax.boxplot([a], positions=[i - 0.18], widths=0.3, showfliers=False, patch_artist=True, boxprops=dict(facecolor=CT, alpha=0.6))
            ax.boxplot([b], positions=[i + 0.18], widths=0.3, showfliers=False, patch_artist=True, boxprops=dict(facecolor="0.8"))
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(LP)))
        ax.set_xticklabels(LP)
        ax.set_ylabel("rho with measured change")
        ax.set_title("Correct disease (blue) vs %s (grey)" % ttl, loc="left", fontsize=6.8)
        tag(ax, "a" if ax is axes[0] else "b")
    save(fig, "FigS3_negative_controls")


def figS4():
    m = T("transcriptome", "B3_meta_analysis.csv")
    m = m[m.model == P]
    refs = [("primary", "rho_signed", "rank-biserial"), ("ref:adjusted_t", "rho_signed", "covariate-adjusted"),
            ("ref:shap_logistic", "rho_signed", "SHAP logistic"), ("primary", "rho_abs", "|rank-biserial|"),
            ("ref:shap_forest", "rho_abs", "SHAP forest"), ("ref:rfe_logistic", "rho_abs", "RFE")]
    mat = pd.DataFrame(index=METH, columns=[r[2] for r in refs], dtype=float)
    pm = mat.copy()
    for v, met, lab in refs:
        d = m[(m.variant == v) & (m.metric == met)].set_index("method")
        for me in METH:
            if me in d.index:
                mat.loc[me, lab] = d.loc[me, "rho_pooled"]
                pm.loc[me, lab] = d.loc[me, "p"]
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    im = heat(ax, mat, pm, vmax=0.2)
    ax.set_xticklabels(mat.columns, rotation=30, ha="right")
    fig.colorbar(im, ax=ax, fraction=0.04, label="pooled rho (* p < 0.05)")
    ax.set_title("Concordance with alternative references (Human-GEM 1.11.0, pooled)", loc="left")
    save(fig, "FigS4_alternative_references")


def figS5():
    rows = []
    for arm in ("transcriptome", "proteome"):
        k = T(arm, "K2_classification_k_curve.csv")
        k["arm"] = arm
        rows.append(k)
    K = pd.concat(rows)
    K["b"] = K.cohort.map(base) + K.arm.map({"transcriptome": "", "proteome": " (P)"})
    panels = [c for c in COH] + [c + " (P)" for c in ["ROSMAP_AD", "ROSMAP_MCI", "Mayo_AD", "Mayo_PSP"]]
    fig, axes = plt.subplots(4, 4, figsize=(7.6, 8.6), gridspec_kw={"hspace": 1.1, "wspace": 0.6})
    for ax, pn in zip(axes.ravel(), panels):
        g = K[K.b == pn]
        if not len(g):
            ax.set_axis_off()
            continue
        n0 = g.drop_duplicates("k").sort_values("k")
        ax.fill_between(n0.k, n0.null_q025, n0.null_q975, color="0.88")
        ax.plot(n0.k, n0.null_median, color="0.5", lw=0.8, ls="--")
        for m, col in zip(LP, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]):
            h = g[g.method == m].sort_values("k")
            ax.plot(h.k, h.auc, color=col, lw=0.9, marker="o", ms=1.5, label=m)
        ax.set_xscale("log")
        nm = pn.replace(" (P)", "")
        ax.set_title(LAB[nm] + (" (prot.)" if "(P)" in pn else ""), fontsize=6.2)
        ax.set_xticks([1, 5, 20, 50])
        ax.set_xticklabels(["1", "5", "20", "50"], fontsize=5.5)
        ax.tick_params(axis="y", labelsize=5.5)
        ax.set_xlabel("K", fontsize=6)
        ax.set_ylabel("AUC", fontsize=6)
    axes.ravel()[-2].set_axis_off()
    axes.ravel()[-1].set_axis_off()
    from matplotlib.patches import Patch
    h, l = axes.ravel()[0].get_legend_handles_labels()
    h += [Patch(color="0.88"), plt.Line2D([], [], color="0.5", ls="--")]
    l += ["random K-sets (95% range)", "random K-sets (median)"]
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=6.5, frameon=False)
    save(fig, "FigS5_k_curves_by_cohort")


def figS6():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.3})
    for ax, arm in zip(axes, ("transcriptome", "proteome")):
        s = T(arm, "K1_perturbation_summary.csv")
        s = s[(s.K == 20) & s.shifted_group.str.startswith("controls")]
        s["extra"] = 100 * (s.mean_shift_towards_target_algorithm - s.mean_shift_null_direction)
        g = s.pivot_table(index="method", columns="classifier", values="extra", aggfunc="median").reindex(LP)
        g.plot.bar(ax=ax, width=0.75, rot=0)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel("extra shift vs random direction\n(probability points, median over comparisons)")
        ax.set_title("%s input" % arm.capitalize(), loc="left")
        ax.legend(fontsize=5.5)
    save(fig, "FigS6_perturbation_by_classifier")


def figS7():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw={"wspace": 0.85, "width_ratios": [1.15, 0.9]})
    g = T("transcriptome", "G2_pairwise_transfer.csv")
    g = g[g.model == P].drop_duplicates(["cohort_A", "cohort_B"])
    m = g.pivot_table(index="cohort_A", columns="cohort_B", values="rho_measured_replication").reindex(index=COH, columns=COH)
    im = heat(axes[0], m, vmax=0.6)
    axes[0].set_yticklabels([LAB[c] for c in COH])
    fig.colorbar(im, ax=axes[0], fraction=0.04, label="rho, measured A vs measured B")
    axes[0].set_title("Replication of measured changes", loc="left")
    gm = T("transcriptome", "G1_group_meta_analysis.csv")
    gm = gm[(gm.model == P) & (gm.variant == "primary") & (gm.metric == "rho_signed") & gm.method.isin(METH)]
    ax = axes[1]
    for k, (grp, col) in enumerate((("neurological", CN), ("cancer", CC))):
        d = gm[gm.group == grp].set_index("method").reindex(METH)
        y = np.arange(len(METH)) + (k - 0.5) * 0.3
        ax.errorbar(d.rho_pooled, y, xerr=[d.rho_pooled - d.ci_lo, d.ci_hi - d.rho_pooled], fmt="o", ms=3, color=col, lw=0.8, label=grp)
    ax.axvline(0, color="k", lw=0.5, ls="--")
    ax.set_yticks(range(len(METH)))
    ax.set_yticklabels(METH)
    ax.invert_yaxis()
    ax.set_xlabel("pooled rho (95% CI)")
    ax.legend(fontsize=6)
    ax.set_title("Neurological vs cancer", loc="left")
    save(fig, "FigS7_cohort_pairs")


def figS8():
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 1.05, "width_ratios": [1.0, 1.15]})
    d = T("transcriptome", "F5_distance_summary.csv")
    d = d[(d.model == P) & (d.neighbourhood == "shell")]
    ax = axes[0]
    for ck, g in d.groupby("cohort"):
        ax.plot(g.distance, g.rho, marker="o", ms=2.5, lw=0.8, color=CN if ck in COH[6:] else CC, alpha=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("network distance (reaction steps)")
    ax.set_ylabel("rho(local |t|, |measured change|)")
    ax.set_title("Local transcriptional change vs\nmetabolite change (teal: cancer, purple: neuro)", loc="left", fontsize=7)
    x = T("transcriptome", "X2_metabolite_classes.csv").set_index("class")
    cols = ["rho_TIMBR", "rho_TIMBR-AC", "rho_E-TIMBR", "rho_TAMBOOR", "rho_NEIGHBOUR", "supervised_ceiling_median_oof_rho"]
    m = x[cols]
    m.columns = ["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR", "NEIGHB.", "ceiling"]
    heat(axes[1], m, vmax=0.5)
    axes[1].set_xticklabels(m.columns, rotation=30, ha="right")
    axes[1].set_yticklabels(["%s (n=%d)" % (i, n) for i, n in zip(m.index, x.metabolite_cohort_pairs)], fontsize=6)
    axes[1].set_title("By metabolite class (RefMet)", loc="left")
    save(fig, "FigS8_distance_classes")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, figS1, figS2, figS3, figS4, figS5, figS6, figS7, figS8):
        try:
            f()
        except Exception as e:
            import traceback
            print("FAILED", f.__name__, e)
            traceback.print_exc()
