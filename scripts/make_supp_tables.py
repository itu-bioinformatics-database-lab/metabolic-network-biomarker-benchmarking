"""Writes supp_tables.tex (all supplementary tables) from the pipeline results folder.  Usage: python scripts/make_supp_tables.py results"""
import os, sys, numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"
P = "HumanGEM-1.11.0"
T = lambda a, f: pd.read_csv(os.path.join(R, a, "tables", f))
LAB = {"breast": "Breast", "ccRCC3": "ccRCC-3", "ccRCC4": "ccRCC-4", "coad": "Colon", "pdac": "PDAC", "prostat": "Prostate",
       "ROSMAP_AD": "ROSMAP AD", "ROSMAP_MCI": "ROSMAP MCI", "Mayo_AD": "Mayo AD", "Mayo_PSP": "Mayo PSP"}
def esc(x):
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x): return "--"
        return ("%.3g" % x) if abs(x) < 1e-3 and x != 0 else ("%.3f" % x).rstrip("0").rstrip(".") if abs(x) < 10 else "%.0f" % x
    s = str(x).replace("_prot", " (prot.)")
    for k, v in LAB.items(): s = s.replace(k, v) if s.startswith(k) else s
    return s.replace("_", "\\_\\allowbreak{}").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")
def table(df, label, caption, cols=None, size="\\scriptsize"):
    """longtable with wrapping p-columns; wide tables (more than 7 columns) are set in landscape so that nothing overflows."""
    df = df[cols] if cols else df
    n = df.shape[1]
    land = n > 7
    width = "\\linewidth"
    spec = "".join(">{\\raggedright\\arraybackslash}p{\\dimexpr(%s-%d\\tabcolsep)/%d\\relax}" % (width, 2 * n, n) for _ in range(n))
    head = " & ".join("\\textbf{%s}" % esc(c).replace("\\_", " ") for c in df.columns) + "\\\\"
    out = ["\\begin{longtable}{%s}" % spec, "\\caption{%s}\\label{%s}\\\\" % (caption, label), "\\toprule", head, "\\midrule",
           "\\endfirsthead", "\\toprule", head, "\\midrule", "\\endhead"]
    for _, r in df.iterrows():
        out.append(" & ".join(esc(v) for v in r.values) + "\\\\")
    out += ["\\bottomrule", "\\end{longtable}"]
    body = "{%s\n%s\n}\n" % ("\\tiny" if n > 5 else size, "\n".join(out))
    return ("\\begin{landscape}\n%s\\end{landscape}\n" % body) if land else body


L = []
c = pd.concat([T("transcriptome", "S2_cohorts.csv").assign(data="transcriptome"), T("proteome", "S2_cohorts.csv").assign(data="proteome")])
c = c.rename(columns={"expr_cases": "cases", "expr_controls": "controls", "genes": "genes/proteins", "expression_scale": "scale", "frac_genes_fdr05": "share DE (FDR<0.05)"})
L.append(table(c, "stab:cohorts", "Comparisons, paired individuals, expression scale and differential expression.", ["cohort", "data", "cases", "controls", "genes/proteins", "scale", "share DE (FDR<0.05)"]))
m = T("transcriptome", "S3_metabolite_mapping_rates.csv"); m = m[m.model == P]
L.append(table(m, "stab:mapping", "Metabolite mapping (Human-GEM 1.11.0). Rates relative to identified metabolites; per-metabolite decisions in S3\\_metabolite\\_mapping\\_audit.csv; gene mapping in S3\\_gene\\_mapping\\_rates.csv.",
               ["cohort", "measured_usable", "identified", "refmet_standardised", "found_in_model", "accepted", "rate_accepted", "accepted_tier1", "accepted_tier2", "accepted_tier3", "accepted_tier4", "n_conflict", "n_ambiguous"]))
g = T("transcriptome", "S3_gene_mapping_rates.csv"); g = g[g.model == P]
L.append(table(g, "stab:genes", "Gene mapping (Human-GEM 1.11.0).", ["cohort", "model_genes", "model_genes_matched", "rate_model_genes_matched", "expression_genes_used", "matched_by_current_symbol", "matched_by_previous_symbol", "matched_by_alias_symbol"]))
mf = T("transcriptome", "S1_model_files.csv"); pr = T("transcriptome", "S1_producible_metabolites.csv").pivot_table(index="model", columns="protocol", values="producible").reset_index()
mf = mf.merge(pr, on="model", how="left").rename(columns={"ac": "producible (TIMBR-AC)", "blais": "producible (TIMBR)"})
L.append(table(mf, "stab:models", "Genome-scale models: published size check and producible exchange metabolites under the medium.", ["model", "reactions", "metabolites", "status", "producible (TIMBR-AC)", "producible (TIMBR)"]))
v = T("transcriptome", "S5_verification.csv"); v["pass"] = v["pass"].map({True: "pass", False: "fail"}).fillna("information")
L.append(table(v, "stab:verification", "Verification of the implementation (primary model).", ["test", "pass", "observed"], "\\tiny"))
eq = []
for arm in ("transcriptome", "proteome"):
    q = T(arm, "Q2_equivalence_rule_logic.csv").groupby("rule_class").agg(reactions=("reactions", "sum"), identical=("identical_(|diff|<1e-9)", "mean")).reset_index()
    q.insert(0, "data", arm); eq.append(q)
    e1 = T(arm, "Q1_equivalence_lp_formulation.csv"); eq.append(pd.DataFrame([{"data": arm, "rule_class": "E1: LP formulation (%d metabolites), max. relative difference" % len(e1), "reactions": np.nan, "identical": e1.relative_difference.max()}]))
L.append(table(pd.concat(eq), "stab:equivalence", "Equivalence with the original TIMBR code: E1 LP formulation; E2 reaction-rule logic by rule class (summed over comparisons).", ["data", "rule_class", "reactions", "identical"]))
b3 = T("transcriptome", "B3_meta_analysis.csv"); b3 = b3[(b3.metric == "rho_signed") & b3.variant.isin(["primary", "high_confidence_mapping"])]
L.append(table(b3.sort_values(["variant", "model", "method"]), "stab:meta", "Pooled concordance (random effects, Hartung--Knapp) for all models, algorithms and the high-confidence mapping sensitivity analysis.", ["variant", "model", "method", "k", "rho_pooled", "ci_lo", "ci_hi", "p", "I2"]))
ac = os.path.join(R, "algorithm_comparison_fixed") if os.path.isdir(os.path.join(R, "algorithm_comparison_fixed")) else os.path.join(R, "algorithm_comparison")
c1 = pd.read_csv(os.path.join(ac, "C1_algorithm_tests.csv")); c1 = c1[c1.friedman_p.notna() & ~c1.metric.str.contains(r"\[HumanGEM")]
L.append(table(c1, "stab:algcompare", "Statistical comparison of the algorithms (Friedman test; medians per algorithm). Pairwise Wilcoxon tests with Holm correction in C2\\_algorithm\\_pairwise.csv.", ["stratum", "metric", "comparisons", "friedman_p", "median_TIMBR", "median_TIMBR-AC", "median_E-TIMBR", "median_TAMBOOR"]))
c3 = pd.read_csv(os.path.join(ac, "C3_transcriptome_vs_proteome.csv")); c3 = c3[~c3.metric.str.contains(r"\[")]
L.append(table(c3, "stab:arms", "Transcriptome vs proteome input (matched comparisons; Wilcoxon signed-rank test).", ["metric", "method", "matched_comparisons", "median_transcriptome", "median_proteome", "p_wilcoxon"]))
tm = pd.read_csv(os.path.join(R, "tissue_models.csv"))
L.append(table(tm, "stab:tissue", "Cohort-specific tissue models (FASTCORE on Human-GEM 1.11.0).", ["cohort", "expression_core_reactions", "core_reactions", "core_not_supported", "model_reactions", "model_metabolites", "exchange_reactions", "feasible_under_medium"]))
t2 = pd.read_csv(os.path.join(R, "tissue_comparison", "T2_generic_vs_tissue_meta.csv")); t2 = t2[~t2.method.str.contains(r"\(")]
L.append(table(t2, "stab:tissuemeta", "Pooled concordance with generic and tissue-specific models.", ["method", "model", "k", "rho_pooled", "ci_lo", "ci_hi", "p"]))
x1 = pd.concat([T("transcriptome", "X1_pool_meta.csv").assign(model="generic"), pd.read_csv(os.path.join(R, "tissue_comparison", "T3_tissue_secretion_vs_pool_meta.csv")).assign(model="tissue")])
L.append(table(x1, "stab:pool", "Secretion (production), consumption and net pool scores vs measured change (pooled over families).", ["model", "method", "score", "k", "rho_pooled", "ci_lo", "ci_hi", "p"]))
x2 = T("transcriptome", "X2_metabolite_classes.csv")
L.append(table(x2, "stab:classes", "Concordance by RefMet super class (metabolite--cohort pairs pooled; descriptive) and supervised-ceiling median.", list(x2.columns)))
ml = T("transcriptome", "S2_ml_references.csv")
L.append(table(ml, "stab:ml", "Metabolomics-only machine-learning references: cross-validated AUC.", [c for c in ["cohort", "n_features", "C_logistic", "cv_auc_logistic", "cv_auc_forest"] if c in ml.columns]))
p3 = pd.concat([T("transcriptome", "P3_ceiling_summary.csv").assign(data="transcriptome"), T("proteome", "P3_ceiling_summary.csv").assign(data="proteome")])
L.append(table(p3, "stab:ceiling", "Supervised ceiling, group ceiling and enzyme coupling.", ["cohort", "data", "metabolites", "median_oof_rho", "null_median_oof_rho", "share_metabolites_q10", "group_ceiling_rho_mapped", "group_ceiling_p_mapped", "mech_share_enzymes_beat_random_p05"]))
open("supp_tables.tex", "w").write("\n".join(L))
print("supp_tables.tex written:", len(L), "tables")
