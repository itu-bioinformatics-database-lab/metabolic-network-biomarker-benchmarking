# -*- coding: utf-8 -*-
from __future__ import print_function
import os, json
import numpy as np
import pandas as pd


def _md(df, cols=None, digits=3, max_rows=80):
    if df is None or not len(df):
        return "_not available_\n"
    if cols:
        df = df[[c for c in cols if c in df.columns]]
    df = df.head(max_rows)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return ""
            if v != 0 and (abs(v) < 10 ** (-digits) or abs(v) >= 1e5):
                return "%.2e" % v
            return ("%." + str(digits) + "f") % v
        return str(v)
    out = ["| " + " | ".join(str(c) for c in df.columns) + " |", "|" + "|".join(["---"] * len(df.columns)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(out) + "\n"


def _read(ctx, name):
    p = os.path.join(ctx["tables"], name)
    return pd.read_csv(p) if os.path.isfile(p) else None


def write(ctx, R, status, seconds):
    cfg = ctx["cfg"]
    L = ["# Transcriptome-based metabolite biomarker prediction: multi-model, multi-cohort benchmark\n"]
    if cfg.quick or cfg.max_mets:
        L.append("> **TEST RUN** (quick=%s, max_mets=%s) - not for publication.\n" % (cfg.quick, cfg.max_mets))
    L.append("Run time %.1f min | cores %d | seed %d | metabolite permutations %d | bootstraps %d | label permutations %d | primary model %s\n"
             % (seconds / 60.0, cfg.n_jobs, cfg.seed, cfg.n_perm, cfg.n_boot, cfg.n_label_perm, cfg.primary))
    if os.path.isfile(os.path.join(ctx["figures"], "Fig0_benchmark_summary.png")):
        L.append("## Summary figure\n![Benchmark summary](figures/Fig0_benchmark_summary.png)\n"
                 "(PDF: figures/Fig0_benchmark_summary.pdf)\n")
    L.append("## Stage status\n" + _md(pd.DataFrame([{"stage": k, "status": v} for k, v in status.items()])))
    L.append("## Methods evaluated\n"
             "- **TIMBR**: Blais et al. 2017 (limma log2FC, isozyme/complex/subunit rule, default weights x2 non-enzymatic and x2 transport/exchange, "
             "requirement min(0.9 max, 100), own uptake blocked, bounds 1e6).\n"
             "- **TIMBR-AC / E-TIMBR / TAMBOOR**: Abdik & Cakir 2024 (reaction scores by GPR min/max, weights = fold change of reaction scores, "
             "x2 for exchange reactions, 90% of maximum secretion, biomass >= 1e-4; network demand = weighted flux sum / sum of internal fluxes / "
             "number of reactions with flux > 1e-5).\n"
             "- **NEIGHBOUR**, **REPORTER**: LP-free baselines (mean moderated t of neighbouring genes; reporter-metabolite Z, unsigned).\n"
             "- Positive score = production predicted to be easier in disease. Reference = rank-biserial correlation of measured abundance (cases vs controls).\n"
             "- Additional references from the metabolomics alone: signed mean |SHAP| of a logistic regression, mean |SHAP| of a random forest, "
             "and recursive feature elimination (logistic regression); see S2_ml_references.csv for their cross-validated AUC.\n"
             "- Only published tools and public resources are used: Human-GEM (GitHub releases), Recon3D (BiGG), RefMet (Metabolomics Workbench), HGNC.\n")
    L.append("## Model files (checked against the published sizes)\n" + _md(_read(ctx, "S1_model_files.csv"), ["model", "reactions", "metabolites", "expected", "status", "source"]))
    L.append("## Models\n" + _md(_read(ctx, "S1_models.csv")))
    L.append("### Producible exchange metabolites\n" + _md(_read(ctx, "S1_producible_metabolites.csv")))
    L.append("## Cohorts\n" + _md(_read(ctx, "S2_cohorts.csv")))
    L.append("## Gene mapping (model genes matched to expression columns)\n" + _md(_read(ctx, "S3_gene_mapping_rates.csv"), max_rows=200))
    L.append("## Metabolite mapping (measured names to producible exchange metabolites)\n"
             "Tier 1 exact name (measured or RefMet name); tier 2 shared database identifier of the RefMet entry; tier 3 canonical name "
             "(stereo prefix removed, acid = anion); tier 4 InChIKey skeleton confirmed by a second evidence type. Conflicting identifier "
             "evidence, ambiguous names and duplicates are excluded. Rates are relative to identified metabolites. Full audit: "
             "S3_metabolite_mapping_audit.csv.\n" + _md(_read(ctx, "S3_metabolite_mapping_rates.csv"),
             ["cohort", "model", "identified", "refmet_standardised", "found_in_model", "accepted", "rate_found_in_model", "rate_accepted",
              "accepted_high_confidence", "accepted_tier1", "accepted_tier2", "accepted_tier3", "accepted_tier4", "n_conflict", "n_ambiguous",
              "n_duplicate_of_a_better_supported_name", "n_in_model_no_usable_exchange_reaction"], max_rows=200))
    L.append("## Coverage (accepted metabolites with a producible exchange reaction)\n" + _md(R.get("coverage"), max_rows=200))
    L.append("## Machine-learning references (metabolomics only)\n" + _md(_read(ctx, "S2_ml_references.csv"), max_rows=50))
    ver = R.get("verification")
    if ver is not None and len(ver):
        L.append("## Verification of the implementations\n"
                 "V1 analytic toy network; V2 swapping control and disease weights must flip every score; V3 planted-signal recovery "
                 "(pass = TIMBR/TIMBR-AC predict easier production for >= 80%% of planted targets and more often than for random genes; "
                 "E-TIMBR and TAMBOOR have no guaranteed direction and are reported for information).\n"
                 + _md(ver, ["test", "expected", "observed", "pass"], max_rows=60))
    inf = R.get("information")
    if inf is not None and len(inf.get("flow", [])):
        fl = inf["flow"]
        L.append("## Information flow from transcriptome to scores\n"
                 "Normalised entropy (1 = signal spread evenly) and Gini of |signal| at each stage; share_carried = fraction of the previous "
                 "stage's total |signal| that reaches this stage. Full table: S6_information_flow.csv.\n"
                 + _md(fl.groupby(["model", "stage", "method"], as_index=False)[["n", "entropy", "gini", "share_carried", "share_zero"]].median()
                       if "share_zero" in fl else fl, max_rows=200))
        sp = inf.get("specificity")
        if sp is not None and len(sp):
            L.append("### Score similarity between unrelated diseases (S6_disease_specificity.csv)\n"
                     + _md(sp.groupby(["model", "method"], as_index=False)[["spearman_scores", "spearman_abs_scores"]].median(), max_rows=100))
    L.append("## Reliability of the metabolomics reference (primary model universe)\n" + _md(R.get("reliability")))
    L.append("## Solver-degeneracy check (two simplex configurations)\n" + _md(R.get("degeneracy")))
    conc = R.get("conc")
    if conc is not None and len(conc):
        cols = ["cohort", "method", "n", "rho_signed", "rho_signed_ci_lo", "rho_signed_ci_hi", "p_signed", "q_signed", "rho_abs", "p_abs",
                "q_abs", "direction_accuracy", "direction_accuracy_null_mean", "p_direction", "auroc_detect_DA", "min_detectable_rho_80pct"]
        prim = conc[(conc.variant == "primary") & (conc.model == cfg.primary)]
        L.append("## Concordance with measured metabolomics - primary model\n" + _md(prim.sort_values(["method", "cohort"]), cols, max_rows=300))
    meta = R.get("meta")
    if meta is not None and len(meta):
        L.append("## Pooled concordance per model and method (random effects over independent cohort families)\n"
                 + _md(meta[meta.variant == "primary"].sort_values(["metric", "method", "model"]),
                       ["metric", "method", "model", "k", "rho_pooled", "ci_lo", "ci_hi", "p", "I2", "n_positive", "p_sign_test"], max_rows=300))
        sens = meta[meta.variant == "high_confidence_mapping"]
        if len(sens):
            L.append("### Sensitivity: high-confidence mapping only (tiers 1-2)\n"
                     + _md(sens.sort_values(["metric", "method", "model"]), ["metric", "method", "model", "k", "rho_pooled", "ci_lo", "ci_hi", "p"], max_rows=300))
    if conc is not None and len(conc) and conc["variant"].astype(str).str.startswith("ref:").any():
        alt = conc[conc["variant"].astype(str).str.startswith("ref:") & (conc.model == cfg.primary)]
        L.append("## Concordance with the machine-learning references - primary model\n"
                 "shap_logistic is signed (rho_signed); shap_forest and rfe_logistic are magnitudes (compare |score|, rho_abs).\n"
                 + _md(alt.sort_values(["variant", "method", "cohort"]), ["variant", "cohort", "method", "n", "rho_signed", "p_signed",
                                                                         "rho_abs", "p_abs"], max_rows=300))
    L.append("## Negative control 1: scores computed for a different disease\n" + _md(R.get("swap"), max_rows=200))
    lpn = R.get("labelperm")
    if lpn is not None and len(lpn):
        L.append("## Negative control 2: transcriptome labels shuffled before computing scores (primary model)\n"
                 + _md(lpn[lpn.level == "pooled_mean_fisher_z"], ["method", "metric", "observed", "null_mean", "null_sd", "n_null", "p_empirical_two_sided", "z_vs_null"]))
    L.append("## Disease specificity of scores (median correlation between unrelated cohorts)\n" + _md(R.get("invariance"), max_rows=200))
    L.append("## Agreement between genome-scale models (same cohort, same method)\n" + _md(R.get("agreement"), max_rows=200))
    L.append("## Classification utility (primary model)\n" + _md(R.get("classification"), max_rows=200))
    PR = R.get("paired")
    if PR:
        L.append("## Analyses that use the pairing of omics in the same individuals (primary model)\n"
                 "P1: per-individual TIMBR-AC/E-TIMBR/TAMBOOR scores vs the same individual's metabolite level (Spearman over "
                 "individuals); null = metabolome shuffled between individuals within each group. P3: supervised data-driven ceiling - "
                 "each metabolite predicted from the same individuals' transcriptome by cross-validated, fold-internal screening + "
                 "ridge regression. It is trained on the metabolome of the other individuals of the same cohort, so it measures how "
                 "much information about the metabolome the transcriptome carries once the mapping is learned; it is not a target "
                 "that knowledge-based methods (which never see metabolomics) can be expected to reach. Its within-group shuffle null "
                 "keeps group differences, so median_oof_rho above null_median_oof_rho means individual-level information beyond "
                 "the case-control difference. P4: knowledge-based coupling - strongest correlation of a metabolite with the "
                 "expression of its own enzymes vs random gene sets of the same size (5% expected by chance).\n")
        if PR.get("individual") is not None and len(PR["individual"]):
            L.append("### P1 individual-level agreement\n" + _md(PR["individual"], max_rows=200))
        if PR.get("ceiling") is not None and len(PR["ceiling"]):
            L.append("### P3/P4 ceilings\n" + _md(PR["ceiling"], max_rows=100))
    EQ = R.get("equivalence")
    if EQ:
        L.append("## Equivalence with the original TIMBR code (github.com/csbl/ratcon1)\n"
                 "E1: the original LP formulation (timbr.m, requirement rule of blais_timbr_prediction.m) rebuilt independently vs the "
                 "pipeline. E2: the original reaction-rule logic of ncomm_helper.R transcribed literally vs the pipeline, per rule "
                 "class; rules written as OR of ANDs are split apart by the original string code and evaluated recursively here.\n")
        if EQ.get("lp") is not None and len(EQ["lp"]):
            e = EQ["lp"]
            L.append("E1: %d metabolites, maximum relative difference of the network demand %.2e.\n" % (len(e), e["relative_difference"].max()))
        if EQ.get("rules") is not None and len(EQ["rules"]):
            L.append(_md(EQ["rules"].groupby("rule_class", as_index=False).agg(
                reactions=("reactions", "sum"), identical=("identical_(|diff|<1e-9)", "mean"),
                max_abs_difference=("max_abs_difference", "max"), handled_as_designed=("handled_as_designed_by_original", "first"))))
    PO = R.get("pool")
    if PO and PO.get("meta") is not None and len(PO["meta"]):
        L.append("## Secretion vs tissue pool\n"
                 "production = TIMBR-type secretion score; consumption = the same for taking the metabolite up and metabolising it; "
                 "net_pool = production - consumption. Pooled over independent cohort families (primary model).\n" + _md(PO["meta"]))
    CL = R.get("classes")
    if CL and CL.get("classes") is not None and len(CL["classes"]):
        L.append("## Metabolite classes (RefMet super class; metabolite-cohort pairs pooled, descriptive)\n" + _md(CL["classes"], max_rows=40))
    PT = R.get("perturb")
    if PT and PT.get("summary") is not None and len(PT["summary"]):
        sm = PT["summary"]
        L.append("## In-silico perturbation (10-fold CV; scores recomputed from training individuals only)\n"
                 "Top-K metabolites shifted by 1 training SD in the algorithm's direction (controls towards disease, cases back). "
                 "Shift = change of the classifier's predicted probability towards the target group; nulls: random directions on "
                 "the same metabolites, random metabolites; upper bound: training-fold measured direction.\n"
                 + _md(sm[sm.K == (20 if (sm.K == 20).any() else sm.K.max())].groupby(["shifted_group", "method"], as_index=False)[[
                     "mean_shift_towards_target_algorithm", "mean_shift_null_direction", "mean_shift_null_set", "mean_shift_oracle",
                     "share_crossing_algorithm", "share_crossing_null_direction"]].median(), max_rows=40))
    if PT and PT.get("kcurve") is not None and len(PT["kcurve"]):
        kc = PT["kcurve"]
        L.append("## Classification with top-K predicted metabolites vs random K-sets (10-fold CV, leakage-free)\n"
                 "elbow_k = the algorithm's natural K (elbow of its sorted |score| curve). Full curves: K2_classification_k_curve.csv.\n"
                 + _md(kc.groupby("method", as_index=False).agg(elbow_k=("elbow_k", "median"),
                                                               mean_gain=("auc_gain_over_random_median", "mean"),
                                                               share_p05=("p_vs_random", lambda x: float(np.mean(x < 0.05))))))
    FL = R.get("flow")
    if FL:
        L.append("## Information-flow chain: where is the information lost?\n"
                 "A coverage (both directions), B transmission (does expression drive the scores?), C reception (do the genes that "
                 "drive a score relate to that metabolite?). Definitions in gembench/flow.py.\n")
        rv = FL.get("reverse")
        if rv is not None and len(rv):
            L.append("### A. Reverse coverage: share of the measured metabolite change that reaches the model (median over cohorts)\n"
                     + _md(rv.groupby(["model", "stage"], as_index=False)[["n", "share_of_metabolomic_signal", "entropy", "gini",
                                                                           "share_of_transcriptomic_signal"]].median(), max_rows=60))
        tx = FL.get("taxonomy")
        if tx is not None and len(tx):
            L.append("### A. Where measured metabolites are lost (primary model, median over cohorts)\n"
                     + _md(tx[tx.model == cfg.primary].groupby("category", as_index=False)[["share_of_metabolites",
                                                                                         "share_of_metabolomic_signal"]].median()))
        ab = FL.get("ablation")
        if ab is not None and len(ab):
            L.append("### B. Ablation: scores recomputed with the expression changes moved to the wrong reactions\n"
                     "network_dominance = Spearman(real scores, scrambled scores); near 1 = the network, not the data, sets the score.\n"
                     + _md(ab, max_rows=60))
        at = FL.get("attribution_summary")
        if at is not None and len(at):
            L.append("### B/C. Exact attribution of each score, alternative optima and driver-gene coupling\n"
                     "effective genes = exp(entropy) of the genes' contributions to C - D; share_etimbr_sign_ambiguous = share of "
                     "metabolites whose E-TIMBR sign changes between equally optimal flux solutions; driver_genes_beat_random_p05 = "
                     "share of metabolites whose 10 top driver genes correlate with the metabolite more than random genes (5% by chance).\n"
                     + _md(at, max_rows=60))
        ds = FL.get("distance_summary")
        if ds is not None and len(ds):
            L.append("### C. Local transcriptional change around a metabolite vs the size of its measured change (primary model)\n"
                     + _md(ds[(ds.model == cfg.primary) & (ds.neighbourhood == "ball")].pivot_table(
                         index="cohort", columns="distance", values="rho").reset_index(), max_rows=60))
    G = R.get("groups")
    if G:
        P = cfg.primary
        L.append("## Disease groups (neurological vs cancer)\n"
                 "Assignment (from cohort names, datasets/disease_groups.csv or --groups):\n" + _md(G.get("groups")))
        gm = G.get("meta")
        if gm is not None and len(gm):
            L.append("### Concordance pooled within each disease group (primary model; random effects over independent families)\n"
                     + _md(gm[(gm.model == P) & (gm.variant == "primary")].sort_values(["metric", "method", "group"]),
                           ["metric", "method", "group", "cohorts", "k", "rho_pooled", "ci_lo", "ci_hi", "p", "I2", "note"], max_rows=100))
        gt = G.get("tests")
        if gt is not None and len(gt):
            L.append("### Neurological vs cancer: difference of pooled concordance (primary model)\n"
                     + _md(gt[(gt.model == P) & (gt.variant == "primary")], max_rows=60))
        tt = G.get("transfer_test")
        if tt is not None and len(tt):
            L.append("### Do predictions transfer better within a disease group than across groups?\n"
                     "rho_transfer = Spearman(scores from cohort A, measured change in cohort B). Exact permutation test over "
                     "relabellings of the cohorts (the cohort is the unit).\n" + _md(tt[tt.model == P], max_rows=60))
        nb = G.get("neuro_pairs")
        if nb is not None and len(nb):
            cols = ["cohort_A", "cohort_B", "method", "metric", "shared_control_samples", "n_universe", "rho_measured_replication",
                    "rho_own_B", "rho_transfer_A_to_B", "p_transfer", "score_agreement_A_B", "top10_direction_accuracy",
                    "top10_direction_null_mean", "top10_direction_p"]
            L.append("### Neurological cohorts compared pairwise (primary model)\n"
                     "rho_measured_replication = agreement of the measured metabolite changes of the two cohorts (the ceiling; "
                     "shared controls split between the cohorts); rho_own_B = the cohort's own predictions; rho_transfer = "
                     "predictions from cohort A tested on cohort B.\n" + _md(nb[nb.model == P], cols, max_rows=100))
        cl = G.get("classification")
        if cl is not None and len(cl):
            cn = cl[(cl.group_A == "neurological") & (cl.group_B == "neurological")]
            if len(cn):
                L.append("### Neurological cohorts: do markers found in one cohort classify the other? (cross-validated AUC in B)\n"
                         + _md(cn, ["cohort_A", "cohort_B", "k", "method", "marker_set", "n_eval_cases", "n_eval_controls", "auc",
                                    "auc_sd", "null_mean", "null_q95", "p_greater"], max_rows=120))
            summ = cl[cl.marker_set.isin(["predicted markers of A (transfer)", "measured markers of A"])].groupby(
                ["pair_type", "marker_set", "method", "k"], as_index=False).agg(pairs=("auc", "count"), median_auc=("auc", "median"),
                                                                               median_null=("null_mean", "median"),
                                                                               share_p05=("p_greater", lambda x: float(np.mean(x < 0.05))))
            L.append("### Marker transfer summary by pair type (all pairs, primary model)\n" + _md(summ, max_rows=150))
    L.append("\n---\nTables: `tables/` (scores per cohort and model in `tables/scores/`), figures: `figures/`, logs: `logs/`. "
             "Only summary statistics are included; no sample-level data.\n")
    with open(os.path.join(ctx["out"], "REPORT.md"), "w") as fh:
        fh.write("\n".join(L))
    with open(os.path.join(ctx["out"], "summary.json"), "w") as fh:
        json.dump({"status": status, "config": cfg.__dict__, "families": ctx.get("family", {})}, fh, indent=1, default=str)
