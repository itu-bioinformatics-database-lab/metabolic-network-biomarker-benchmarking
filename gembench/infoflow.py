"""How much of the transcriptomic signal survives each step from expression to metabolite scores.

For every cohort x model the signal is followed through six stages and summarised by the same three statistics:
normalised Shannon entropy H of |signal| (1 = signal spread evenly, 0 = concentrated on one item), Gini coefficient
of |signal|, and the share of the total |signal| that is carried forward to the next stage.
  1 transcriptome         |moderated t| of all measured genes
  2 model genes           |moderated t| of the measured genes that the model contains (share = model genes / all)
  3 reaction weights      |log2(w_disease / w_control)| of the TIMBR-AC weights over reactions with a gene rule
  4 optimal solutions     the reaction-weight signal of reactions that carry flux in at least one optimal solution of
                          the production LPs (control or disease); share = used signal / all reaction-weight signal
  5 metabolite scores     |score| over all producible metabolites, for each method
  6 measured metabolites  |rank-biserial| of the mapped measured metabolites (the reference)
Disease specificity: the Spearman correlation of one method's scores between two different diseases (same model,
shared producible metabolites). If scores were driven by disease biology these correlations would be near zero; values
near one mean the score is set by the network itself."""
from __future__ import print_function
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from . import bench


def _stats(v):
    v = np.abs(np.asarray(v, dtype=float))
    v = v[np.isfinite(v)]
    return {"n": int(len(v)), "entropy": bench.norm_entropy(v) if len(v) > 1 else np.nan,
            "gini": bench.gini(v) if len(v) > 1 else np.nan, "total": float(v.sum())}


def flow_rows(ck, name, de, g2s, M, wc, wd, usage, scores, ref_abs, methods):
    rows = []
    t_all = de["t"].values
    model_cols = sorted(set(g2s.values()))
    t_mod = de.loc[[c for c in model_cols if c in de.index], "t"].values
    has_rule = np.array([bool(str(r).strip()) for r in M.gpr])
    with np.errstate(divide="ignore", invalid="ignore"):
        lw = np.log2(np.asarray(wd, float) / np.asarray(wc, float))
    lw = np.where(np.isfinite(lw), lw, 0.0)
    rw = np.abs(lw[has_rule])
    used = np.zeros(len(M.rxn_ids), bool)
    if usage is not None:
        used = (usage["control"] > 0) | (usage["disease"] > 0)
    ru = np.abs(lw[has_rule & used])
    s1, s2, s3, s4 = _stats(t_all), _stats(t_mod), _stats(rw), _stats(ru)
    base = {"cohort": ck, "model": name}
    rows.append(dict(base, stage="1 transcriptome", method="", share_carried=1.0, **s1))
    rows.append(dict(base, stage="2 model genes", method="", share_carried=s2["total"] / s1["total"] if s1["total"] else np.nan, **s2))
    rows.append(dict(base, stage="3 reaction weights", method="", share_carried=np.nan,
                     reactions_with_changed_weight=int(np.sum(rw > np.log2(1.01))), **s3))
    rows.append(dict(base, stage="4 optimal solutions", method="", share_carried=s4["total"] / s3["total"] if s3["total"] else np.nan,
                     reactions_used=int(used.sum()), gene_rule_reactions_used=int((has_rule & used).sum()),
                     gene_rule_reactions=int(has_rule.sum()), **s4))
    for m in methods:
        if m in scores.columns:
            v = scores[m].values
            s5 = _stats(v)
            rows.append(dict(base, stage="5 metabolite scores", method=m, share_carried=np.nan,
                             share_zero=float(np.mean(np.abs(v[np.isfinite(v)]) <= bench.ZERO_TOL)) if np.isfinite(v).any() else np.nan, **s5))
    rows.append(dict(base, stage="6 measured metabolites", method="", share_carried=np.nan, **_stats(ref_abs)))
    return rows


def disease_specificity(cohorts, family, name, methods):
    out = []
    keys = [k for k in cohorts if name in cohorts[k].get("scores", {})]
    for m in methods:
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                if family.get(a) == family.get(b):
                    continue
                A = cohorts[a]["scores"][name].set_index("rxn")
                B = cohorts[b]["scores"][name].set_index("rxn")
                if m not in A.columns or m not in B.columns:
                    continue
                j = A.index.intersection(B.index)
                x, y = A.loc[j, m].values, B.loc[j, m].values
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 10 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
                    continue
                out.append({"model": name, "method": m, "cohort_a": a, "cohort_b": b, "n": int(ok.sum()),
                            "spearman_scores": float(spearmanr(x[ok], y[ok])[0]),
                            "spearman_abs_scores": float(spearmanr(np.abs(x[ok]), np.abs(y[ok]))[0])})
    return out
