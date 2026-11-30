"""Equivalence with the original TIMBR implementation (github.com/csbl/ratcon1; Blais et al. 2017).

E1  LP formulation. timbr.m: irreversible model; lower bound of the production reaction = required production,
    upper bound 1e6; the reverse (uptake) reaction fixed to 0; minimise sum(weights x flux) (optimizeCbModel 'min').
    blais_timbr_prediction.m: required = min(0.90 x maximum production, 100), only exchanges with maximum > 1e-4.
    Here this formulation is rebuilt from scratch in a separate LP (not through the pipeline's engine) and its network
    demand is compared with the pipeline's for the same weights, model and metabolites.
E2  Reaction-rule logic. ncomm_helper.R (ef_gpr_classification, ef_timbr_summarize_isozyme / _complex / _subunit,
    ef_timbr_weights) works on rule strings (';' = OR, ':' = AND): isozyme -> mean of the genes; complex (AND only) ->
    the gene with the largest |signed -log10 FDR|; subunit '(a;b):(c;d)' -> mean within each bracket, then the bracket
    with the largest |significance|; log fold change clipped to [-3, 3]; weights = default x 2^(+/- logFC), 3 significant
    digits. Rules of other shapes (OR of ANDs, written '(a:b);(c:d)') are split on ':' by the original code, which breaks
    them; the pipeline evaluates them recursively instead. This test transcribes the original string logic literally and
    compares it reaction by reaction with the pipeline's weights, separately for each rule class."""
from __future__ import print_function
import math, re
import numpy as np
import pandas as pd
from . import gem, expr, lpmethods as lp
from .tissue import _solve


def to_original_syntax(rule):
    s = re.sub(r"\s+or\s+", ";", str(rule or "").strip(), flags=re.I)
    s = re.sub(r"\s+and\s+", ":", s, flags=re.I)
    return s.replace(" ", "")


def classify(s):
    """ef_gpr_classification."""
    if not s or s == "0":
        return "empty"
    par, multi, red = ("(" in s or ")" in s), (":" in s), (";" in s)
    if par:
        return "subunit" if (multi and red) else "invalid1"
    if multi:
        return "invalid2" if red else "complex"
    return "isozyme" if red else "unizyme"


def _pick(vals):
    """arrange(desc(abs(significance)), desc(abs(logfc))) %>% slice(1)"""
    return sorted(vals, key=lambda t: (-abs(t[1]), -abs(t[0])))[0]


def original_rule_value(s, logfc, mag):
    """Literal transcription of the original summarisation for one rule string; returns (logfc, class)."""
    cls = classify(s)
    if cls in ("unizyme", "isozyme"):
        g = [x for x in s.split(";") if x and x != "0" and x in logfc]
        v = np.mean([logfc[x] for x in g]) if g else np.nan
    elif cls == "complex":
        g = [x for x in s.split(":") if x and x != "0" and x in logfc]
        v = _pick([(logfc[x], mag[x]) for x in g])[0] if g else np.nan
    elif cls == "subunit":
        subs = []
        for part in s.split(":"):
            part = re.sub(r"\)$", "", re.sub(r"^\(", "", part))
            g = [x for x in part.split(";") if x and x != "0" and x in logfc]
            if g:
                subs.append((float(np.mean([logfc[x] for x in g])), float(np.mean([mag[x] for x in g]))))
        v = _pick(subs)[0] if subs else np.nan
    else:
        v = np.nan
    v = 0.0 if not np.isfinite(v) else v
    return float(min(max(v, -3.0), 3.0)), cls


def e2_rules(M, g2s, de):
    logfc = dict((g, float(de.at[s, "logfc"])) for g, s in g2s.items())
    mag = dict((g, float(np.sign(de.at[s, "logfc"]) * -math.log10(max(de.at[s, "fdr"], 1e-300)))) for g, s in g2s.items())
    _, _, info = expr.timbr_weights(M, g2s, de)
    ours = info["gpr_logfc"]
    rows = []
    for j, rule in enumerate(M.gpr):
        if not str(rule).strip():
            continue
        v, cls = original_rule_value(to_original_syntax(rule), logfc, mag)
        if cls == "subunit":
            parts = to_original_syntax(rule).split(":")
            designed = all(re.match(r"^\([^():]*\)$", x) or re.match(r"^[^();:]+$", x) for x in parts)
            cls = "subunit (AND of ORs, as designed)" if designed else "subunit-like (OR of ANDs; split apart by the original code)"
        rows.append({"reaction": M.rxn_ids[j], "class": cls, "original": v, "pipeline": float(ours[j])})
    t = pd.DataFrame(rows)
    out = []
    for cls, g in t.groupby("class"):
        d = np.abs(g["original"] - g["pipeline"])
        out.append({"rule_class": cls, "reactions": len(g), "identical_(|diff|<1e-9)": float(np.mean(d < 1e-9)),
                    "max_abs_difference": float(d.max()),
                    "handled_as_designed_by_original": cls in ("unizyme", "isozyme", "complex") or cls.startswith("subunit (")})
    return pd.DataFrame(out), t


def e1_lp(cf, M, wc, n=30, seed=1):
    """Original timbr.m formulation rebuilt independently vs the pipeline engine (blais protocol)."""
    lb, ub, _ = lp.constrained_bounds(M, "blais")
    L = gem.IrrevLP(M, lb, ub)
    E = lp.Engine(M, "blais")
    E.set_cost(np.zeros(L.n_col))
    rng = np.random.default_rng(seed)
    ex = [int(j) for j in np.where(M.is_exchange)[0]]
    rng.shuffle(ex)
    cost = np.asarray(wc, dtype=float)[L.rxn]
    rows = []
    for j in ex:
        if len(rows) >= n:
            break
        mx = E.max_secretion(j)
        if not (np.isfinite(mx) and mx > lp.BLAIS_PRODUCIBLE):
            continue
        req = min(lp.BLAIS_FRACTION * mx, lp.BLAIS_CAP)                     # blais_timbr_prediction.m
        clb, cub = L.col_lb.copy(), L.col_ub.copy()
        f, b = int(L.fwd[j]), int(L.bwd[j])
        clb[f], cub[f] = req, 1e6                                            # timbr.m: production bounds
        if b >= 0:
            clb[b], cub[b] = 0.0, 0.0                                        # timbr.m: reverse reaction off
        x = _solve(L.A, np.zeros(L.n_row), np.zeros(L.n_row), clb, cub, cost)
        orig = float(cost @ x) if x is not None else np.nan
        E.set_cost(cost)
        r = E.demand(j, req, True)
        E.set_cost(np.zeros(L.n_col))
        pipe = r["objective"] if r else np.nan
        rows.append({"reaction": M.rxn_ids[j], "required": req, "network_demand_original_formulation": orig,
                     "network_demand_pipeline": pipe,
                     "relative_difference": abs(orig - pipe) / max(1.0, abs(orig)) if np.isfinite(orig) and np.isfinite(pipe) else np.nan})
    return pd.DataFrame(rows)
