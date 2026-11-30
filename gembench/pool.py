"""Secretion vs tissue metabolite pool.

TIMBR-type scores ask how costly it is for the tissue to PRODUCE AND SECRETE a metabolite. A tissue metabolomics
measurement is the size of the intracellular pool, which rises when production gets easier AND consumption gets
harder. For each scored metabolite the mirror-image task is therefore added:
  consumption: the tissue must take the metabolite up through its exchange reaction (at least 90% of the maximum
               uptake it can process, secretion of it switched off) and metabolise it; network demand with the same
               control and disease weights; score_cons = (C - D)/(C + D) (positive = consumption easier in disease).
  net pool     = score_production - score_consumption (positive = pool predicted to rise in disease).
This is done for the TIMBR-AC weights and LP (ac protocol) and for the original TIMBR weights and LP (blais protocol),
and the three scores are compared with the measured tissue change. If the mismatch between secretion and tissue pool
explains the failure, the net-pool score should agree better with the measurements than the production score.

Metabolite classes: RefMet super classes of the measured metabolites; concordance of each method and of the
supervised ceiling within each class."""
from __future__ import print_function
import numpy as np
import pandas as pd
from . import lpmethods as lp, bench


def _consumption(E, j, required):
    L, h = E.L, E.h
    f, b = int(L.fwd[j]), int(L.bwd[j])
    h.changeColBounds(f, 0.0, 0.0)
    h.changeColBounds(b, float(required), float(max(1000.0, required)))
    E._run()
    out = float(h.getInfo().objective_function_value) if E._status_ok() else np.nan
    h.changeColBounds(f, float(L.col_lb[f]), float(L.col_ub[f]))
    h.changeColBounds(b, float(L.col_lb[b]), float(L.col_ub[b]))
    return out


def _max_uptake(E, j):
    L, h = E.L, E.h
    f, b = int(L.fwd[j]), int(L.bwd[j])
    h.changeColBounds(f, 0.0, 0.0)
    h.changeColBounds(b, 0.0, 1000.0)
    h.changeColCost(b, -1.0)
    E._run()
    v = -h.getInfo().objective_function_value if E._status_ok() else np.nan
    h.changeColCost(b, 0.0)
    h.changeColBounds(f, float(L.col_lb[f]), float(L.col_ub[f]))
    h.changeColBounds(b, float(L.col_lb[b]), float(L.col_ub[b]))
    return float(v)


def pool_engine(M, protocol, relax):
    """The analysis LP (same medium, biomass and protocol bounds) with an uptake column for EVERY exchange reaction;
    the uptake columns of non-medium metabolites exist but are fixed to 0 and are opened only for the consumption task."""
    lb, ub, info = lp.constrained_bounds(M, protocol)
    if relax and M.biomass is not None:
        lb[M.biomass] = min(lb[M.biomass], 0.0) if M.lb[M.biomass] <= 0 else M.lb[M.biomass]
    ex = np.where(M.is_exchange)[0]
    closed = [int(j) for j in ex if lb[j] >= 0]
    lb2 = lb.copy()
    lb2[closed] = -(1000.0 if protocol == "ac" else lp.BLAIS_BOUND)
    E = lp.Engine(M, protocol, False, bounds=(lb2, ub))
    for j in closed:
        b = int(E.L.bwd[j])
        if b >= 0:
            E.h.changeColBounds(b, 0.0, 0.0)
            E.L.col_lb[b], E.L.col_ub[b] = 0.0, 0.0
    return E


def worker_pool(cf, protocol, relax, wc, wd, rxns):
    """Consumption network demand under control and disease weights for each exchange reaction in rxns."""
    M = lp._load(cf)
    E = pool_engine(M, protocol, relax)
    out = []
    E.set_cost(np.zeros(E.L.n_col))
    caps = dict((int(j), (_max_uptake(E, int(j)) if E.L.bwd[int(j)] >= 0 else np.nan)) for j in rxns)
    res = {}
    for cond, w in (("control", wc), ("disease", wd)):
        E.set_cost(np.asarray(w, dtype=float)[E.L.rxn])
        for j in rxns:
            cap = caps[int(j)]
            if not (np.isfinite(cap) and cap > lp.AC_PRODUCIBLE):
                res[(j, cond)] = np.nan
                continue
            req = lp.AC_FRACTION * cap if protocol == "ac" else min(lp.BLAIS_FRACTION * cap, lp.BLAIS_CAP)
            res[(j, cond)] = _consumption(E, int(j), req)
    for j in rxns:
        c, d = res[(j, "control")], res[(j, "disease")]
        out.append({"rxn": int(j), "max_uptake": caps[int(j)], "consumption_control": c, "consumption_disease": d,
                    "consumption_score": float(lp.production_score(c, d)) if np.isfinite(c) and np.isfinite(d) else np.nan})
    return out


def evaluate(tab, rb, rng, n_perm):
    """tab: per-metabolite production, consumption and net scores; rb: measured rank-biserial."""
    rows = {}
    for col in ("production", "consumption", "net_pool"):
        v = tab[col].values.astype(float)
        rho, p, n = bench.perm_spearman(v, rb, n_perm, rng)
        rows[col] = (rho, p, n)
    return rows


def classes_of(refmet):
    out = {}
    for name, d in (refmet or {}).items():
        m = d.get("match_response") or {}
        sc = m.get("super_class") or (d.get("entry_response") or {}).get("super_class") or ""
        if sc and sc != "-":
            out[name] = str(sc)
    return out
