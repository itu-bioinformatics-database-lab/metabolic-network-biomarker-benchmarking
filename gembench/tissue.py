"""Tissue-specific (context-specific) models built from the generic model with FASTCORE (Vlassis et al., 2014,
PLoS Comput Biol 10:e1003424), using each cohort's own transcriptome.

1. Consistency: under the same medium and biomass constraints as all other analyses, every irreversible column of the
   generic model is maximised once (LP); reactions none of whose columns can carry flux >= 1e-6 are blocked and removed.
2. Core reactions: reactions whose gene rule, evaluated on the cohort's mean expression over ALL samples (cases and
   controls, linear scale, AND = min, OR = max), is at or above the median of all gene-rule reactions; plus the
   biomass / maintenance reaction, plus every exchange reaction that can secrete in the generic model (so that the
   tissue model scores the same metabolites as the generic model). The same model serves both groups of the comparison.
3. FASTCORE on the irreversible split network (a reversible reaction is two non-negative columns, which plays the role
   of FASTCORE's direction flipping): LP7 maximises the number of core columns carrying flux >= epsilon; LP10 then
   finds the sparsest set of non-core columns that supports them (L1 minimisation); repeated until every core reaction
   is supported, first in the forward, then in the backward direction, finally one reaction at a time. A core reaction
   that cannot be supported is reported and left out.
The tissue model contains the supported reactions with their original bounds, stoichiometry and gene rules and is
written as a model file that the pipeline reads like any other model."""
from __future__ import print_function
import json, os, re
import numpy as np
import scipy.sparse as sp
from . import gem, expr, lpmethods as lp

EPS = 1e-2          # minimal flux that counts a core column as active (bounds are +/-1000, glucose uptake 1 mmol/gDW/h)
SUPPORT = 1e-7      # any column carrying more than this in an LP10 solution is part of the support
TOL = 1e-6


def _solver():
    import highspy
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("presolve", "on")
    return h


def _solve(A, lb_rows, ub_rows, col_lb, col_ub, cost, time_limit=1800.0):
    import highspy
    A = sp.csc_matrix(A)
    h = _solver()
    h.setOptionValue("time_limit", time_limit)
    L = highspy.HighsLp()
    L.num_col_, L.num_row_ = int(A.shape[1]), int(A.shape[0])
    L.col_cost_ = np.asarray(cost, dtype=float)
    L.col_lower_, L.col_upper_ = np.asarray(col_lb, dtype=float), np.asarray(col_ub, dtype=float)
    L.row_lower_, L.row_upper_ = np.asarray(lb_rows, dtype=float), np.asarray(ub_rows, dtype=float)
    L.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    L.a_matrix_.start_ = A.indptr.astype(np.int32)
    L.a_matrix_.index_ = A.indices.astype(np.int32)
    L.a_matrix_.value_ = A.data.astype(float)
    h.passModel(L)
    h.run()
    if h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
        return None
    return np.asarray(h.getSolution().col_value, dtype=float)


def worker_blocked(cf, protocol, relax, cols):
    """Maximum flux of each irreversible column in cols (the column is blocked if its maximum is below TOL)."""
    M = lp._load(cf)
    E = lp.Engine(M, protocol, relax)
    out = []
    L = E.L
    for k in cols:
        j = int(L.rxn[k])
        o = int(L.bwd[j]) if int(L.fwd[j]) == int(k) else int(L.fwd[j])      # the opposite direction of the same reaction
        if o >= 0:
            E.h.changeColBounds(o, 0.0, 0.0)                                   # no self-cycle through the reaction
        E.h.changeColCost(int(k), -1.0)
        E._run()
        v = -E.h.getInfo().objective_function_value if E._status_ok() else 0.0
        E.h.changeColCost(int(k), 0.0)
        if o >= 0:
            E.h.changeColBounds(o, float(L.col_lb[o]), float(L.col_ub[o]))
        out.append((int(k), float(v)))
    return out


def lp7(S, clb, cub, cols):
    """FASTCORE LP7: maximise the number of columns in cols that carry flux >= EPS; returns those columns."""
    S = sp.csc_matrix(S)
    n, m = S.shape[1], S.shape[0]
    cols = np.asarray(sorted(cols), dtype=int)
    if not len(cols):
        return set()
    q = len(cols)
    Z = sp.csc_matrix((np.ones(q), (np.arange(q), np.arange(q))), shape=(q, q))
    V = sp.csc_matrix((-np.ones(q), (np.arange(q), cols)), shape=(q, n))
    Aeq = sp.vstack([sp.hstack([S, sp.csc_matrix((m, q))]), sp.hstack([V, Z])]).tocsc()
    rl = np.r_[np.zeros(m), np.full(q, -np.inf)]
    ru = np.r_[np.zeros(m), np.zeros(q)]
    x = _solve(Aeq, rl, ru, np.r_[clb, np.zeros(q)], np.r_[cub, np.full(q, EPS)], np.r_[np.zeros(n), -np.ones(q)])
    if x is None:
        return set()
    return set(int(k) for k in cols if x[k] >= 0.99 * EPS)


def core_reactions(M, g2s, Xg_log2):
    lin = dict((g, float(np.mean(2.0 ** Xg_log2[s].values))) for g, s in g2s.items() if s in Xg_log2.columns)
    lev = np.full(len(M.rxn_ids), np.nan)
    for j, rule in enumerate(M.gpr):
        t = expr.parse_gpr(rule)
        if t is not None:
            v = expr.eval_minmax(t, lin)
            lev[j] = v if v is not None else np.nan
    ok = np.isfinite(lev) & (lev > 0)
    thr = float(np.median(lev[ok])) if ok.any() else np.inf
    core = set(np.where(ok & (lev >= thr))[0].tolist())
    if M.biomass is not None:
        core.add(int(M.biomass))
    return core, lev, thr


def fastcore(L, col_ok, core, max_iter=200, log=None, biomass=None, is_exchange=None):
    """L: gem.IrrevLP of the generic model under the analysis bounds; col_ok: boolean mask of non-blocked columns;
    core: set of reaction indices. Returns (set of supported reactions, list of core reactions that could not be supported)."""
    S = sp.csc_matrix(L.A)
    n, m = S.shape[1], S.shape[0]
    clb = np.asarray(L.col_lb, dtype=float).copy()            # blocked columns cannot carry flux anyway: the consistency
    cub = np.asarray(L.col_ub, dtype=float).copy()            # mask is used only to leave blocked reactions out of the core
    rxn_of = np.asarray(L.rxn)
    is_ex = np.asarray(is_exchange, dtype=bool) if is_exchange is not None else np.zeros(int(rxn_of.max()) + 1, bool)
    cols_of = {}
    for k in range(n):
        cols_of.setdefault(int(rxn_of[k]), []).append(k)
    core = set(j for j in core if any(col_ok[k] for k in cols_of.get(j, [])))
    noncore_cols = np.array([k for k in range(n) if int(rxn_of[k]) not in core], dtype=int)
    if _solve(S, np.zeros(m), np.zeros(m), clb, cub, np.zeros(n)) is None:
        raise RuntimeError("the generic network is infeasible under the analysis bounds")
    A_set = set()
    J = set(core)
    dropped = []

    def partners(cols):
        out = []
        for k in cols:
            j = int(rxn_of[k])
            if is_ex[j]:                                       # uptake / secretion of the medium must stay possible
                continue
            o = int(L.bwd[j]) if int(L.fwd[j]) == int(k) else int(L.fwd[j])
            if o >= 0:
                out.append(o)
        return out

    def lp7_(cols):
        ub2 = cub.copy()
        ub2[partners(cols)] = 0.0                          # a reaction cannot be 'active' through its own forward/backward cycle
        return lp7(S, clb, ub2, cols)

    def lp10(forced_cols):
        lbv = clb.copy()
        for k in forced_cols:
            lbv[k] = max(lbv[k], EPS)
        ubv = np.maximum(cub, lbv)
        ubv[partners(forced_cols)] = 0.0
        cost = np.zeros(n)
        cost[noncore_cols] = 1.0
        x = _solve(S, np.zeros(m), np.zeros(m), lbv, ubv, cost)
        if x is None:
            return None
        return set(int(rxn_of[k]) for k in np.where(x > SUPPORT)[0])

    def step(cand_cols):
        sup = lp7_(cand_cols)
        if not sup:
            return False
        r = lp10(sorted(sup))
        if r is None:
            return False
        A_set.update(r)
        J.difference_update(A_set)
        return True

    it = 0
    while J and it < max_iter:
        it += 1
        fwd = [k for j in sorted(J) for k in cols_of[j] if col_ok[k] and L.fwd[j] == k]
        if step(fwd):
            continue
        bwd = [k for j in sorted(J) for k in cols_of[j] if col_ok[k] and L.bwd[j] == k]
        if step(bwd):
            continue
        j = sorted(J)[0]                                   # singleton mode
        ok = False
        for k in cols_of[j]:
            if col_ok[k] and step([k]):
                ok = True
                break
        if not ok:
            dropped.append(j)
            J.discard(j)
        if log and it % 10 == 0:
            log("    FASTCORE iteration %d: %d core reactions left, model %d reactions" % (it, len(J), len(A_set)))
    dropped += sorted(J)
    # the biomass / maintenance constraint of all analyses must stay satisfiable: add the sparsest network supporting it
    if biomass is not None:
        lbv = clb.copy()
        for k in cols_of.get(int(biomass), []):
            if L.fwd[int(biomass)] == k and col_ok[k]:
                lbv[k] = max(lbv[k], EPS)
        cost = np.ones(n)
        cost[[k for j in A_set for k in cols_of.get(j, [])]] = 0.0
        x = _solve(S, np.zeros(m), np.zeros(m), lbv, np.maximum(cub, lbv), cost)
        if x is not None:
            A_set.update(int(rxn_of[k]) for k in np.where(x > SUPPORT)[0])
    if not A_set:
        raise RuntimeError("FASTCORE supported no core reaction")
    return A_set, dropped


def write_model(M, keep, path, name):
    keep = sorted(set(int(j) for j in keep))
    S = sp.csc_matrix(M.S)
    used = set()
    rx = []
    for j in keep:
        col = S[:, j]
        mets = dict((M.met_ids[i], float(v)) for i, v in zip(col.indices, col.data))
        used |= set(col.indices.tolist())
        rx.append({"id": M.rxn_ids[j], "name": M.rxn_names[j], "metabolites": mets, "lower_bound": float(M.lb[j]),
                   "upper_bound": float(M.ub[j]), "gene_reaction_rule": M.gpr[j], "subsystem": M.subsystem[j],
                   "objective_coefficient": 1.0 if (M.biomass is not None and j == int(M.biomass)) else 0.0})
    mets = [{"id": M.met_ids[i], "name": M.met_names[i], "compartment": M.met_comp[i]} for i in sorted(used)]
    genes = sorted(set(g for r in rx for g in gem.gpr_genes(r["gene_reaction_rule"])))
    out = {"id": name, "version": "tissue model from %s" % M.name, "compartments": M.comp_names, "metabolites": mets,
           "reactions": rx, "genes": [{"id": g, "name": g} for g in genes]}
    with open(path, "w") as fh:
        json.dump(out, fh)
    return len(rx), len(mets)
