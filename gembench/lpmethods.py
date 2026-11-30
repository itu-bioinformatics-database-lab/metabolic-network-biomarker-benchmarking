# -*- coding: utf-8 -*-
"""Constraint-based biomarker scores: TIMBR (Blais et al. 2017) and the Abdik & Cakir (2024) family
(TIMBR as implemented there, modified TIMBR = E-TIMBR, TAMBOOR). One LP engine (HiGHS), two protocols."""
from __future__ import print_function
import os, pickle, logging
import numpy as np
from . import gem

LOG = logging.getLogger("gembench")

# Ham's medium (Robinson et al. 2020; Human-GEM metabolicTasks_Essential, 44 metabolites) + taurine, ornithine, NH3
HAM_NAMES = ["arginine", "histidine", "lysine", "methionine", "phenylalanine", "tryptophan", "tyrosine", "alanine",
             "glycine", "serine", "threonine", "aspartate", "glutamate", "asparagine", "glutamine", "isoleucine",
             "leucine", "proline", "valine", "cysteine", "thiamin", "hypoxanthine", "folate", "biotin", "pantothenate",
             "choline", "inositol", "nicotinamide", "pyridoxine", "riboflavin", "thymidine", "aquacob(III)alamin",
             "lipoic acid", "glucose", "sulfate", "linoleate", "linolenate", "O2", "H2O", "retinoate", "Fe2+", "Pi",
             "alpha-tocopherol", "gamma-tocopherol", "taurine", "ornithine", "NH3"]
HAM_BIGG = ["arg__L", "his__L", "lys__L", "met__L", "phe__L", "trp__L", "tyr__L", "ala__L", "gly", "ser__L", "thr__L",
            "asp__L", "glu__L", "asn__L", "gln__L", "ile__L", "leu__L", "pro__L", "val__L", "cys__L", "thm", "hxan",
            "fol", "btn", "pnto__R", "chol", "inost", "ncam", "pydxn", "ribflv", "thymd", "aqcobal", "lipoate",
            "glc__D", "so4", "lnlc", "lnlnca", "o2", "h2o", "retn", "fe2", "pi", "avite1", "yvite", "taur", "orn", "nh4"]
GLUCOSE, OXYGEN = "glucose", "O2"
INORGANIC = {"H2O", "Pi", "sulfate", "Fe2+"}        # not carbon sources: left unconstrained
GLC_UPTAKE, O2_UPTAKE, OTHER_UPTAKE, BIOMASS_MIN = 0.32, 1.76, 0.032, 1e-4
ACTIVE_TOL = 1e-5                                   # TAMBOOR: a reaction is "on" if flux > 1e-5
AC_FRACTION, AC_PRODUCIBLE = 0.9, 1e-6
BLAIS_FRACTION, BLAIS_CAP, BLAIS_PRODUCIBLE, BLAIS_BOUND = 0.9, 100.0, 1e-4, 1e6


def medium_exchanges(M):
    """Map the 47 medium components to exchange reaction indices of model M. Returns ({component: rxn index}, missing)."""
    by_name, by_id = {}, {}
    for j in np.where(M.is_exchange)[0]:
        i = M.ex_met[j]
        by_name.setdefault(str(M.met_names[i]).strip().lower(), j)
        mid = str(M.met_ids[i])
        by_id.setdefault(mid.rsplit("_", 1)[0] if "_" in mid else mid, j)
    out, missing = {}, []
    for nm, bg in zip(HAM_NAMES, HAM_BIGG):
        j = by_name.get(nm.lower())
        if j is None:
            j = by_id.get(bg)
        if j is None:
            missing.append(nm)
        else:
            out[nm] = j
    return out, missing


def constrained_bounds(M, protocol):
    """Reversible-model bounds for a protocol ('ac' or 'blais'). Positive exchange flux = secretion."""
    lb, ub = M.lb.copy(), M.ub.copy()
    ex = np.where(M.is_exchange)[0]
    for j in ex:                         # orient: forward = secretion
        if M.ex_sign[j] < 0:
            raise ValueError("exchange reaction %s is written as uptake; unsupported orientation" % M.rxn_ids[j])
    lb[ex] = 0.0                         # block every uptake ...
    ub[ex] = np.where(ub[ex] > 0, ub[ex], 1000.0)
    med, missing = medium_exchanges(M)
    for nm, j in med.items():            # ... except the medium
        if nm == GLUCOSE:
            lb[j] = -GLC_UPTAKE
        elif nm == OXYGEN:
            lb[j] = -O2_UPTAKE
        elif nm in INORGANIC:
            lb[j] = -1000.0
        else:
            lb[j] = -OTHER_UPTAKE
    info = {"medium_found": len(med), "medium_missing": missing, "biomass_reaction": None, "biomass_constraint": 0.0}
    if protocol == "ac":
        if M.biomass is not None:
            lb[M.biomass] = max(lb[M.biomass], BIOMASS_MIN)
            info["biomass_reaction"] = M.rxn_ids[M.biomass]
            info["biomass_constraint"] = BIOMASS_MIN
    elif protocol == "blais":
        lb[lb <= -1000.0] = -BLAIS_BOUND
        ub[ub >= 1000.0] = BLAIS_BOUND
    else:
        raise ValueError(protocol)
    return lb, ub, info


# Wall-clock limit for ONE LP solve (seconds). A solve that has not finished by then is recorded as not solved
# (NaN) and counted, instead of blocking the whole run. Typical solves take 0.1-10 s.
LP_TIME_LIMIT = float(os.environ.get("GEMBENCH_LP_TIME_LIMIT", "300"))


class Engine(object):
    def __init__(self, M, protocol, relax_biomass=False, bounds=None):
        self.M, self.protocol = M, protocol
        if bounds is None:
            lb, ub, self.info = constrained_bounds(M, protocol)
        else:                                       # explicit bounds (verification on toy networks)
            lb, ub = np.array(bounds[0], dtype=float), np.array(bounds[1], dtype=float)
            self.info = {"medium_found": 0, "medium_missing": [], "biomass_reaction": None, "biomass_constraint": 0.0}
        self.last_x = None
        self.n_timeout = 0
        self.n_solves = 0
        if relax_biomass and M.biomass is not None:
            lb[M.biomass] = min(lb[M.biomass], 0.0) if M.lb[M.biomass] <= 0 else M.lb[M.biomass]
            self.info["biomass_constraint"] = 0.0
        self.L = gem.IrrevLP(M, lb, ub)
        self.h = self.L.make_solver()
        self.idx = np.arange(self.L.n_col, dtype=np.int32)
        self.cost = np.zeros(self.L.n_col)
        self.is_ex_col = M.is_exchange[self.L.rxn]

    def _run(self):
        """One solve with its own time limit (HiGHS's time_limit counts the object's cumulative run time)."""
        import highspy
        h = self.h
        h.setOptionValue("time_limit", float(h.getRunTime()) + LP_TIME_LIMIT)
        h.run()
        self.n_solves += 1
        if h.getModelStatus() == highspy.HighsModelStatus.kTimeLimit:
            self.n_timeout += 1

    def _status_ok(self):
        import highspy
        return self.h.getModelStatus() == highspy.HighsModelStatus.kOptimal

    def set_cost(self, c):
        self.cost = np.asarray(c, dtype=float).copy()
        self.h.changeColsCost(self.L.n_col, self.idx, self.cost)

    def feasible(self):
        self.set_cost(np.zeros(self.L.n_col))
        self._run()
        return self._status_ok()

    def max_secretion(self, j):
        """Maximum net secretion through exchange reaction j (own uptake blocked)."""
        L, h = self.L, self.h
        f, b = L.fwd[j], L.bwd[j]
        if f < 0:
            return 0.0
        if b >= 0:
            h.changeColBounds(int(b), 0.0, 0.0)
        h.changeColCost(int(f), -1.0)
        self._run()
        ok = self._status_ok()
        val = -h.getInfo().objective_function_value if ok else np.nan
        h.changeColCost(int(f), 0.0)
        if b >= 0:
            h.changeColBounds(int(b), float(L.col_lb[b]), float(L.col_ub[b]))
        return float(val)

    def demand(self, j, required, block_uptake):
        """min sum(w v) with secretion of j >= required. Returns dict of network-demand measures (or None)."""
        L, h = self.L, self.h
        f, b = int(L.fwd[j]), int(L.bwd[j])
        h.changeColBounds(f, float(required), float(max(L.col_ub[f], required)))
        if block_uptake and b >= 0:
            h.changeColBounds(b, 0.0, 0.0)
        self._run()
        out = None
        self.last_x = None
        if self._status_ok():
            x = np.asarray(h.getSolution().col_value, dtype=float)
            self.last_x = x
            out = {"objective": float(h.getInfo().objective_function_value),
                   "sum_internal": float(x[~self.is_ex_col].sum()),
                   "sum_exchange": float(x[self.is_ex_col].sum()),
                   "n_active": int((x > ACTIVE_TOL).sum())}
        h.changeColBounds(f, float(L.col_lb[f]), float(L.col_ub[f]))
        if block_uptake and b >= 0:
            h.changeColBounds(b, float(L.col_lb[b]), float(L.col_ub[b]))
        return out


def _load(cache_file):
    with open(cache_file, "rb") as fh:
        return pickle.load(fh)


def worker_feasible(cache_file, protocol):
    M = _load(cache_file)
    E = Engine(M, protocol)
    return E.feasible(), E.info


def worker_max(cache_file, protocol, relax, rxn_idx):
    """Maximum secretion for a chunk of exchange reactions."""
    E = Engine(_load(cache_file), protocol, relax)
    E.set_cost(np.zeros(E.L.n_col))
    out = []
    for j in rxn_idx:
        before = E.n_timeout
        out.append((int(j), E.max_secretion(int(j)), int(E.n_timeout > before)))
    return out


def worker_demand(cache_file, protocol, relax, w_control, w_disease, tasks):
    """tasks: list of (rxn index, max secretion). Returns rows with condition-level demands."""
    M = _load(cache_file)
    E = Engine(M, protocol, relax)
    rows = {}
    n = len(M.rxn_ids)
    usage = {"control": np.zeros(n, dtype=np.int32), "disease": np.zeros(n, dtype=np.int32), "n_tasks": 0}
    for cond, w in (("control", w_control), ("disease", w_disease)):
        E.set_cost(np.asarray(w, dtype=float)[E.L.rxn])
        for j, mx in tasks:
            if protocol == "ac":
                req, block = AC_FRACTION * mx, False
            else:
                req, block = min(BLAIS_FRACTION * mx, BLAIS_CAP), True
            res = E.demand(int(j), req, block)
            if E.last_x is not None:               # which model reactions carry flux in this optimal solution
                act = np.unique(E.L.rxn[E.last_x > ACTIVE_TOL])
                usage[cond][act] += 1
            r = rows.setdefault(int(j), {"rxn": int(j), "max_secretion": float(mx), "required": float(req)})
            for k in ("objective", "sum_internal", "sum_exchange", "n_active"):
                r["%s_%s" % (k, cond)] = np.nan if res is None else res[k]
    usage["n_tasks"] = len(tasks)
    usage["timeouts"] = E.n_timeout
    usage["solves"] = E.n_solves
    return list(rows.values()), usage


def production_score(control, disease):
    """(X_control - X_disease) / (X_control + X_disease): positive = production predicted to be easier in disease."""
    control, disease = np.asarray(control, dtype=float), np.asarray(disease, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (control - disease) / (control + disease)
    return np.where(np.isfinite(s), s, np.nan)
