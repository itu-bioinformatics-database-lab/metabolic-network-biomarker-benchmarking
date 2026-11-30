"""Checks that the score implementations behave as their definitions require.

V1  Analytic toy network. Two routes from nutrient A to product B (short route R1; long route R2+R3). The LP engine
    used for all methods must return the minimum-cost route, its weighted objective (TIMBR-AC), its internal flux sum
    (E-TIMBR) and its number of active reactions (TAMBOOR) exactly as computed by hand, and the production score
    (C - D)/(C + D) must have the sign the definition requires.
V2  Antisymmetry on the real model. Exchanging the control and disease weights must flip the sign of every score
    (TIMBR, TIMBR-AC, E-TIMBR, TAMBOOR) while keeping its magnitude.
V3  Planted-signal recovery on the real model. Synthetic transcriptomes are generated in which only the genes of the
    reactions on the cheapest production route of one target metabolite are up-regulated in 'disease'. A correct
    implementation must then predict easier production of the target (score > 0). As a control, the same number of
    randomly chosen genes elsewhere in the network is up-regulated; the planted score must exceed that control score."""
from __future__ import print_function
import logging
import numpy as np
import pandas as pd
from . import gem, lpmethods as lp, expr
LOG = logging.getLogger("gembench")


def toy_model():
    M = gem.Model("toy")
    M.comp_names = {"c": "cytosol", "e": "extracellular"}
    mets = [{"id": i, "name": i, "compartment": i[-1]} for i in ("A_e", "A_c", "B_c", "C_c", "B_e")]
    R = [("EX_A", {"A_e": -1}, -10, 1000, ""), ("T1", {"A_e": -1, "A_c": 1}, 0, 1000, "g1"),
         ("R1", {"A_c": -1, "B_c": 1}, 0, 1000, "g2"), ("R2", {"A_c": -1, "C_c": 1}, 0, 1000, "g3"),
         ("R3", {"C_c": -1, "B_c": 1}, 0, 1000, "g4"), ("T2", {"B_c": -1, "B_e": 1}, 0, 1000, "g5"),
         ("EX_B", {"B_e": -1}, 0, 1000, "")]
    rx = [{"id": a, "name": a, "mets": b, "lb": c, "ub": d, "gpr": e, "subsystem": ""} for a, b, c, d, e in R]
    M = gem._assemble(M, mets, rx)
    return M


def v1_toy():
    M = toy_model()
    rows = []
    ex_b = M.rxn_ids.index("EX_B")
    for w in ([2, 1, 1, 1, 1, 1, 2], [2, 1, 5, 1, 1, 1, 2], [2, 1, 3, 1, 2, 1, 2]):
        E = lp.Engine(M, "ac", bounds=(M.lb, M.ub))
        E.set_cost(np.asarray(w, dtype=float)[E.L.rxn])
        r = E.demand(ex_b, 1.0, False)
        short = w[2]
        long_ = w[3] + w[4]
        exp_obj = w[0] + w[1] + min(short, long_) + w[5] + w[6]
        exp_int = 3.0 if short < long_ else 4.0
        exp_act = 5 if short < long_ else 6
        if short == long_:
            exp_int, exp_act = np.nan, np.nan          # tie: any convex combination is optimal
        ok = abs(r["objective"] - exp_obj) < 1e-7
        if exp_int == exp_int:
            ok = ok and abs(r["sum_internal"] - exp_int) < 1e-7 and r["n_active"] == exp_act
        rows.append({"test": "V1 toy network, weights %s" % w, "expected": "objective %.1f, internal flux %s, active %s" % (exp_obj, exp_int, exp_act),
                     "observed": "objective %.6g, internal flux %.6g, active %d" % (r["objective"], r["sum_internal"], r["n_active"]),
                     "pass": bool(ok)})
    s = float(lp.production_score(10.0, 5.0))
    rows.append({"test": "V1 production score sign", "expected": "control cost 10, disease cost 5 -> +1/3 (easier in disease)",
                 "observed": "%.6f" % s, "pass": abs(s - 1.0 / 3.0) < 1e-12})
    return rows


def v2_antisymmetry(cf, M, relax, wc_ac, wd_ac, wc_bl, wd_bl, maxsec, n=12, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for prot, wc, wd in (("ac", wc_ac, wd_ac), ("blais", wc_bl, wd_bl)):
        pool = sorted(maxsec[prot].items())
        if not pool:
            continue
        pick = [pool[i] for i in sorted(rng.choice(len(pool), min(n, len(pool)), replace=False))]
        a, _ = lp.worker_demand(cf, prot, relax[prot], wc, wd, pick)
        b, _ = lp.worker_demand(cf, prot, relax[prot], wd, wc, pick)
        keys = ([("objective", "TIMBR-AC"), ("sum_internal", "E-TIMBR"), ("n_active", "TAMBOOR")] if prot == "ac"
                else [("objective", "TIMBR")])
        for k, nm in keys:
            sa = np.array([lp.production_score(r["%s_control" % k], r["%s_disease" % k]) for r in a], dtype=float)
            sb = np.array([lp.production_score(r["%s_control" % k], r["%s_disease" % k]) for r in b], dtype=float)
            ok = np.isfinite(sa) & np.isfinite(sb)
            err = float(np.max(np.abs(sa[ok] + sb[ok]))) if ok.any() else np.nan
            tol = 1e-6 if k == "objective" else 0.05   # vertex-dependent measures may pick another optimal vertex
            frac = float(np.mean(np.abs(sa[ok] + sb[ok]) <= tol)) if ok.any() else np.nan
            rows.append({"test": "V2 antisymmetry %s (%d metabolites)" % (nm, int(ok.sum())),
                         "expected": "score(swapped) = -score", "observed": "max |s + s_swapped| = %.3g; share within tolerance %.2f" % (err, frac),
                         "pass": bool(ok.any() and (frac == 1.0 if k == "objective" else frac >= 0.8))})
    return rows


def v3_planted(cf, M, relax, g2s, maxsec, n_targets=20, seed=2, n_per_group=20):
    """Synthetic expression: log2 values N(8, 0.25); 'disease' = control + 1.5 on the planted genes."""
    rng = np.random.default_rng(seed)
    sym_of_rxn = {}
    for j, rule in enumerate(M.gpr):
        gs = [g2s[g] for g in gem.gpr_genes(rule) if g in g2s]
        if gs:
            sym_of_rxn[j] = sorted(set(gs))
    syms = sorted(set(s for v in sym_of_rxn.values() for s in v))
    if len(syms) < 50:
        return [{"test": "V3 planted signal", "expected": "", "observed": "too few model genes with expression", "pass": False}]
    E = lp.Engine(lp._load(cf), "ac", relax["ac"])
    pool = sorted(maxsec["ac"].items())
    pick = [pool[i] for i in rng.permutation(len(pool))]
    base = pd.DataFrame(rng.normal(8.0, 0.25, size=(2 * n_per_group, len(syms))), columns=syms)
    y = np.r_[np.zeros(n_per_group, bool), np.ones(n_per_group, bool)]
    res = {m: {"planted": [], "random": []} for m in ("TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR")}
    used = 0
    for j, mx in pick:
        if used >= n_targets:
            break
        E.set_cost(np.ones(E.L.n_col))
        r = E.demand(int(j), lp.AC_FRACTION * mx, False)
        if r is None or E.last_x is None:
            continue
        route = set(int(k) for k in np.unique(E.L.rxn[E.last_x > lp.ACTIVE_TOL]))
        planted = sorted(set(s for k in route if k in sym_of_rxn for s in sym_of_rxn[k]))
        if len(planted) < 2:
            continue
        others = [s for s in syms if s not in set(planted)]
        rand = list(rng.choice(others, len(planted), replace=False))
        used += 1
        for kind, gs in (("planted", planted), ("random", rand)):
            X = base.copy()
            X.loc[y, gs] += 1.5
            de = expr.moderated_t(X, y)
            mc, mk = de["mean_control"].to_dict(), de["mean_case"].to_dict()
            wc, wd = expr.ac_weights(M, g2s, mc, mk, "linear")[:2]
            a, _ = lp.worker_demand(cf, "ac", relax["ac"], wc, wd, [(j, mx)])
            for k, nm in (("objective", "TIMBR-AC"), ("sum_internal", "E-TIMBR"), ("n_active", "TAMBOOR")):
                res[nm][kind].append(float(lp.production_score(a[0]["%s_control" % k], a[0]["%s_disease" % k])))
            if j in maxsec["blais"]:
                bc, bd = expr.timbr_weights(M, g2s, de)[:2]
                b, _ = lp.worker_demand(cf, "blais", relax["blais"], bc, bd, [(j, maxsec["blais"][j])])
                res["TIMBR"][kind].append(float(lp.production_score(b[0]["objective_control"], b[0]["objective_disease"])))
    rows = []
    for m, d in res.items():
        p, q = np.array(d["planted"]), np.array(d["random"])
        fp = float(np.mean(p > 1e-9)) if len(p) else np.nan
        fq = float(np.mean(q > 1e-9)) if len(q) else np.nan
        fpair = float(np.mean(p > q)) if len(p) and len(p) == len(q) else np.nan
        rows.append({"test": "V3 planted signal %s (%d targets)" % (m, len(p)),
                     "expected": "planted route up -> score > 0, and larger than with the same number of random genes up",
                     "observed": "score > 0: planted %.2f, random %.2f; planted > random (same target) %.2f; median planted %.3g, random %.3g" % (
                         fp, fq, fpair, np.median(p) if len(p) else np.nan, np.median(q) if len(q) else np.nan),
                     "pass": bool(len(p) and fp >= 0.8 and fpair >= 0.8) if m in ("TIMBR", "TIMBR-AC") else None,
                     "planted_positive": fp, "random_positive": fq, "planted_greater_than_random": fpair})
    return rows
