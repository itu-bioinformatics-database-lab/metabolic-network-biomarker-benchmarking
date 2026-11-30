"""Builds the cohort-specific tissue models (see tissue.py) and, after the per-cohort runs, compares them with the
generic model.
  python -m gembench.tissuerun build   --datasets D --external E --work W --n-jobs N [--model HumanGEM-1.11.0]
  python -m gembench.tissuerun compare --generic RESULTS_GENERIC --tissue RESULTS_TISSUE_DIR --out OUT"""
from __future__ import print_function
import os, sys, json, glob, argparse, pickle, logging
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from . import gem, expr, metmap, lpmethods as lp, tissue, groups, run as R_

logging.basicConfig(level=logging.INFO, format="%(asctime)s INFO %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
LOG = logging.getLogger("tissue")


def build_one(ck, c, cf, bf, ginfo, ext, name, n_blocked):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s INFO %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    M = lp._load(cf)
    lb, ub, _ = lp.constrained_bounds(M, "ac")
    L = gem.IrrevLP(M, lb, ub)
    col_ok = np.load(bf)["col_ok"]
    Xg, yg, gi = expr.load_table(c["transcriptomics"])
    Xg = expr.prepare_expression(Xg, gi)
    g2s, _ = metmap.map_genes(ginfo, Xg.columns)
    core, lev, thr = tissue.core_reactions(M, g2s, Xg)
    n_expr = len(core)
    # every exchange reaction that can secrete in the generic model stays in the core, so that each metabolite scored with
    # the generic model can also be scored with the tissue model (same metabolites, different network around them)
    core |= set(int(j) for j in np.where(M.is_exchange)[0] if L.fwd[j] >= 0 and col_ok[int(L.fwd[j])])
    LOG.info("%s: %d expression core reactions (median gene-rule level %.3g) + exchanges = %d; running FASTCORE", ck, n_expr, thr, len(core))
    try:
        keep, dropped = tissue.fastcore(L, col_ok, core, max_iter=400, log=lambda m: LOG.info("%s %s", ck, m), biomass=M.biomass,
                                        is_exchange=M.is_exchange)
    except Exception as e:
        LOG.error("%s: tissue model could not be built (%s); this cohort is skipped", ck, e)
        return {"cohort": ck, "tissue_model": "", "expression_core_reactions": n_expr, "core_reactions": len(core), "error": str(e)}
    tname = "%s-tissue-%s" % (name, ck)
    d = os.path.join(ext + "_tissue", ck)
    os.makedirs(os.path.join(d, "models"), exist_ok=True)
    n_r, n_m = tissue.write_model(M, keep, os.path.join(d, "models", tname + ".json"), tname)
    for f in glob.glob(os.path.join(ext, "models", "*.tsv")) + [os.path.join(ext, "models", "Recon3D.json")]:
        dst = os.path.join(d, "models", os.path.basename(f))
        if os.path.isfile(f) and not os.path.lexists(dst):
            os.symlink(f, dst)
    for f in ("refmet_cache.json", "hgnc_complete_set.txt"):
        src, dst = os.path.join(ext, f), os.path.join(d, f)
        if os.path.isfile(src) and not os.path.lexists(dst):
            os.symlink(src, dst)
    Mt = gem.load_cobra_json(os.path.join(d, "models", tname + ".json"), tname)
    feas = lp.Engine(Mt, "ac").feasible()
    if feas:                                                  # only feasible tissue models are analysed
        with open(os.path.join(d, "tissue_model_name.txt"), "w") as fh:
            fh.write(tname + "\n")
    LOG.info("%s: tissue model %d reactions (%d core not supported), feasible %s", ck, n_r, len(dropped), feas)
    return {"cohort": ck, "tissue_model": tname, "expression_core_reactions": n_expr, "core_reactions": len(core), "core_not_supported": len(dropped),
            "model_reactions": n_r, "model_metabolites": n_m, "exchange_reactions": int(Mt.is_exchange.sum()),
            "generic_reactions": len(M.rxn_ids), "blocked_in_generic": n_blocked, "feasible_under_medium": bool(feas)}


def build(a):
    ext, work = os.path.abspath(a.external), os.path.abspath(a.work)
    os.makedirs(os.path.join(work, "tissue"), exist_ok=True)
    models = R_.discover_models(ext, {a.model})
    if not models:
        raise SystemExit("generic model %s not found in %s/models" % (a.model, ext))
    name, path = models[0]
    M = R_.load_model(name, path)
    cf = os.path.join(work, "tissue", name + ".pkl")
    with open(cf, "wb") as fh:
        pickle.dump(M, fh)
    lb, ub, _ = lp.constrained_bounds(M, "ac")
    L = gem.IrrevLP(M, lb, ub)
    bf = os.path.join(work, "tissue", "blocked_%s.npz" % name)
    if os.path.isfile(bf):
        col_ok = np.load(bf)["col_ok"]
    else:
        LOG.info("consistency check of %s: maximising each of %d columns (opposite direction of the reaction switched off)", name, L.n_col)
        ok = set()
        cols = list(range(L.n_col))
        size = max(20, int(np.ceil(len(cols) / float(max(a.n_jobs, 1) * 4))))
        res = Parallel(n_jobs=a.n_jobs)(delayed(tissue.worker_blocked)(cf, "ac", False, cols[i:i + size]) for i in range(0, len(cols), size))
        mx = np.zeros(L.n_col)
        for r in res:
            for k, v in r:
                mx[k] = v
        col_ok = mx > tissue.TOL
        np.savez_compressed(bf, col_ok=col_ok, maxflux=mx)
    blocked_rxn = sorted(set(range(len(M.rxn_ids))) - set(int(L.rxn[k]) for k in np.where(col_ok)[0]))
    LOG.info("consistency: %d of %d reactions blocked under the analysis medium", len(blocked_rxn), len(M.rxn_ids))
    hgnc = metmap.hgnc_table(os.path.join(ext, "hgnc_complete_set.txt"))
    tsvs = [os.path.join(ext, "models", "genes.tsv")] + sorted(glob.glob(os.path.join(ext, "models", "genes_v*.tsv")), reverse=True)
    ginfo = metmap.model_gene_symbols(M, tsvs, hgnc)
    cohorts = R_.discover_cohorts(os.path.abspath(a.datasets))
    todo = [(ck, c) for ck, c in sorted(cohorts.items()) if not ck.lower().endswith("_prot")]
    LOG.info("building %d tissue models in parallel", len(todo))
    rows = Parallel(n_jobs=max(1, min(a.n_jobs, len(todo))))(
        delayed(build_one)(ck, c, cf, bf, ginfo, ext, name, len(blocked_rxn)) for ck, c in todo)
    pd.DataFrame(rows).to_csv(os.path.join(work, "tissue", "tissue_models.csv"), index=False)


def compare(a):
    os.makedirs(a.out, exist_ok=True)
    g = pd.read_csv(os.path.join(a.generic, "tables", "B1_concordance.csv"))
    fam = json.load(open(os.path.join(a.generic, "summary.json"))).get("families", {})
    prim = g[(g.variant == "primary")]
    rows, pools = [], []
    for d in sorted(glob.glob(os.path.join(a.tissue, "*", "tables", "B1_concordance.csv"))):
        t = pd.read_csv(d)
        t = t[t.variant == "primary"]
        ck = t["cohort"].iloc[0] if len(t) else None
        for _, r in t.iterrows():
            gg = prim[(prim.cohort == r["cohort"]) & (prim.method == r["method"]) & (prim.model == a.model)]
            rows.append({"cohort": r["cohort"], "family": fam.get(r["cohort"], r["cohort"]), "method": r["method"],
                         "n_generic": gg["n"].iloc[0] if len(gg) else np.nan, "n_tissue": r["n"],
                         "rho_generic": gg["rho_signed"].iloc[0] if len(gg) else np.nan, "rho_tissue": r["rho_signed"],
                         "p_tissue": r.get("p_signed", np.nan)})
        pf = os.path.join(os.path.dirname(d), "X1_pool_concordance.csv")
        if os.path.isfile(pf):
            pools.append(pd.read_csv(pf))
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(a.out, "T1_generic_vs_tissue_per_cohort.csv"), index=False)
    meta = []
    for (m), gm in T.groupby("method"):
        for col, lab in (("rho_tissue", "tissue"), ("rho_generic", "generic")):
            x = gm.rename(columns={col: "rho_signed", "n_tissue" if lab == "tissue" else "n_generic": "n"})
            x = x[["family", "n", "rho_signed"]].dropna()
            r = groups._pool(x, "rho_signed") if len(x) else {"k": 0}
            if r.get("k"):
                meta.append({"method": m, "model": lab, "k": r["k"], "rho_pooled": r.get("rho_pooled"), "ci_lo": r.get("ci_lo"),
                             "ci_hi": r.get("ci_hi"), "p": r.get("p")})
    pd.DataFrame(meta).to_csv(os.path.join(a.out, "T2_generic_vs_tissue_meta.csv"), index=False)
    if pools:
        P = pd.concat(pools)
        P["family"] = P["cohort"].map(lambda k: fam.get(k, k))
        pm = []
        for (meth, k), gg in P.groupby(["method", "score"]):
            r = groups._pool(gg.rename(columns={"rho": "rho_signed"}), "rho_signed")
            if r.get("k"):
                pm.append({"method": meth, "score": k, "k": r["k"], "rho_pooled": r.get("rho_pooled"), "ci_lo": r.get("ci_lo"),
                           "ci_hi": r.get("ci_hi"), "p": r.get("p")})
        pd.DataFrame(pm).to_csv(os.path.join(a.out, "T3_tissue_secretion_vs_pool_meta.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if len(T):
            fig, ax = plt.subplots(figsize=(5.5, 5))
            for m, gm in T.groupby("method"):
                ax.scatter(gm["rho_generic"], gm["rho_tissue"], label=m, s=22)
            lim = [-0.6, 0.6]
            ax.plot(lim, lim, "k--", lw=0.8)
            ax.axhline(0, color="0.7", lw=0.6)
            ax.axvline(0, color="0.7", lw=0.6)
            ax.set_xlim(lim)
            ax.set_ylim(lim)
            ax.set_xlabel("rho with measured change, generic model")
            ax.set_ylabel("rho with measured change, tissue model")
            ax.set_title("Generic vs tissue-specific models (each point: cohort x method)", fontsize=9)
            ax.legend(frameon=False, fontsize=7)
            fig.tight_layout()
            fig.savefig(os.path.join(a.out, "Fig11_generic_vs_tissue.png"), dpi=200)
            fig.savefig(os.path.join(a.out, "Fig11_generic_vs_tissue.pdf"))
    except Exception as e:
        print("figure failed:", e)
    print("generic vs tissue comparison written to", a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "compare"])
    ap.add_argument("--datasets", default="data/datasets")
    ap.add_argument("--external", default="resources")
    ap.add_argument("--work", default="work")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--model", default="HumanGEM-1.11.0")
    ap.add_argument("--generic", default="")
    ap.add_argument("--tissue", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    build(a) if a.what == "build" else compare(a)
