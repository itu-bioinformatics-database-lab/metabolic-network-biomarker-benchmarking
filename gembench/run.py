# -*- coding: utf-8 -*-
"""Entry point:  python -m gembench.run --datasets datasets [--quick] [--n-jobs N]"""
from __future__ import print_function
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, re, glob, json, time, math, pickle, argparse, logging, platform, traceback, zipfile, datetime, itertools
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from . import gem, expr, lpmethods as lp, metmap, bench, refmet, mlref, verify, infoflow, groups, paired as pairmod, flow, equiv, pool, perturb, __version__

LOG = logging.getLogger("gembench")
LP_METHODS = ["TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR"]
NET_METHODS = ["NEIGHBOUR", "REPORTER"]
SIGNED = {"TIMBR": True, "TIMBR-AC": True, "E-TIMBR": True, "TAMBOOR": True, "NEIGHBOUR": True, "REPORTER": False}
MODEL_FILES = [("HumanGEM-1.11.0", "Human-GEM_v1.11.0.yml"), ("HumanGEM-1.0.2", "Human-GEM_v1.0.2.yml"),
               ("HumanGEM-2.0.0", "Human-GEM_v2.0.0.yml"), ("HumanGEM-2.1.1", "Human-GEM_v2.1.1.yml"),
               ("Recon3D", "Recon3D.json")]
# reaction / metabolite counts of the published files as read by gem.py (a different count = damaged or wrong file)
EXPECTED = {"HumanGEM-1.0.2": (13520, 8438), "HumanGEM-1.11.0": (13069, 8366), "HumanGEM-2.0.0": (12931, 8461),
            "HumanGEM-2.1.1": (12748, 8374), "Recon3D": (10600, 5835)}
SOURCES = {"HumanGEM-1.0.2": "https://github.com/SysBioChalmers/Human-GEM (tag v1.0.2, ModelFiles/yml/humanGEM.yml)",
           "HumanGEM-1.11.0": "https://github.com/SysBioChalmers/Human-GEM (tag v1.11.0, model/Human-GEM.yml)",
           "HumanGEM-2.0.0": "https://github.com/SysBioChalmers/Human-GEM (tag v2.0.0, model/Human-GEM.yml)",
           "HumanGEM-2.1.1": "https://github.com/SysBioChalmers/Human-GEM (tag v2.1.1, model/Human-GEM.yml)",
           "Recon3D": "http://bigg.ucsd.edu/static/models/Recon3D.json"}


class Cfg(object):
    def __init__(self, a):
        q = a.quick
        self.quick, self.seed, self.n_jobs = q, a.seed, a.n_jobs
        self.n_perm = 500 if q else 10000
        self.n_boot = 100 if q else 1000
        self.n_split = 30 if q else 300
        self.n_label_perm = a.n_label_perm if a.n_label_perm >= 0 else (1 if q else 10)
        self.n_null_sets = 40 if q else 1000
        self.cv_repeats = 2 if q else 5
        self.k_grid = [10, 20]
        self.n_degeneracy = 4 if q else 30
        self.max_mets = a.max_mets
        self.fdr = 0.05
        self.primary = a.primary
        self.groups = getattr(a, "groups", "")
        self.datasets = os.path.abspath(a.datasets)


def setup_logging(out):
    LOG.setLevel(logging.INFO)
    LOG.handlers = []
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(os.path.join(out, "logs", "pipeline.log"), mode="a")):
        h.setFormatter(fmt)
        LOG.addHandler(h)


def detect_jobs(n):
    if n and n > 0:
        return n
    for v in ("SLURM_NTASKS", "SLURM_CPUS_ON_NODE"):
        if os.environ.get(v, "").isdigit():
            return int(os.environ[v])
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count() or 1


def prun(jobs, n_jobs, label, every=900):
    """joblib.Parallel with a progress line every 15 min, so a slow or stuck step is visible in the log."""
    jobs = list(jobs)
    n = len(jobs)
    t0 = last = time.time()
    try:
        gen = Parallel(n_jobs=n_jobs, return_as="generator")(jobs)
    except TypeError:                                   # old joblib
        return Parallel(n_jobs=n_jobs)(jobs)
    res = []
    for i, r in enumerate(gen, 1):
        res.append(r)
        now = time.time()
        if now - last >= every and i < n:
            LOG.info("  %s: %d/%d batches done after %.1f min (about %.0f min left)", label, i, n, (now - t0) / 60.0,
                     (now - t0) / i * (n - i) / 60.0)
            last = now
    return res


def chunks(seq, n_jobs, lo=2, hi=16):
    seq = list(seq)
    if not seq:
        return []
    size = int(min(hi, max(lo, math.ceil(len(seq) / float(max(1, n_jobs))))))
    return [seq[i:i + size] for i in range(0, len(seq), size)]


# ============================================================================ discovery
def discover_cohorts(root):
    met, gen = {}, {}
    for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True):
        b = os.path.basename(f)
        m = re.match(r"(?i)^metabdata[_-](.+)\.csv$", b)
        g = re.match(r"(?i)^genedata[_-](.+)\.csv$", b)
        if m:
            met[m.group(1)] = f
        elif g:
            gen[g.group(1)] = f
    out = {}
    for k in sorted(set(met) & set(gen), key=lambda s: s.lower()):
        out[k] = {"metabolomics": met[k], "transcriptomics": gen[k]}
    for k in sorted(set(met) ^ set(gen)):
        LOG.warning("cohort '%s' has only one of metabData_/geneData_ -> ignored", k)
    return out


def discover_models(ext, wanted):
    mdir = os.path.join(ext, "models")
    found = []
    known = dict((f, n) for n, f in MODEL_FILES)
    for name, fn in MODEL_FILES:
        p = os.path.join(mdir, fn)
        if os.path.isfile(p):
            found.append((name, p))
    for p in sorted(glob.glob(os.path.join(mdir, "*.yml")) + glob.glob(os.path.join(mdir, "*.json"))):
        if os.path.basename(p) not in known:
            found.append((os.path.splitext(os.path.basename(p))[0], p))
    if wanted:
        found = [f for f in found if f[0] in wanted]
    return found


def load_model(name, path):
    M = gem.load_cobra_json(path, name) if path.lower().endswith(".json") else gem.load_humangem_yml(path, name)
    M.name = name
    return M


def verify_models(models):
    """Every model file must load and have the published size; otherwise stop with instructions."""
    import hashlib
    rows, bad = [], []
    for name, path in models:
        row = {"model": name, "file": path, "source": SOURCES.get(name, "user-supplied")}
        try:
            with open(path, "rb") as fh:
                row["sha256"] = hashlib.sha256(fh.read()).hexdigest()
            M = load_model(name, path)
            row.update({"reactions": len(M.rxn_ids), "metabolites": len(M.met_ids)})
            exp = EXPECTED.get(name)
            row["expected"] = "%d/%d" % exp if exp else ""
            row["status"] = "ok" if (exp is None or exp == (len(M.rxn_ids), len(M.met_ids))) else "WRONG SIZE"
        except Exception as e:
            row["status"] = "UNREADABLE: %s" % e
        if row["status"] != "ok":
            bad.append(row)
        rows.append(row)
    return rows, bad


def gene_symbols(M, genes_tsv):
    if getattr(M, "gene_names", None):
        return dict(M.gene_names)
    out = {}
    if genes_tsv and os.path.isfile(genes_tsv):
        files = [genes_tsv] + sorted(f for f in glob.glob(os.path.join(os.path.dirname(genes_tsv), "genes*.tsv")) if f != genes_tsv)
        for f in files:                  # the latest annotation first; older releases fill in retired identifiers
            t = pd.read_csv(f, sep="\t", dtype=str).fillna("")
            for g, sy in zip(t["genes"], t["geneSymbols"]):
                if sy and g not in out:
                    out[g] = sy
    return out


def species_index(M):
    """Compartment-independent metabolite species -> set of gene ids of all reactions involving it."""
    key = []
    for mid, nm in zip(M.met_ids, M.met_names):
        key.append(metmap.bigg_base(mid) if re.search(r"_[a-z]$", str(mid)) else metmap.norm_name(nm))
    S = M.S.tocsr()
    genes_of_rxn = [set(gem.gpr_genes(r)) for r in M.gpr]
    sp = {}
    for i, k in enumerate(key):
        g = sp.setdefault(k, set())
        for j in S.indices[S.indptr[i]:S.indptr[i + 1]]:
            g |= genes_of_rxn[j]
    return key, sp


# ============================================================================ stage: scores
def network_scores(M, key, sp, gid2sym, de, rxns):
    """LP-free predictors per exchange metabolite: NEIGHBOUR (mean moderated t of neighbouring genes, signed) and
    REPORTER (Patil & Nielsen 2005 reporter-metabolite Z, background-corrected, unsigned)."""
    t = {g: float(de.at[s, "t"]) for g, s in gid2sym.items()}
    p = {g: float(de.at[s, "p"]) for g, s in gid2sym.items()}
    z = {g: float(stats.norm.isf(min(max(p[g], 1e-300), 1 - 1e-16))) for g in p}
    zall = np.array(list(z.values()))
    mu, sd = zall.mean(), zall.std(ddof=1)
    nb, rp, ng = [], [], []
    for j in rxns:
        genes = [g for g in sp.get(key[M.ex_met[j]], ()) if g in t]
        ng.append(len(genes))
        if not genes:
            nb.append(np.nan)
            rp.append(np.nan)
            continue
        nb.append(float(np.mean([t[g] for g in genes])))
        k = len(genes)
        rp.append(float((sum(z[g] for g in genes) / math.sqrt(k) - math.sqrt(k) * mu) / sd))
    return np.array(nb), np.array(rp), np.array(ng)


def assemble_scores(M, ac_rows, bl_rows, suffix=""):
    rows = {}
    ps = lambda a, b: float(lp.production_score(a, b))
    for r in ac_rows:
        d = rows.setdefault(r["rxn"], {"rxn": r["rxn"]})
        d["max_secretion_ac"] = r["max_secretion"]
        d["TIMBR-AC" + suffix] = ps(r["objective_control"], r["objective_disease"])
        d["E-TIMBR" + suffix] = ps(r["sum_internal_control"], r["sum_internal_disease"])
        d["E-TIMBR(exchange-sum)" + suffix] = ps(r["sum_exchange_control"], r["sum_exchange_disease"])
        d["TAMBOOR" + suffix] = ps(r["n_active_control"], r["n_active_disease"])
        for k in ("objective", "sum_internal", "n_active"):
            for c in ("control", "disease"):
                d["ac_%s_%s%s" % (k, c, suffix)] = r["%s_%s" % (k, c)]
    for r in bl_rows:
        d = rows.setdefault(r["rxn"], {"rxn": r["rxn"]})
        d["max_secretion_blais"] = r["max_secretion"]
        d["TIMBR"] = ps(r["objective_control"], r["objective_disease"])
        d["blais_objective_control"], d["blais_objective_disease"] = r["objective_control"], r["objective_disease"]
    df = pd.DataFrame(list(rows.values()))
    if len(df):
        df.insert(1, "metabolite", [M.met_names[M.ex_met[j]] for j in df["rxn"]])
        df.insert(2, "exchange_reaction", [M.rxn_ids[j] for j in df["rxn"]])
        df = df.sort_values("rxn").reset_index(drop=True)
    return df


def run_scores(ctx):
    cfg, W = ctx["cfg"], ctx["work"]
    models, cohorts = ctx["models"], ctx["cohorts"]
    # ---- model caches, feasibility, maximum secretion
    for name, path in models:
        cf = os.path.join(W, "models", name + ".pkl")
        if not os.path.isfile(cf):
            M = load_model(name, path)
            with open(cf, "wb") as fh:
                pickle.dump(M, fh, protocol=4)
    minfo = []
    for name, path in models:
        cf = os.path.join(W, "models", name + ".pkl")
        with open(cf, "rb") as fh:
            M = pickle.load(fh)
        ctx["M"][name] = M
        ginfo = metmap.model_gene_symbols(M, ctx["genes_tsvs"], ctx["hgnc"])
        ctx["ginfo"][name] = ginfo
        sym = dict((g, d["symbol"]) for g, d in ginfo.items() if d["symbol"])
        ctx["sym"][name] = sym
        ctx["species"][name] = species_index(M)
        ctx["midx"][name] = metmap.ModelIndex(M, path, ctx["hg_mets"], ctx["recon3d_json"])
        row = {"model": name, "file": os.path.basename(path), "version": M.version, "reactions": len(M.rxn_ids),
               "metabolites": len(M.met_ids), "exchange_reactions": int(M.is_exchange.sum()),
               "reactions_with_gene_rule": int(sum(1 for g in M.gpr if g.strip())),
               "genes": len(set(g for r in M.gpr for g in gem.gpr_genes(r))),
               "genes_with_symbol": int(sum(1 for g in set(g for r in M.gpr for g in gem.gpr_genes(r)) if sym.get(g))),
               "metabolite_species": len(ctx["midx"][name].species),
               "species_with_database_identifiers": ctx["midx"][name].n_with_ids}
        relax = {}
        for prot in ("ac", "blais"):
            ok, info = lp.worker_feasible(cf, prot)
            relax[prot] = False
            if not ok and prot == "ac":
                relax[prot] = True
                LOG.warning("%s: medium + biomass >= %g is infeasible -> biomass constraint relaxed for this model", name, lp.BIOMASS_MIN)
            elif not ok:
                LOG.error("%s: protocol %s infeasible even without biomass constraint", name, prot)
            row["medium_components_found"] = info["medium_found"]
            row["medium_missing"] = ";".join(info["medium_missing"])
            row["biomass_reaction"] = M.rxn_ids[M.biomass] if M.biomass is not None else ""
            row["feasible_" + prot] = bool(ok)
        row["biomass_constraint_relaxed"] = relax["ac"]
        ctx["relax"][name] = relax
        minfo.append(row)
        LOG.info("model %s: %d reactions, %d exchange, medium %d/47, biomass %s", name, row["reactions"],
                 row["exchange_reactions"], row["medium_components_found"], row["biomass_reaction"])
    pd.DataFrame(minfo).to_csv(os.path.join(ctx["tables"], "S1_models.csv"), index=False)

    for name, _ in models:
        M = ctx["M"][name]
        cf = os.path.join(W, "models", name + ".pkl")
        ex = [int(j) for j in np.where(M.is_exchange)[0]]
        if cfg.max_mets:                 # testing only: a small subset, preferring metabolites that are likely to be measured
            rng = np.random.default_rng(bench.seed_for(cfg.seed, "maxmets", name))
            med, _ = lp.medium_exchanges(M)
            pool = [j for j in ex if j not in set(med.values())]
            measured = set()
            for c in cohorts.values():
                measured |= set(pd.read_csv(c["metabolomics"], nrows=0).columns)
            au = metmap.map_metabolites(sorted(measured), M, ctx["midx"][name], pool, ctx["refmet"])
            pref = sorted(set(au.loc[au["status"] == "accepted", "rxn"]))
            pool = pref if len(pref) >= cfg.max_mets else pool
            ex = sorted(rng.choice(pool, min(cfg.max_mets, len(pool)), replace=False).tolist())
        for prot in ("ac", "blais"):
            f = os.path.join(W, "maxsec", "%s__%s.csv" % (name, prot))
            if os.path.isfile(f):
                continue
            t0 = time.time()
            res = prun([delayed(lp.worker_max)(cf, prot, ctx["relax"][name][prot], ch) for ch in chunks(ex, cfg.n_jobs, 2, 12)],
                       cfg.n_jobs, "maximum secretion %s/%s" % (name, prot))
            rows = [x for r in res for x in r]
            mt = pd.DataFrame(rows, columns=["rxn", "max_secretion", "lp_time_limit_reached"]).sort_values("rxn")
            mt.to_csv(f + ".tmp", index=False)
            os.replace(f + ".tmp", f)
            nto = int(mt["lp_time_limit_reached"].sum())
            ctx.setdefault("lp_limits", []).append({"step": "maximum secretion", "model": name, "protocol": prot, "cohort": "",
                                                    "solves": len(mt), "time_limit_reached": nto})
            LOG.info("maximum secretion %s / %s: %d exchange reactions in %.1f min%s", name, prot, len(rows), (time.time() - t0) / 60.0,
                     ("; %d LPs hit the %.0f s limit (treated as not producible)" % (nto, lp.LP_TIME_LIMIT)) if nto else "")
    prod = []
    for name, _ in models:
        M = ctx["M"][name]
        ctx["maxsec"][name] = {}
        for prot, thr in (("ac", lp.AC_PRODUCIBLE), ("blais", lp.BLAIS_PRODUCIBLE)):
            t = pd.read_csv(os.path.join(W, "maxsec", "%s__%s.csv" % (name, prot)))
            ok = t[np.isfinite(t["max_secretion"]) & (t["max_secretion"] > thr)]
            ctx["maxsec"][name][prot] = dict(zip(ok["rxn"].astype(int), ok["max_secretion"]))
            prod.append({"model": name, "protocol": prot, "exchange_tested": len(t), "producible": len(ok), "threshold": thr})
    pd.DataFrame(prod).to_csv(os.path.join(ctx["tables"], "S1_producible_metabolites.csv"), index=False)
    LOG.info("producible metabolites: %s", "; ".join("%s/%s=%d" % (p["model"], p["protocol"], p["producible"]) for p in prod))

    # ---- cohorts: expression, differential expression, mapping
    cinfo = []
    for ck, c in cohorts.items():
        Xg, yg, gi = expr.load_table(c["transcriptomics"])
        Xg = expr.prepare_expression(Xg, gi)
        Xm, ym, mi = expr.load_table(c["metabolomics"])
        Xr, Xl = expr.prepare_metabolomics(Xm, mi)
        de = expr.moderated_t(Xg, yg)
        ref = bench.reference_table(Xr, Xl, ym)
        ref, mli = mlref.add_references(ref, Xl, ym, bench.seed_for(cfg.seed, "mlref", ck), cfg.n_jobs)
        ctx.setdefault("mlinfo", []).append(dict(cohort=ck, **mli))
        covf = os.path.join(os.path.dirname(c["metabolomics"]), "covariates_%s.csv" % ck)
        if os.path.isfile(covf):
            cov = pd.read_csv(covf)
            if len(cov) == len(ym):
                adj, used = pairmod.adjusted_effect(Xl[list(ref["measured_name"])], ym, cov)
                ref["adjusted_t"] = adj
                ref.loc[~ref["usable"], "adjusted_t"] = np.nan
                c["covariates_used"] = used
                LOG.info("cohort %s: covariate-adjusted reference (%s)", ck, ", ".join(used) or "no covariate usable")
        c.update({"Xg": Xg, "yg": yg, "Xr": Xr, "Xl": Xl, "ym": ym, "de": de, "ref": ref})
        paired = (len(yg) == len(ym)) and bool(np.array_equal(yg, ym))
        cinfo.append({"cohort": ck, "expr_cases": gi["n_case"], "expr_controls": gi["n_control"], "genes": gi["n_genes"],
                      "expression_scale": gi["expression_scale_detected"], "limma_prior_df": de.attrs.get("prior_df"),
                      "frac_genes_fdr05": float((de["fdr"] < 0.05).mean()),
                      "metab_cases": mi["n_case"], "metab_controls": mi["n_control"], "metabolites_measured": int(Xr.shape[1]),
                      "metabolites_usable": int(ref["usable"].sum()), "metabolomics_scale": mi["metabolomics_scale_detected"],
                      "zeros_treated_as_missing": mi["zeros_treated_as_missing"], "missing_cells": mi["n_missing_cells"],
                      "frac_metabolites_q05": float((ref["q_mwu"] < 0.05).mean()),
                      "frac_metabolites_higher_in_cases": float((ref["rank_biserial"] > 0).mean()),
                      "same_sample_order_in_both_omics": paired})
        ref.to_csv(os.path.join(ctx["tables"], "S2_reference_%s.csv" % ck), index=False)
        de.reset_index().rename(columns={"index": "gene"}).to_csv(os.path.join(ctx["tables"], "S2_differential_expression_%s.csv" % ck), index=False)
        LOG.info("cohort %s: expr %d+%d samples, %d genes (%s); metab %d+%d samples, %d usable metabolites", ck, gi["n_case"],
                 gi["n_control"], gi["n_genes"], gi["expression_scale_detected"], mi["n_case"], mi["n_control"], int(ref["usable"].sum()))
    # families of cohorts that share control samples
    sig = {}
    for ck, c in cohorts.items():
        v = c["Xr"].values[~c["ym"]]
        sig[ck] = set(hash(tuple(np.round(r[np.isfinite(r)][:25], 6))) for r in v)
    fam = {ck: ck for ck in cohorts}
    for a, b in itertools.combinations(list(cohorts), 2):
        if len(sig[a] & sig[b]) >= 0.5 * min(len(sig[a]), len(sig[b])):
            root = fam[a]
            for k in fam:
                if fam[k] == fam[b]:
                    fam[k] = root
    for row in cinfo:
        row["family_shared_controls"] = fam[row["cohort"]]
    ctx["family"] = fam
    pd.DataFrame(cinfo).to_csv(os.path.join(ctx["tables"], "S2_cohorts.csv"), index=False)

    # ---- mapping, weights and network-demand LPs; results are checkpointed per cohort x model
    maps, gsum, msum = [], [], []
    os.makedirs(os.path.join(ctx["tables"], "mapping"), exist_ok=True)
    wdir = os.path.join(W, "weights")
    todo = [(ck, name) for ck in cohorts for name, _ in models]
    for n_done, (ck, name) in enumerate(todo):
        c = cohorts[ck]
        c.setdefault("map", {})
        c.setdefault("g2s", {})
        usable = list(c["ref"].loc[c["ref"]["usable"], "measured_name"])
        M = ctx["M"][name]
        cf = os.path.join(W, "models", name + ".pkl")
        g2s, gaud = metmap.map_genes(ctx["ginfo"][name], c["Xg"].columns)
        c["g2s"][name] = g2s
        gsum.append(metmap.gene_summary(gaud, c["Xg"].shape[1], ck, name))
        gaud.insert(0, "model", name)
        gaud.insert(0, "cohort", ck)
        gaud.to_csv(os.path.join(ctx["tables"], "mapping", "genes_%s_%s.csv" % (ck, name)), index=False)
        prodset = sorted(set(ctx["maxsec"][name]["ac"]) | set(ctx["maxsec"][name]["blais"]))
        aud = metmap.map_metabolites(usable, M, ctx["midx"][name], prodset, ctx["refmet"])
        msum.append(metmap.metabolite_summary(aud, ck, name))
        aud.insert(0, "model", name)
        aud.insert(0, "cohort", ck)
        maps.append(aud)
        mp = aud[aud["status"] == "accepted"].reset_index(drop=True)
        c["map"][name] = mp
        c.setdefault("audit", {})[name] = aud
        mc, mk = c["de"]["mean_control"].to_dict(), c["de"]["mean_case"].to_dict()
        variants = [("obs", c["de"], mc, mk, None)]
        if name == cfg.primary:
            for k in range(cfg.n_label_perm):
                rng = np.random.default_rng(bench.seed_for(cfg.seed, "labelperm", ck, k))
                yp = rng.permutation(c["yg"])
                dep = expr.moderated_t(c["Xg"], yp)
                variants.append(("perm%02d" % k, dep, dep["mean_control"].to_dict(), dep["mean_case"].to_dict(), set(mp["rxn"])))
        jobs, keys = [], []
        for tag, de, mc_, mk_, only in variants:
            sf = os.path.join(W, "scores", "%s__%s__%s.csv" % (ck, name, tag))
            if os.path.isfile(sf):
                continue
            specs = [("ac", "", expr.ac_weights(M, g2s, mc_, mk_, "linear")[:2]),
                     ("blais", "", expr.timbr_weights(M, g2s, de)[:2])]
            for prot, suf, (wc, wd) in specs:
                tasks = [(j, mx) for j, mx in sorted(ctx["maxsec"][name][prot].items()) if (only is None or j in only)]
                wf = os.path.join(wdir, "%s__%s__%s__%s%s.npz" % (ck, name, tag, prot, suf.strip("[]")))
                np.savez_compressed(wf, wc=wc, wd=wd)
                for ch in chunks(tasks, cfg.n_jobs, 2, 16):
                    jobs.append(delayed(_demand_job)(cf, prot, ctx["relax"][name][prot], wf, ch))
                    keys.append((tag, prot, suf))
        if not jobs:
            continue
        t0 = time.time()
        res = prun(jobs, cfg.n_jobs, "%s x %s LPs" % (ck, name))
        agg, use = {}, {}
        n_to = sum(int(u.get("timeouts", 0)) for _, u in res)
        n_so = sum(int(u.get("solves", 0)) for _, u in res)
        ctx.setdefault("lp_limits", []).append({"step": "demand", "model": name, "protocol": "ac+blais", "cohort": ck,
                                                "solves": n_so, "time_limit_reached": n_to})
        if n_to:
            LOG.warning("%s x %s: %d of %d LPs hit the %.0f s limit (score = NaN for those metabolites)", ck, name, n_to, n_so,
                        lp.LP_TIME_LIMIT)
        for k, (r, u) in zip(keys, res):
            agg.setdefault(k[0], {}).setdefault((k[1], k[2]), []).extend(r)
            if k[0] == "obs":
                d = use.setdefault(k[1], {"control": 0, "disease": 0, "n_tasks": 0})
                d["control"] = d["control"] + u["control"]
                d["disease"] = d["disease"] + u["disease"]
                d["n_tasks"] += u["n_tasks"]
        for prot, d in use.items():
            np.savez_compressed(os.path.join(W, "scores", "%s__%s__usage_%s.npz" % (ck, name, prot)), **d)
        for tag, parts in agg.items():
            df = assemble_scores(M, parts.get(("ac", ""), []), parts.get(("blais", ""), []))
            if tag == "obs":
                key, sp = ctx["species"][name]
                nb, rp, ng = network_scores(M, key, sp, g2s, c["de"], list(df["rxn"]))
                df["NEIGHBOUR"], df["REPORTER"], df["n_neighbour_genes"] = nb, rp, ng
            sf = os.path.join(W, "scores", "%s__%s__%s.csv" % (ck, name, tag))
            df.to_csv(sf + ".tmp", index=False)
            os.replace(sf + ".tmp", sf)
        LOG.info("[%d/%d] %s x %s: %d LP batches (%d score sets) in %.1f min; %d model genes with data; %d mapped metabolites",
                 n_done + 1, len(todo), ck, name, len(jobs), len(agg), (time.time() - t0) / 60.0, len(g2s), len(mp))
    pd.concat(maps).to_csv(os.path.join(ctx["tables"], "S3_metabolite_mapping_audit.csv"), index=False)
    pd.DataFrame(msum).to_csv(os.path.join(ctx["tables"], "S3_metabolite_mapping_rates.csv"), index=False)
    pd.DataFrame(gsum).to_csv(os.path.join(ctx["tables"], "S3_gene_mapping_rates.csv"), index=False)
    pd.DataFrame(ctx.get("lp_limits", [])).to_csv(os.path.join(ctx["tables"], "S4_lp_time_limits.csv"), index=False)
    pd.DataFrame(ctx.get("mlinfo", [])).to_csv(os.path.join(ctx["tables"], "S2_ml_references.csv"), index=False)
    ctx["msum"], ctx["gsum"] = pd.DataFrame(msum), pd.DataFrame(gsum)
    # load everything back
    for ck, c in cohorts.items():
        c["scores"], c["perm"] = {}, {}
        for name, _ in models:
            c["scores"][name] = pd.read_csv(os.path.join(W, "scores", "%s__%s__obs.csv" % (ck, name)))
            c["scores"][name].to_csv(os.path.join(ctx["tables"], "scores", "scores_%s_%s.csv" % (ck, name)), index=False)
            if name == cfg.primary:
                c["perm"] = [pd.read_csv(os.path.join(W, "scores", "%s__%s__perm%02d.csv" % (ck, name, k)))
                             for k in range(cfg.n_label_perm)
                             if os.path.isfile(os.path.join(W, "scores", "%s__%s__perm%02d.csv" % (ck, name, k)))]


def _demand_job(cf, prot, relax, wfile, tasks):
    w = np.load(wfile)
    return lp.worker_demand(cf, prot, relax, w["wc"], w["wd"], tasks)


def _degeneracy_job(cf, relax, wfile, tasks):
    """Re-solve with a different simplex configuration to expose non-uniqueness of vertex-dependent quantities."""
    w = np.load(wfile)
    with open(cf, "rb") as fh:
        M = pickle.load(fh)
    out = []
    for alt in (False, True):
        E = lp.Engine(M, "ac", relax)
        if alt:
            E.h.setOptionValue("presolve", "off")
            E.h.setOptionValue("simplex_strategy", 4)
        rows = {}
        for cond, ww in (("control", w["wc"]), ("disease", w["wd"])):
            E.set_cost(np.asarray(ww, dtype=float)[E.L.rxn])
            for j, mx in tasks[::-1] if alt else tasks:
                r = E.demand(int(j), lp.AC_FRACTION * mx, False)
                d = rows.setdefault(int(j), {"rxn": int(j)})
                for k in ("objective", "sum_internal", "n_active"):
                    d["%s_%s" % (k, cond)] = np.nan if r is None else r[k]
        out.append(rows)
    res = []
    for j in out[0]:
        a, b = out[0][j], out[1][j]
        row = {"rxn": j}
        for k, nm in (("objective", "TIMBR-AC"), ("sum_internal", "E-TIMBR"), ("n_active", "TAMBOOR")):
            sa = float(lp.production_score(a[k + "_control"], a[k + "_disease"]))
            sb = float(lp.production_score(b[k + "_control"], b[k + "_disease"]))
            row[nm + "_solverA"], row[nm + "_solverB"] = sa, sb
            row[nm + "_rel_diff_control_level"] = abs(a[k + "_control"] - b[k + "_control"]) / max(abs(a[k + "_control"]), 1e-12)
        res.append(row)
    return res


def run_degeneracy(ctx):
    cfg, W = ctx["cfg"], ctx["work"]
    name = cfg.primary
    if name not in ctx["M"] or cfg.n_degeneracy <= 0:
        return None
    cf = os.path.join(W, "models", name + ".pkl")
    jobs, keys = [], []
    for ck, c in ctx["cohorts"].items():
        mp = c["map"][name]
        pool = [j for j in mp["rxn"] if j in ctx["maxsec"][name]["ac"]]
        if not pool:
            continue
        rng = np.random.default_rng(bench.seed_for(cfg.seed, "degeneracy", ck))
        sel = sorted(rng.choice(pool, min(cfg.n_degeneracy, len(pool)), replace=False).tolist())
        wf = os.path.join(W, "weights", "%s__%s__obs__ac.npz" % (ck, name))
        if not os.path.isfile(wf):
            continue
        for ch in chunks([(j, ctx["maxsec"][name]["ac"][j]) for j in sel], cfg.n_jobs, 2, 6):
            jobs.append(delayed(_degeneracy_job)(cf, ctx["relax"][name]["ac"], wf, ch))
            keys.append(ck)
    if not jobs:
        return None
    res = prun(jobs, cfg.n_jobs, "solver-degeneracy check")
    rows = []
    for ck, r in zip(keys, res):
        for x in r:
            x["cohort"] = ck
            rows.append(x)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ctx["tables"], "S4_solver_degeneracy_points.csv"), index=False)
    summ = []
    for m in ("TIMBR-AC", "E-TIMBR", "TAMBOOR"):
        a, b = df[m + "_solverA"].values, df[m + "_solverB"].values
        ok = np.isfinite(a) & np.isfinite(b)
        summ.append({"method": m, "n_metabolite_instances": int(ok.sum()),
                     "spearman_between_solver_configurations": bench.spearman(a, b)[0],
                     "frac_sign_agreement": float(np.mean(np.sign(np.round(a[ok], 9)) == np.sign(np.round(b[ok], 9)))) if ok.any() else np.nan,
                     "median_abs_score_difference": float(np.nanmedian(np.abs(a - b))),
                     "median_abs_score": float(np.nanmedian(np.abs(a))),
                     "median_rel_diff_condition_level": float(np.nanmedian(df[m + "_rel_diff_control_level"]))})
    out = pd.DataFrame(summ)
    out.to_csv(os.path.join(ctx["tables"], "S4_solver_degeneracy_summary.csv"), index=False)
    return out


# ============================================================================ stage: paired (same individuals)
def _paired_eval_job(ck, m, S, L, y, n_shuffle, seed):
    return ck, m, pairmod.evaluate_individual(S, L, y, n_shuffle, np.random.default_rng(seed))


def _ceiling_job(ck, j0, Xg, Lm, y, seed, n_null):
    P, rho, p, nulls = pairmod.ridge_ceiling(Xg, Lm, y, seed, n_null=n_null)
    return ck, j0, P, rho, nulls


def run_paired(ctx):
    cfg, T = ctx["cfg"], ctx["tables"]
    P_ = cfg.primary
    M = ctx["M"][P_]
    cf = os.path.join(ctx["work"], "models", P_ + ".pkl")
    use = {}
    for ck, c in ctx["cohorts"].items():
        if not (len(c["yg"]) == len(c["ym"]) and np.array_equal(c["yg"], c["ym"])):
            LOG.warning("paired analyses skipped for %s: rows of the two tables are not the same individuals", ck)
            continue
        mp = c["map"][P_]
        ms = ctx["maxsec"][P_]["ac"]
        mp = mp[mp["rxn"].isin(list(ms))].drop_duplicates("rxn").reset_index(drop=True)
        if len(mp) < 10:
            continue
        use[ck] = mp
    # P1: individual LPs
    jobs, keys, use_sel = [], [], {}
    for ck, mp in use.items():
        c = ctx["cohorts"][ck]
        g2s = c["g2s"][P_]
        cols = sorted(set(g2s.values()) & set(c["Xg"].columns))
        Xg = c["Xg"][cols]
        y = c["ym"].astype(bool)
        mc = Xg[~y].mean().to_dict()
        tasks = [(int(j), ctx["maxsec"][P_]["ac"][int(j)]) for j in mp["rxn"]]
        sel = list(range(len(y))) if not cfg.quick else sorted(list(np.where(y)[0][:12]) + list(np.where(~y)[0][:12]))
        use_sel[ck] = sel
        nc = int((~y).sum())
        for i in sel:
            prof = Xg.iloc[i].to_dict()
            loo = None
            if not y[i] and nc > 2:                        # leave-one-out control mean for control individuals
                loo = dict((g, (nc * mc[g] - prof[g]) / (nc - 1.0)) for g in mc)
            jobs.append(delayed(pairmod.worker_individual)(cf, ctx["relax"][P_]["ac"], g2s, mc, [(i, prof, loo)], tasks))
            keys.append(ck)
    LOG.info("individual-level LPs: %d individuals x mapped metabolites (%s)", len(jobs), ", ".join("%s %d" % (k, len(v)) for k, v in use.items()))
    res = prun(jobs, cfg.n_jobs, "individual-level LPs")
    rows = {}
    for ck, r in zip(keys, res):
        rows.setdefault(ck, []).extend(r)
    summ, permet, ev_jobs, mats = [], [], [], {}
    for ck, mp in use.items():
        c = ctx["cohorts"][ck]
        sel = use_sel[ck]
        sc = pairmod.individual_scores(rows[ck], sel, list(mp["rxn"]))
        L = c["Xl"][list(mp["measured_name"])].values[sel].astype(float)
        y = c["ym"][sel].astype(bool)
        mats[ck] = (sc, L, y)
        for m, S in sc.items():
            ev_jobs.append(delayed(_paired_eval_job)(ck, m, S, L, y, 50 if cfg.quick else 1000, bench.seed_for(cfg.seed, "p1", ck, m)))
    for ck, m, ev in prun(ev_jobs, cfg.n_jobs, "pairing-shuffle null"):
        mp = use[ck]
        for subset, e in ev.items():
            summ.append({"cohort": ck, "method": m, "subset": subset, "individuals": e["n"], "metabolites": int(np.isfinite(e["rho"]).sum()),
                         "median_rho": e["median_rho"], "null_median_mean": e["null_median_mean"], "null_median_sd": e["null_median_sd"],
                         "p_median_vs_pairing_shuffle": e["p_median"], "metabolites_q10": e["n_q10"]})
            for j in range(len(mp)):
                permet.append({"cohort": ck, "method": m, "subset": subset, "metabolite": mp["measured_name"].iloc[j],
                               "rho": e["rho"][j], "p_shuffle": e["p"][j], "q": e["q"][j]})
    s1, s1m = pd.DataFrame(summ), pd.DataFrame(permet)
    s1.to_csv(os.path.join(T, "P1_individual_level_summary.csv"), index=False)
    s1m.to_csv(os.path.join(T, "P1_individual_level_per_metabolite.csv"), index=False)
    # P3: data-driven ceiling (all usable metabolites)
    cj = []
    for ck in use:
        c = ctx["cohorts"][ck]
        mets = list(c["ref"].loc[c["ref"]["usable"], "measured_name"])
        Lall = c["Xl"][mets].values.astype(float)
        for j0 in range(0, len(mets), 25):                  # metabolites in chunks, so cohorts run in parallel
            cj.append(delayed(_ceiling_job)(ck, j0, c["Xg"], Lall[:, j0:j0 + 25], c["ym"].astype(bool),
                                            bench.seed_for(cfg.seed, "p3", ck, j0), 5 if cfg.quick else 20))
    parts = {}
    for ck, j0, Pm, rho, nulls in prun(cj, cfg.n_jobs, "data-driven ceiling"):
        parts.setdefault(ck, []).append((j0, Pm, rho, nulls))
    csum, cper = [], []
    rng = np.random.default_rng(bench.seed_for(cfg.seed, "p3g"))
    for ck in sorted(parts):
        pp = sorted(parts[ck], key=lambda t: t[0])
        Pm = np.hstack([t[1] for t in pp])
        rho = np.concatenate([t[2] for t in pp])
        nulls = np.hstack([t[3] for t in pp])
        pooled = nulls[np.isfinite(nulls)]
        p = np.array([(1 + np.sum(pooled >= r - 1e-12)) / (1.0 + len(pooled)) if np.isfinite(r) else np.nan for r in rho])
        c = ctx["cohorts"][ck]
        ref = c["ref"]
        mets = list(ref.loc[ref["usable"], "measured_name"])
        q = pairmod.bh(p)
        rb_pred = bench.rank_biserial(Pm, c["ym"].astype(bool))
        rb_meas = ref.set_index("measured_name").loc[mets, "rank_biserial"].values
        mapped = set(use[ck]["measured_name"])
        inmap = np.array([mm in mapped for mm in mets])
        g_all = bench.perm_spearman(rb_pred, rb_meas, 2000, rng)
        g_map = bench.perm_spearman(rb_pred[inmap], rb_meas[inmap], 2000, rng) if inmap.sum() >= 10 else (np.nan, np.nan, 0)
        csum.append({"cohort": ck, "metabolites": len(mets), "median_oof_rho": float(np.nanmedian(rho)),
                     "null_median_oof_rho": float(np.nanmedian(nulls)), "share_metabolites_q10": float(np.nanmean(q < 0.10)),
                     "median_oof_rho_mapped": float(np.nanmedian(rho[inmap])) if inmap.any() else np.nan,
                     "group_ceiling_rho_all": g_all[0], "group_ceiling_p_all": g_all[1],
                     "group_ceiling_rho_mapped": g_map[0], "group_ceiling_p_mapped": g_map[1], "n_mapped": int(inmap.sum())})
        for j, mm in enumerate(mets):
            cper.append({"cohort": ck, "metabolite": mm, "mapped_to_model": bool(inmap[j]), "oof_rho": rho[j], "p": p[j], "q": q[j],
                         "rank_biserial_predicted": rb_pred[j], "rank_biserial_measured": rb_meas[j]})
    s3, s3m = pd.DataFrame(csum), pd.DataFrame(cper)
    # P4: mechanistic ceiling
    mech = []
    for ck, mp in use.items():
        c = ctx["cohorts"][ck]
        idx = ctx["midx"][P_]
        g2s = c["g2s"][P_]
        lev, gs = {}, {}
        for _, r in mp.iterrows():
            lev[r["measured_name"]] = c["Xl"][r["measured_name"]].values.astype(float)
            gs[r["measured_name"]] = pairmod.enzyme_genes(M, g2s, idx.species[r["species"]]["mets"]) if r["species"] in idx.species else []
        t = pairmod.mechanistic_ceiling(c["Xg"], lev, gs, np.random.default_rng(bench.seed_for(cfg.seed, "p4", ck)),
                                       200 if cfg.quick else 1000)
        t.insert(0, "cohort", ck)
        mech.append(t)
    s4 = pd.concat(mech) if mech else pd.DataFrame()
    s4.to_csv(os.path.join(T, "P4_mechanistic_ceiling.csv"), index=False)
    if len(s4):
        m4 = s4.groupby("cohort").agg(metabolites=("metabolite", "count"), share_p05=("p_vs_random_genes", lambda x: float(np.nanmean(x < 0.05))),
                                      median_max_abs_rho=("max_abs_rho", "median")).reset_index()
        s3 = s3.merge(m4.rename(columns={"metabolites": "mech_metabolites", "share_p05": "mech_share_enzymes_beat_random_p05",
                                         "median_max_abs_rho": "mech_median_max_abs_rho"}), on="cohort", how="left")
    s3.to_csv(os.path.join(T, "P3_ceiling_summary.csv"), index=False)
    s3m.to_csv(os.path.join(T, "P3_ceiling_per_metabolite.csv"), index=False)
    for _, r in s3.iterrows():
        LOG.info("ceiling %s: median out-of-fold rho %.3f (shuffled %.3f); group ceiling rho %.2f (p %.3g)", r["cohort"],
                 r["median_oof_rho"], r["null_median_oof_rho"], r["group_ceiling_rho_mapped"], r["group_ceiling_p_mapped"])
    return {"individual": s1, "individual_per_metabolite": s1m, "ceiling": s3, "ceiling_per_metabolite": s3m, "mechanistic": s4}


# ============================================================================ stage: information-flow chain
def _flow_ablation_job(ck, cf, relax, fc, tasks, seed):
    return ck, seed, flow.worker_ablation(cf, relax, fc, tasks, [seed])[0][1]


def _flow_attr_job(ck, cf, relax, wc, wd, tasks, gcols):
    return ck, flow.worker_attribution(cf, relax, wc, wd, tasks, gcols)


def run_flow(ctx):
    cfg, T = ctx["cfg"], ctx["tables"]
    P_ = cfg.primary
    rng = np.random.default_rng(bench.seed_for(cfg.seed, "flow"))
    out = {}
    # A: reverse coverage and taxonomy (all models)
    rows, taxs = [], []
    for name, _ in ctx["models"]:
        M, idx = ctx["M"][name], ctx["midx"][name]
        for ck, c in ctx["cohorts"].items():
            if name not in c.get("audit", {}):
                continue
            r, tax, _ = flow.reverse_flow(ck, name, c["audit"][name], c["ref"], idx, M, c["g2s"][name], c["de"])
            rows += r
            taxs.append(tax)
    out["reverse"] = pd.DataFrame(rows)
    out["taxonomy"] = pd.concat(taxs) if taxs else pd.DataFrame()
    out["reverse"].to_csv(os.path.join(T, "F1_reverse_flow.csv"), index=False)
    out["taxonomy"].to_csv(os.path.join(T, "F1_coverage_taxonomy.csv"), index=False)
    # C (distance): local transcriptional change around each metabolite vs its measured change (all models)
    drows, dsum = [], []
    for name, _ in ctx["models"]:
        M, idx = ctx["M"][name], ctx["midx"][name]
        A, _ = flow.reaction_graph(M)
        for ck, c in ctx["cohorts"].items():
            mp = c["map"][name]
            rat = flow.reaction_abs_t(M, c["g2s"][name], c["de"])
            rb = c["ref"].set_index("measured_name")["rank_biserial"]
            recs = []
            for _, r in mp.drop_duplicates("species").iterrows():
                if r["species"] not in idx.species:
                    continue
                d = flow.distance_profile(M, A, idx.species[r["species"]]["mets"], rat)
                if d:
                    d.update({"cohort": ck, "model": name, "measured_name": r["measured_name"], "abs_rb": abs(float(rb[r["measured_name"]]))})
                    recs.append(d)
            drows += recs
            t = pd.DataFrame(recs)
            for kind in ("ball", "shell"):
                for dd in range(1, 5):
                    col = "%s%d" % (kind, dd)
                    if len(t) >= 10 and col in t and t[col].notna().sum() >= 10:
                        ok = t[col].notna()
                        rho, p, n = bench.perm_spearman(t.loc[ok, col].values, t.loc[ok, "abs_rb"].values, 2000, rng)
                        dsum.append({"cohort": ck, "model": name, "neighbourhood": kind, "distance": dd, "n": n, "rho": rho, "p": p})
    out["distance"] = pd.DataFrame(drows)
    out["distance_summary"] = pd.DataFrame(dsum)
    out["distance"].to_csv(os.path.join(T, "F5_distance_per_metabolite.csv"), index=False)
    out["distance_summary"].to_csv(os.path.join(T, "F5_distance_summary.csv"), index=False)
    # B: ablation and attribution (primary model)
    M = ctx["M"][P_]
    cf = os.path.join(ctx["work"], "models", P_ + ".pkl")
    relax = ctx["relax"][P_]["ac"]
    ms = ctx["maxsec"][P_]["ac"]
    seeds = [bench.seed_for(cfg.seed, "ablation", k) for k in range(2 if cfg.quick else 5)]
    ab_jobs, at_jobs, use = [], [], {}
    for ck, c in ctx["cohorts"].items():
        mp = c["map"][P_]
        mp = mp[mp["rxn"].isin(list(ms))].drop_duplicates("rxn").reset_index(drop=True)
        if len(mp) < 10:
            continue
        use[ck] = mp
        g2s = c["g2s"][P_]
        wc, wd, info = expr.ac_weights(M, g2s, c["de"]["mean_control"].to_dict(), c["de"]["mean_case"].to_dict(), "linear")
        tasks = [(int(j), ms[int(j)]) for j in mp["rxn"]]
        gcols = dict((j, sorted(set(g2s[g] for g in gem.gpr_genes(M.gpr[j]) if g in g2s))) for j in range(len(M.rxn_ids)))
        for ch in chunks(tasks, cfg.n_jobs, 2, 10):
            for sd in seeds:
                ab_jobs.append(delayed(_flow_ablation_job)(ck, cf, relax, info["fc"], ch, sd))
            at_jobs.append(delayed(_flow_attr_job)(ck, cf, relax, wc, wd, ch, gcols))
    scr = {}
    for ck, sd, sc in prun(ab_jobs, cfg.n_jobs, "ablation (scrambled expression)"):
        for m, d in sc.items():
            scr.setdefault((ck, m, sd), {}).update(d)
    arows = []
    for ck, mp in use.items():
        c = ctx["cohorts"][ck]
        real = c["scores"][P_].set_index("rxn")
        rbv = c["ref"].set_index("measured_name").loc[mp["measured_name"], "rank_biserial"].values
        for m in ("TIMBR-AC", "E-TIMBR", "TAMBOOR"):
            if m not in real.columns:
                continue
            rv = real[m].reindex(mp["rxn"]).values.astype(float)
            dom, conc_s = [], []
            for sd in seeds:
                sv = np.array([scr.get((ck, m, sd), {}).get(int(j), np.nan) for j in mp["rxn"]], dtype=float)
                dom.append(bench.spearman(rv, sv)[0])
                conc_s.append(bench.spearman(sv, rbv)[0])
            arows.append({"cohort": ck, "method": m, "metabolites": len(mp), "network_dominance_median": float(np.nanmedian(dom)),
                          "network_dominance_min": float(np.nanmin(dom)), "network_dominance_max": float(np.nanmax(dom)),
                          "concordance_real": bench.spearman(rv, rbv)[0], "concordance_scrambled_median": float(np.nanmedian(conc_s))})
    out["ablation"] = pd.DataFrame(arows)
    out["ablation"].to_csv(os.path.join(T, "F2_ablation_network_dominance.csv"), index=False)
    att = {}
    for ck, rows_ in prun(at_jobs, cfg.n_jobs, "score attribution and alternative optima"):
        att.setdefault(ck, []).extend(rows_)
    trows, srows, crows = [], [], []
    for ck, mp in use.items():
        c = ctx["cohorts"][ck]
        t = pd.DataFrame(att.get(ck, []))
        if not len(t):
            continue
        t = t.merge(mp[["rxn", "measured_name"]], on="rxn", how="left")
        t.insert(0, "cohort", ck)
        trows.append(t)
        srows.append({"cohort": ck, "metabolites": len(t), "median_effective_reactions": float(t["effective_reactions"].median()),
                      "median_effective_genes": float(t["effective_genes"].median()),
                      "median_share_without_gene": float(t["share_without_gene"].median()),
                      "share_etimbr_sign_ambiguous": float(t["etimbr_sign_ambiguous"].mean())})
        if len(c["yg"]) == len(c["ym"]) and np.array_equal(c["yg"], c["ym"]):
            dc = flow.driver_coupling(c["Xg"], c["Xl"], t, np.random.default_rng(bench.seed_for(cfg.seed, "driver", ck)),
                                      200 if cfg.quick else 1000)
            dc.insert(0, "cohort", ck)
            crows.append(dc)
            srows[-1]["driver_genes_beat_random_p05"] = float(np.nanmean(dc["p_vs_random"] < 0.05))
            srows[-1]["driver_median_max_abs_rho"] = float(dc["max_abs_rho"].median())
    out["attribution"] = pd.concat(trows) if trows else pd.DataFrame()
    out["attribution_summary"] = pd.DataFrame(srows)
    out["driver_coupling"] = pd.concat(crows) if crows else pd.DataFrame()
    out["attribution"].to_csv(os.path.join(T, "F3_attribution_per_metabolite.csv"), index=False)
    out["attribution_summary"].to_csv(os.path.join(T, "F3_attribution_summary.csv"), index=False)
    out["driver_coupling"].to_csv(os.path.join(T, "F4_driver_gene_coupling.csv"), index=False)
    for _, r in out["ablation"].iterrows():
        LOG.info("ablation %s %s: network dominance %.2f; concordance real %.2f vs scrambled %.2f", r["cohort"], r["method"],
                 r["network_dominance_median"], r["concordance_real"], r["concordance_scrambled_median"])
    return out


# ============================================================================ stage: equivalence with the original TIMBR code
def run_equivalence(ctx):
    cfg, T = ctx["cfg"], ctx["tables"]
    P_ = cfg.primary
    M = ctx["M"][P_]
    cf = os.path.join(ctx["work"], "models", P_ + ".pkl")
    rules = []
    for ck, c in ctx["cohorts"].items():
        s_, _ = equiv.e2_rules(M, c["g2s"][P_], c["de"])
        s_.insert(0, "cohort", ck)
        rules.append(s_)
    e2 = pd.concat(rules) if rules else pd.DataFrame()
    ck = max(sorted(ctx["cohorts"]), key=lambda k: len(ctx["cohorts"][k]["g2s"][P_]))
    c = ctx["cohorts"][ck]
    wc, _, _ = expr.timbr_weights(M, c["g2s"][P_], c["de"])
    e1 = equiv.e1_lp(cf, M, wc, n=8 if cfg.quick else 40, seed=bench.seed_for(cfg.seed, "equiv"))
    e1.insert(0, "cohort", ck)
    e1.to_csv(os.path.join(T, "Q1_equivalence_lp_formulation.csv"), index=False)
    e2.to_csv(os.path.join(T, "Q2_equivalence_rule_logic.csv"), index=False)
    LOG.info("equivalence E1 (timbr.m formulation): %d metabolites, max relative difference %.2e", len(e1), np.nanmax(e1["relative_difference"]) if len(e1) else np.nan)
    if len(e2):
        d = e2[e2["handled_as_designed_by_original"]]
        LOG.info("equivalence E2 (rule logic): identical for %.4f of reactions whose rules the original handles as designed",
                 float((d["identical_(|diff|<1e-9)"] * d["reactions"]).sum() / max(d["reactions"].sum(), 1)))
    return {"lp": e1, "rules": e2}


# ============================================================================ stage: secretion vs tissue pool
def _pool_job(ck, prot, cf, relax, wc, wd, rxns):
    return ck, prot, pool.worker_pool(cf, prot, relax, wc, wd, rxns)


def run_pool(ctx):
    cfg, T = ctx["cfg"], ctx["tables"]
    P_ = cfg.primary
    M = ctx["M"][P_]
    cf = os.path.join(ctx["work"], "models", P_ + ".pkl")
    jobs, use = [], {}
    for ck, c in ctx["cohorts"].items():
        g2s = c["g2s"][P_]
        wa = expr.ac_weights(M, g2s, c["de"]["mean_control"].to_dict(), c["de"]["mean_case"].to_dict(), "linear")[:2]
        wb = expr.timbr_weights(M, g2s, c["de"])[:2]
        for prot, (wc, wd) in (("ac", wa), ("blais", wb)):
            mp = c["map"][P_]
            mp = mp[mp["rxn"].isin(list(ctx["maxsec"][P_][prot]))].drop_duplicates("rxn")
            if len(mp) < 10:
                continue
            use[(ck, prot)] = mp
            for ch in chunks(list(mp["rxn"].astype(int)), cfg.n_jobs, 2, 10):
                jobs.append(delayed(_pool_job)(ck, prot, cf, ctx["relax"][P_][prot], wc, wd, ch))
    res = {}
    for ck, prot, rows in prun(jobs, cfg.n_jobs, "consumption LPs (secretion vs tissue pool)"):
        res.setdefault((ck, prot), []).extend(rows)
    per, conc = [], []
    rng = np.random.default_rng(bench.seed_for(cfg.seed, "pool"))
    for (ck, prot), mp in use.items():
        c = ctx["cohorts"][ck]
        t = pd.DataFrame(res.get((ck, prot), []))
        if not len(t):
            continue
        meth = "TIMBR-AC" if prot == "ac" else "TIMBR"
        sc = c["scores"][P_].set_index("rxn")
        t = t.merge(mp[["rxn", "measured_name"]], on="rxn", how="left")
        t["production"] = sc[meth].reindex(t["rxn"]).values
        t["consumption"] = t["consumption_score"]
        t["net_pool"] = t["production"] - t["consumption"]
        t["measured_rank_biserial"] = c["ref"].set_index("measured_name").loc[t["measured_name"], "rank_biserial"].values
        t.insert(0, "method", meth)
        t.insert(0, "cohort", ck)
        per.append(t)
        ok = t[["production", "consumption", "net_pool", "measured_rank_biserial"]].notna().all(axis=1)
        ev = pool.evaluate(t[ok], t.loc[ok, "measured_rank_biserial"].values, rng, min(cfg.n_perm, 5000))
        for k, (rho, p, n) in ev.items():
            conc.append({"cohort": ck, "family": ctx["family"].get(ck, ck), "method": meth, "score": k, "n": n, "rho": rho, "p": p})
    per = pd.concat(per) if per else pd.DataFrame()
    conc = pd.DataFrame(conc)
    meta = []
    if len(conc):
        for (meth, k), g in conc.groupby(["method", "score"]):
            r = groups._pool(g.rename(columns={"rho": "rho_signed"}), "rho_signed")
            if r.get("k"):
                meta.append({"method": meth, "score": k, "k": r["k"], "rho_pooled": r.get("rho_pooled"), "ci_lo": r.get("ci_lo"),
                             "ci_hi": r.get("ci_hi"), "p": r.get("p")})
    meta = pd.DataFrame(meta)
    per.to_csv(os.path.join(T, "X1_pool_per_metabolite.csv"), index=False)
    conc.to_csv(os.path.join(T, "X1_pool_concordance.csv"), index=False)
    meta.to_csv(os.path.join(T, "X1_pool_meta.csv"), index=False)
    for _, r in meta.iterrows():
        LOG.info("secretion vs pool %s %s: pooled rho %.3f (p %.3g)", r["method"], r["score"], r["rho_pooled"], r["p"])
    return {"per_metabolite": per, "concordance": conc, "meta": meta}


def run_classes(ctx, R):
    cfg, T = ctx["cfg"], ctx["tables"]
    P_ = cfg.primary
    cls = pool.classes_of(ctx.get("refmet"))
    if not cls:
        LOG.warning("metabolite classes: no RefMet classes available")
        return {}
    rows = []
    allm = []
    for ck, c in ctx["cohorts"].items():
        mp = c["map"][P_]
        sc = c["scores"][P_].set_index("rxn")
        rb = c["ref"].set_index("measured_name")["rank_biserial"]
        for _, r in mp.iterrows():
            d = {"cohort": ck, "measured_name": r["measured_name"], "class": cls.get(r["measured_name"], "unclassified"),
                 "rank_biserial": float(rb[r["measured_name"]])}
            for m in LP_METHODS + ["NEIGHBOUR"]:
                if m in sc.columns:
                    d[m] = float(sc.at[int(r["rxn"]), m]) if int(r["rxn"]) in sc.index else np.nan
            allm.append(d)
    A = pd.DataFrame(allm)
    pm = (R.get("paired") or {}).get("ceiling_per_metabolite")
    for k, g in A.groupby("class"):
        if len(g) < 20:
            continue
        row = {"class": k, "metabolite_cohort_pairs": len(g), "cohorts": g["cohort"].nunique()}
        for m in LP_METHODS + ["NEIGHBOUR"]:
            if m in g.columns:
                ok = g[[m, "rank_biserial"]].notna().all(axis=1)
                row["rho_" + m] = bench.spearman(g.loc[ok, m].values, g.loc[ok, "rank_biserial"].values)[0] if ok.sum() >= 10 else np.nan
        if pm is not None and len(pm):
            q = pm[pm["metabolite"].map(lambda x: cls.get(x, "unclassified")) == k]
            row["supervised_ceiling_median_oof_rho"] = float(q["oof_rho"].median()) if len(q) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(T, "X2_metabolite_classes.csv"), index=False)
    return {"classes": out}


# ============================================================================ stage: perturbation and K-curves (10-fold CV)
def _fold_job(ck, f, cf, rac, rbl, g2s, Xg, y, tr, tac, tbl):
    return ck, f, perturb.worker_fold_scores(cf, rac, rbl, g2s, Xg, y, tr, tac, tbl)


def _perturb_job(ck, X, y, mcols, fl, fs, rbt, seed, n_null):
    tabs = []
    for K in (10, 20):
        if len(mcols) >= K:
            t = perturb.perturbation(X, y, mcols, fl, fs, rbt, K, seed + K, n_null=n_null)
            t.insert(0, "K", K)
            tabs.append(t)
    return ck, (pd.concat(tabs) if tabs else pd.DataFrame()), perturb.kcurve(X, y, mcols, fl, fs, seed, n_null=n_null)


def run_perturb(ctx):
    cfg, T = ctx["cfg"], ctx["tables"]
    P_ = cfg.primary
    cf = os.path.join(ctx["work"], "models", P_ + ".pkl")
    ms_ac, ms_bl = ctx["maxsec"][P_]["ac"], ctx["maxsec"][P_]["blais"]
    jobs, setup = [], {}
    for ck, c in ctx["cohorts"].items():
        if not (len(c["yg"]) == len(c["ym"]) and np.array_equal(c["yg"], c["ym"])):
            LOG.warning("perturbation skipped for %s: tables are not paired by individual", ck)
            continue
        ref = c["ref"]
        usable = list(ref.loc[ref["usable"], "measured_name"])
        pos = dict((m, i) for i, m in enumerate(usable))
        mp = c["map"][P_].drop_duplicates("rxn")
        mp = mp[mp["measured_name"].isin(pos) & (mp["rxn"].isin(list(ms_ac)) | mp["rxn"].isin(list(ms_bl)))]
        if len(mp) < 12:
            continue
        mcols = [(pos[m], int(r)) for m, r in zip(mp["measured_name"], mp["rxn"])]
        y = c["ym"].astype(int)
        fl = perturb.folds(y, bench.seed_for(cfg.seed, "folds", ck))
        g2s = c["g2s"][P_]
        Xg = c["Xg"][sorted(set(g2s.values()) & set(c["Xg"].columns))]
        tac = [(int(r), ms_ac[int(r)]) for r in mp["rxn"] if int(r) in ms_ac]
        tbl = [(int(r), ms_bl[int(r)]) for r in mp["rxn"] if int(r) in ms_bl]
        X = c["Xl"][usable].values.astype(float)
        setup[ck] = (X, y, mcols, fl)
        for f, (tr, te) in enumerate(fl):
            jobs.append(delayed(_fold_job)(ck, f, cf, ctx["relax"][P_]["ac"], ctx["relax"][P_]["blais"], g2s, Xg, y, tr, tac, tbl))
    LOG.info("fold-specific scores: %d cohort x fold jobs", len(jobs))
    fs = {}
    for ck, f, sc in prun(jobs, cfg.n_jobs, "fold-specific scores (training individuals only)"):
        fs.setdefault(ck, {})[f] = sc
    pj = []
    for ck, (X, y, mcols, fl) in setup.items():
        rbt = [bench.rank_biserial(X[tr], y[tr].astype(bool)) for tr, te in fl]
        pj.append(delayed(_perturb_job)(ck, X, y, mcols, fl, fs[ck], rbt, bench.seed_for(cfg.seed, "perturb", ck), 20 if cfg.quick else 100))
    per, summ, kc = [], [], []
    for ck, t, k in prun(pj, cfg.n_jobs, "perturbation and K-curves"):
        if len(t):
            t.insert(0, "cohort", ck)
            per.append(t)
            for K, g in t.groupby("K"):
                sm = perturb.summarise_perturbation(g, ck)
                sm.insert(1, "K", K)
                summ.append(sm)
        k.insert(0, "cohort", ck)
        kc.append(k)
    out = {"per_sample": pd.concat(per) if per else pd.DataFrame(), "summary": pd.concat(summ) if summ else pd.DataFrame(),
           "kcurve": pd.concat(kc) if kc else pd.DataFrame()}
    out["per_sample"].to_csv(os.path.join(T, "K1_perturbation_per_individual.csv.gz"), index=False, compression="gzip")
    out["summary"].to_csv(os.path.join(T, "K1_perturbation_summary.csv"), index=False)
    out["kcurve"].to_csv(os.path.join(T, "K2_classification_k_curve.csv"), index=False)
    if len(out["summary"]):
        s_ = out["summary"]
        g = s_[s_.K == (20 if (s_.K == 20).any() else s_.K.max())].groupby(["method", "shifted_group"])[["mean_shift_towards_target_algorithm", "mean_shift_null_direction",
                                                                   "mean_shift_oracle"]].median()
        LOG.info("perturbation (K=20, median over cohorts and classifiers):\n%s", g.round(4).to_string())
    return out


# ============================================================================ stage: verification
def run_verification(ctx):
    """V1 analytic toy network; V2 antisymmetry and V3 planted-signal recovery on the primary model."""
    cfg, W = ctx["cfg"], ctx["work"]
    rows = verify.v1_toy()
    name = cfg.primary
    cf = os.path.join(W, "models", name + ".pkl")
    ck = max(sorted(ctx["cohorts"]), key=lambda k: len(ctx["cohorts"][k]["g2s"][name]))
    c = ctx["cohorts"][ck]
    M = ctx["M"][name]
    try:
        wa = np.load(os.path.join(W, "weights", "%s__%s__obs__ac.npz" % (ck, name)))
        wb = np.load(os.path.join(W, "weights", "%s__%s__obs__blais.npz" % (ck, name)))
        rows += verify.v2_antisymmetry(cf, M, ctx["relax"][name], wa["wc"], wa["wd"], wb["wc"], wb["wd"], ctx["maxsec"][name],
                                       n=6 if cfg.quick else 15, seed=bench.seed_for(cfg.seed, "v2"))
    except Exception as e:
        LOG.error("V2 failed: %s", e)
        rows.append({"test": "V2 antisymmetry", "expected": "", "observed": "error: %s" % e, "pass": False})
    try:
        rows += verify.v3_planted(cf, M, ctx["relax"][name], c["g2s"][name], ctx["maxsec"][name],
                                  n_targets=6 if cfg.quick else 25, seed=bench.seed_for(cfg.seed, "v3"))
    except Exception as e:
        LOG.error("V3 failed: %s\n%s", e, traceback.format_exc())
        rows.append({"test": "V3 planted signal", "expected": "", "observed": "error: %s" % e, "pass": False})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ctx["tables"], "S5_verification.csv"), index=False)
    for r in rows:
        LOG.info("verification | %s | %s | %s", r["test"], {True: "PASS", False: "FAIL", None: "info"}.get(r["pass"], r["pass"]), r["observed"])
    return out


# ============================================================================ stage: information flow
def run_information(ctx):
    cfg, W = ctx["cfg"], ctx["work"]
    rows, spec = [], []
    methods = LP_METHODS + NET_METHODS
    for name, _ in ctx["models"]:
        M = ctx["M"][name]
        for ck, c in ctx["cohorts"].items():
            g2s = c["g2s"][name]
            wc, wd = expr.ac_weights(M, g2s, c["de"]["mean_control"].to_dict(), c["de"]["mean_case"].to_dict(), "linear")[:2]
            uf = os.path.join(W, "scores", "%s__%s__usage_ac.npz" % (ck, name))
            usage = dict(np.load(uf)) if os.path.isfile(uf) else None
            ref = c["ref"].set_index("measured_name")
            mp = c["map"][name]
            ra = ref.loc[mp["measured_name"], "rank_biserial"].values if len(mp) else np.array([])
            rows += infoflow.flow_rows(ck, name, c["de"], g2s, M, wc, wd, usage, c["scores"][name], ra, methods)
        spec += infoflow.disease_specificity(ctx["cohorts"], ctx["family"], name, methods)
    a, b = pd.DataFrame(rows), pd.DataFrame(spec)
    a.to_csv(os.path.join(ctx["tables"], "S6_information_flow.csv"), index=False)
    b.to_csv(os.path.join(ctx["tables"], "S6_disease_specificity.csv"), index=False)
    if len(b):
        LOG.info("disease specificity (median Spearman of scores between different diseases): %s", "; ".join(
            "%s %.2f" % (m, v) for m, v in b.groupby("method")["spearman_scores"].median().items()))
    return {"flow": a, "specificity": b}


# ============================================================================ stage: benchmark
def _conc_job(args):
    (ck, name, method, variant, s, rb, q, V, y, signed, n_perm, n_boot, seed) = args
    rng = np.random.default_rng(seed)
    row = {"cohort": ck, "model": name, "method": method, "variant": variant}
    row.update(bench.concordance(s, rb, q, V, y, signed, n_perm, n_boot, rng))
    return row


def run_benchmark(ctx):
    cfg, cohorts, models = ctx["cfg"], ctx["cohorts"], ctx["models"]
    T = ctx["tables"]
    R = {}
    jobs, null_rows, points, rel_rows, audit, cover = [], [], [], [], [], []
    for ck, c in cohorts.items():
        ref = c["ref"].set_index("measured_name")
        y = c["ym"]
        for name, _ in models:
            mp, sc = c["map"][name], c["scores"][name].set_index("rxn")
            mp = mp[mp["rxn"].isin(sc.index)]
            cover.append({"cohort": ck, "model": name, "measured_usable": int(c["ref"]["usable"].sum()), "mapped_and_producible": len(mp),
                          "tier1_exact_name": int((mp.tier == 1).sum()), "tier2_identifier": int((mp.tier == 2).sum()),
                          "tier3_canonical_name": int((mp.tier == 3).sum()), "tier4_skeleton_plus": int((mp.tier == 4).sum())})
            if len(mp) < 10:
                LOG.warning("%s / %s: only %d mapped metabolites -> concordance skipped", ck, name, len(mp))
                continue
            rb = ref.loc[mp["measured_name"], "rank_biserial"].values
            q = ref.loc[mp["measured_name"], "q_mwu"].values
            V = c["Xr"][list(mp["measured_name"])].values
            if name == cfg.primary:
                for kind, ab in (("signed", False), ("absolute", True)):
                    r, sb = bench.split_half_reliability(V, y, cfg.n_split, np.random.default_rng(bench.seed_for(cfg.seed, "rel", ck, kind)), ab)
                    rel_rows.append({"cohort": ck, "model": name, "kind": kind, "split_half_rho": r, "reliability_full_sample": sb})
            methods = [m for m in LP_METHODS + NET_METHODS if m in sc.columns]
            extra = [m for m in sc.columns if m == "E-TIMBR(exchange-sum)"]
            refcols = [x for x in ("shap_logistic", "shap_forest", "rfe_logistic", "adjusted_t") if x in ref.columns]
            for m in methods + extra:
                s = sc[m].reindex(mp["rxn"]).values
                signed = SIGNED.get(m.replace("(exchange-sum)", ""), True)
                if m in methods:              # the same scores against the model-based references (no bootstrap)
                    for rc in refcols:
                        rv = ref.loc[mp["measured_name"], rc].values.astype(float)
                        if np.isfinite(rv).sum() >= 10:
                            jobs.append((ck, name, m, "ref:" + rc, s, rv, q, None, y, signed and rc in ("shap_logistic", "adjusted_t"),
                                         min(cfg.n_perm, 2000), 0, bench.seed_for(cfg.seed, "ref", ck, name, m, rc)))
                nb = cfg.n_boot if m in methods else min(cfg.n_boot, 200)
                jobs.append((ck, name, m, "primary", s, rb, q, V, y, signed, cfg.n_perm, nb, bench.seed_for(cfg.seed, "conc", ck, name, m)))
                if m in methods:
                    t13 = mp["high_confidence"].values.astype(bool)
                    if t13.sum() >= 10 and (~t13).any():
                        jobs.append((ck, name, m, "high_confidence_mapping", s[t13], rb[t13], q[t13], V[:, t13], y, signed, cfg.n_perm,
                                     min(cfg.n_boot, 200), bench.seed_for(cfg.seed, "conc13", ck, name, m)))
                    if m == "TIMBR":      # z-normalised production score as in Blais et al. 2017 (shifts the zero point)
                        full = sc[m].values
                        zs = (s - np.nanmean(full)) / np.nanstd(full, ddof=1)
                        jobs.append((ck, name, "TIMBR(z-normalised)", "primary", zs, rb, q, V, y, True, cfg.n_perm, min(cfg.n_boot, 200),
                                     bench.seed_for(cfg.seed, "concz", ck, name)))
                    if name == cfg.primary:
                        for a, b_, c2, e in zip(mp["measured_name"], mp["model_metabolite"], s, rb):
                            points.append({"cohort": ck, "method": m, "measured_name": a, "model_metabolite": b_, "score": c2, "rank_biserial": e})
                # negative control 1: scores computed for another disease (same model, same method)
                if m in LP_METHODS:
                    for other, co in cohorts.items():
                        if other == ck or ctx["family"][other] == ctx["family"][ck]:
                            continue
                        so = co["scores"][name].set_index("rxn")[m].reindex(mp["rxn"]).values
                        jobs.append((ck, name, m, "swap:" + other, so, rb, q, None, y, signed, min(cfg.n_perm, 1000), 0,
                                     bench.seed_for(cfg.seed, "swap", ck, other, name, m)))
            # negative control 2: scores recomputed after shuffling the transcriptome's case/control labels
            if name == cfg.primary:
                for k, pt in enumerate(c["perm"]):
                    pt = pt.set_index("rxn")
                    for m in LP_METHODS:
                        if m in pt.columns:
                            sp_ = pt[m].reindex(mp["rxn"]).values
                            null_rows.append({"cohort": ck, "method": m, "perm": k,
                                              "rho_signed": bench.spearman(sp_, rb)[0],
                                              "rho_abs": bench.spearman(np.abs(sp_), np.abs(rb))[0]})
            # audit / concentration on all producible metabolites
            full = c["scores"][name]
            for m in methods:
                v = full[m].values
                audit.append({"cohort": ck, "model": name, "method": m, "n_scored": int(np.isfinite(v).sum()),
                              "n_zero_score": int(np.sum(np.abs(v[np.isfinite(v)]) <= bench.ZERO_TOL)),
                              "frac_positive": float(np.mean(v[np.isfinite(v)] > 0)) if np.isfinite(v).any() else np.nan,
                              "median_abs": float(np.nanmedian(np.abs(v))), "max_abs": float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else np.nan,
                              "gini_abs": bench.gini(v), "normalised_entropy_abs": bench.norm_entropy(v)})
    pd.DataFrame(cover).to_csv(os.path.join(T, "B0_coverage.csv"), index=False)
    pd.DataFrame(audit).to_csv(os.path.join(T, "B0_score_audit.csv"), index=False)
    R["coverage"], R["audit"] = pd.DataFrame(cover), pd.DataFrame(audit)
    if not jobs:
        LOG.error("no concordance jobs - check the metabolite mapping")
        return R
    LOG.info("concordance: %d evaluations", len(jobs))
    rows = prun([delayed(_conc_job)(j) for j in jobs], cfg.n_jobs, "concordance tests")
    conc = pd.DataFrame(rows)
    conc["family"] = conc["cohort"].map(ctx["family"])
    prim = conc["variant"] == "primary"
    for col in ("p_signed", "p_abs", "p_direction"):
        if col in conc.columns:
            for name in conc["model"].unique():
                sel = prim & (conc["model"] == name) & conc["method"].isin(LP_METHODS + NET_METHODS)
                conc.loc[sel, col.replace("p_", "q_")] = expr.bh(conc.loc[sel, col].values)
    first = ["cohort", "family", "model", "method", "variant", "n", "rho_signed", "rho_signed_ci_lo", "rho_signed_ci_hi", "p_signed",
             "q_signed", "rho_abs", "rho_abs_ci_lo", "rho_abs_ci_hi", "p_abs", "q_abs"]
    first = [c for c in first if c in conc.columns]
    conc = conc[first + [c for c in conc.columns if c not in first]]
    conc[~conc["variant"].str.startswith("swap:")].to_csv(os.path.join(T, "B1_concordance.csv"), index=False)
    conc[conc["variant"].str.startswith("swap:")].to_csv(os.path.join(T, "B2_swap_control.csv"), index=False)
    R["conc"] = conc
    if points:
        R["points"] = pd.DataFrame(points)
        R["points"].to_csv(os.path.join(T, "B1_points_primary_model.csv"), index=False)
    if rel_rows:
        R["reliability"] = pd.DataFrame(rel_rows)
        R["reliability"].to_csv(os.path.join(T, "B0_reference_reliability.csv"), index=False)

    # ---- meta-analysis over independent cohort families
    def pooled(df, metric):
        g = df.dropna(subset=[metric]).groupby("family").agg(z=(metric, lambda x: float(np.mean(np.arctanh(np.clip(x, -0.999, 0.999))))),
                                                               n=("n", "mean"))
        if not len(g):
            return {"k": 0}
        return bench.meta_random(np.tanh(g["z"].values), g["n"].values)
    meta = []
    for (name, m, var), grp in conc[~conc["variant"].str.startswith("swap:")].groupby(["model", "method", "variant"]):
        for metric in ("rho_signed", "rho_abs"):
            if metric in grp.columns and grp[metric].notna().any():
                r = pooled(grp, metric)
                r.update({"model": name, "method": m, "variant": var, "metric": metric, "cohorts": int(grp[metric].notna().sum())})
                meta.append(r)
    meta = pd.DataFrame(meta)
    if len(meta):
        first = ["model", "method", "variant", "metric", "cohorts", "k", "rho_pooled", "ci_lo", "ci_hi", "p"]
        meta = meta[[c for c in first if c in meta.columns] + [c for c in meta.columns if c not in first]]
        meta.to_csv(os.path.join(T, "B3_meta_analysis.csv"), index=False)
    R["meta"] = meta
    # swap summary: own-disease vs other-disease scores
    sw = conc[conc["variant"].str.startswith("swap:")]
    if len(sw):
        own = conc[prim].set_index(["cohort", "model", "method"])
        rows = []
        for (ck, name, m), grp in sw.groupby(["cohort", "model", "method"]):
            if (ck, name, m) in own.index:
                o = own.loc[(ck, name, m)]
                rows.append({"cohort": ck, "family": ctx["family"][ck], "model": name, "method": m, "n_other_cohorts": len(grp),
                             "rho_signed_own": o.get("rho_signed", np.nan), "rho_signed_other_mean": grp["rho_signed"].mean() if "rho_signed" in grp else np.nan,
                             "rho_abs_own": o.get("rho_abs", np.nan), "rho_abs_other_mean": grp["rho_abs"].mean()})
        sws = pd.DataFrame(rows)
        if len(sws):
            agg = []
            for (name, m), grp in sws.groupby(["model", "method"]):
                for metric in ("rho_signed", "rho_abs"):
                    d = (grp[metric + "_own"] - grp[metric + "_other_mean"]).dropna()
                    if len(d) >= 3:
                        try:
                            pw = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                        except ValueError:
                            pw = np.nan
                        agg.append({"model": name, "method": m, "metric": metric, "cohorts": len(d), "mean_own": grp[metric + "_own"].mean(),
                                    "mean_other_disease": grp[metric + "_other_mean"].mean(), "mean_difference": d.mean(), "p_wilcoxon": pw})
            sws.to_csv(os.path.join(T, "B2_swap_control_by_cohort.csv"), index=False)
            if agg:
                R["swap"] = pd.DataFrame(agg)
                R["swap"].to_csv(os.path.join(T, "B2_swap_control_summary.csv"), index=False)
            else:
                R["swap"] = sws
    # label-permutation null
    if null_rows:
        nul = pd.DataFrame(null_rows)
        nul.to_csv(os.path.join(T, "B4_label_permutation_null_points.csv"), index=False)
        own = conc[prim & (conc["model"] == cfg.primary)].set_index(["cohort", "method"])
        rows = []
        for m in LP_METHODS:
            for metric in ("rho_signed", "rho_abs"):
                obs, nulls = [], {}
                for ck in nul["cohort"].unique():
                    if (ck, m) not in own.index or not np.isfinite(own.loc[(ck, m)].get(metric, np.nan)):
                        continue
                    x = nul[(nul.cohort == ck) & (nul.method == m)].set_index("perm")[metric]
                    o = own.loc[(ck, m), metric]
                    obs.append(np.arctanh(np.clip(o, -0.999, 0.999)))
                    for k, v in x.items():
                        if np.isfinite(v):
                            nulls.setdefault(k, []).append(np.arctanh(np.clip(v, -0.999, 0.999)))
                    rows.append({"level": "cohort", "cohort": ck, "method": m, "metric": metric, "observed": o, "null_mean": x.mean(),
                                 "null_sd": x.std(ddof=1) if len(x) > 1 else np.nan, "n_null": int(x.notna().sum()),
                                 "p_empirical_two_sided": (1.0 + np.sum(np.abs(x.dropna()) >= abs(o))) / (1.0 + x.notna().sum())})
                if obs and nulls:
                    nm = np.array([np.mean(v) for v in nulls.values() if len(v) == len(obs)])
                    o = float(np.mean(obs))
                    if len(nm):
                        rows.append({"level": "pooled_mean_fisher_z", "cohort": "ALL", "method": m, "metric": metric, "observed": o,
                                     "null_mean": float(nm.mean()), "null_sd": float(nm.std(ddof=1)) if len(nm) > 1 else np.nan,
                                     "n_null": len(nm), "p_empirical_two_sided": (1.0 + np.sum(np.abs(nm) >= abs(o))) / (1.0 + len(nm)),
                                     "z_vs_null": (o - nm.mean()) / nm.std(ddof=1) if len(nm) > 1 and nm.std(ddof=1) > 0 else np.nan})
        R["labelperm"] = pd.DataFrame(rows)
        R["labelperm"].to_csv(os.path.join(T, "B4_label_permutation_null_summary.csv"), index=False)
        R["labelperm_points"] = nul

    # ---- disease specificity (same model, different cohorts) and model agreement (same cohort, different models)
    inv = []
    for name, _ in models:
        for m in LP_METHODS + NET_METHODS:
            S = {}
            for ck, c in cohorts.items():
                sc = c["scores"][name]
                if m in sc.columns:
                    S[ck] = sc.set_index("rxn")[m]
            S = pd.DataFrame(S)
            for a, b in itertools.combinations(S.columns, 2):
                if ctx["family"][a] == ctx["family"][b]:
                    continue
                inv.append({"model": name, "method": m, "cohort_a": a, "cohort_b": b,
                            "spearman_signed": bench.spearman(S[a], S[b])[0], "spearman_abs": bench.spearman(S[a].abs(), S[b].abs())[0],
                            "n": int((S[a].notna() & S[b].notna()).sum())})
    inv = pd.DataFrame(inv)
    if len(inv):
        inv.to_csv(os.path.join(T, "B5_cross_disease_score_correlation.csv"), index=False)
        R["invariance"] = inv.groupby(["model", "method"]).agg(pairs=("n", "size"), median_spearman_signed=("spearman_signed", "median"),
                                                              median_spearman_abs=("spearman_abs", "median")).reset_index()
        R["invariance"].to_csv(os.path.join(T, "B5_cross_disease_summary.csv"), index=False)
    agr = []
    for ck, c in cohorts.items():
        for m in LP_METHODS + NET_METHODS:
            S = {}
            for name, _ in models:
                mp, sc = c["map"][name], c["scores"][name].set_index("rxn")
                if m in sc.columns and len(mp):
                    S[name] = pd.Series(sc[m].reindex(mp["rxn"]).values, index=mp["measured_name"].values)
            S = pd.DataFrame(S)
            for a, b in itertools.combinations(S.columns, 2):
                agr.append({"cohort": ck, "method": m, "model_a": a, "model_b": b, "spearman": bench.spearman(S[a], S[b])[0],
                            "n_common_measured_metabolites": int((S[a].notna() & S[b].notna()).sum())})
    agr = pd.DataFrame(agr)
    if len(agr):
        agr.to_csv(os.path.join(T, "B6_cross_model_agreement.csv"), index=False)
        R["agreement"] = agr.groupby(["method", "model_a", "model_b"]).agg(cohorts=("spearman", "count"), median_spearman=("spearman", "median")).reset_index()
        R["agreement"].to_csv(os.path.join(T, "B6_cross_model_agreement_summary.csv"), index=False)

    # ---- classification utility of prioritised metabolites (primary model)
    cls, cjobs, cmeta = [], [], []
    for ck, c in cohorts.items():
        name = cfg.primary
        if name not in c["map"]:
            continue
        mp, sc = c["map"][name], c["scores"][name].set_index("rxn")
        mp = mp[mp["rxn"].isin(sc.index)]
        if len(mp) < 3 * min(cfg.k_grid):
            continue
        Xu = c["Xl"][list(mp["measured_name"])]
        Xu = Xu.fillna(Xu.median()).values
        y = c["ym"]
        splits = bench.cv_splits(y, min(10, int(min(np.sum(y), np.sum(~np.asarray(y, bool))))), cfg.cv_repeats, bench.seed_for(cfg.seed, "cv", ck))
        P = Xu.shape[1]
        for k in cfg.k_grid:
            if k > P // 2:
                continue
            rng = np.random.default_rng(bench.seed_for(cfg.seed, "nullsets", ck, k))
            sets = [np.sort(rng.choice(P, k, replace=False)) for _ in range(cfg.n_null_sets)]
            for ch in chunks(sets, cfg.n_jobs, 1, 25):
                cjobs.append(delayed(bench.null_batch)(Xu, y, splits, ch))
                cmeta.append((ck, k))
            for m in LP_METHODS + NET_METHODS:
                if m not in sc.columns:
                    continue
                s = np.abs(sc[m].reindex(mp["rxn"]).values)
                s[~np.isfinite(s)] = -1
                top = np.sort(np.argsort(-s, kind="stable")[:k])
                cls.append({"cohort": ck, "k": k, "method": m, "universe": P, "auc": bench.cv_auc(Xu[:, top], y, splits)})
    if cjobs:
        res = prun(cjobs, cfg.n_jobs, "classification null sets")
        nul = {}
        for key, r in zip(cmeta, res):
            nul.setdefault(key, []).extend(r)
        for row in cls:
            v = np.array(nul[(row["cohort"], row["k"])])
            row.update({"null_mean": float(v.mean()), "null_q05": float(np.percentile(v, 5)), "null_q95": float(np.percentile(v, 95)),
                        "percentile_in_null": float(np.mean(v <= row["auc"]) * 100), "p_greater": (1.0 + np.sum(v >= row["auc"] - 1e-12)) / (1.0 + len(v))})
        R["classification"] = pd.DataFrame(cls)
        R["classification"].to_csv(os.path.join(T, "B7_classification_utility.csv"), index=False)
        R["classification_null"] = pd.DataFrame([{"cohort": k[0], "k": k[1], "auc": a} for k, v in nul.items() for a in v])
        R["classification_null"].to_csv(os.path.join(T, "B7_classification_null.csv"), index=False)
    return R


# ============================================================================ stage: disease groups and cohort pairs
def run_groups(ctx, R):
    cfg, T = ctx["cfg"], ctx["tables"]
    cohorts = ctx["cohorts"]
    grp, gt = groups.assign_groups(cohorts, cfg.datasets, cfg.groups)
    gt["family_shared_controls"] = gt["cohort"].map(ctx["family"])
    gt.to_csv(os.path.join(T, "S2_disease_groups.csv"), index=False)
    LOG.info("disease groups: %s", "; ".join("%s=%s" % (k, v) for k, v in sorted(grp.items())))
    if any(v == "other" for v in grp.values()):
        LOG.warning("cohorts without a disease group (set them with datasets/disease_groups.csv or --groups): %s",
                    ", ".join(k for k, v in grp.items() if v == "other"))
    out = {"groups": gt}
    conc = R.get("conc")
    if conc is not None and len(conc):
        gm, gtest = groups.group_meta(conc, grp)
        gm.to_csv(os.path.join(T, "G1_group_meta_analysis.csv"), index=False)
        gtest.to_csv(os.path.join(T, "G1_group_difference_tests.csv"), index=False)
        out["meta"], out["tests"] = gm, gtest
    methods = LP_METHODS + NET_METHODS
    jobs = []
    for A, B in itertools.permutations(sorted(cohorts), 2):
        for name, _ in ctx["models"]:
            jobs.append(delayed(groups.pair_job)(
                A, B, cohorts[A], cohorts[B], name, methods, SIGNED, cfg.primary, cfg.k_grid,
                min(cfg.n_perm, 5000), cfg.n_null_sets if grp[A] == grp[B] else min(cfg.n_null_sets, 200),
                10 if cfg.quick else 50, cfg.cv_repeats, bench.seed_for(cfg.seed, "pair", A, B, name), grp[A], grp[B]))
    LOG.info("cohort pairs: %d ordered pairs x %d models", len(jobs) // max(len(ctx["models"]), 1), len(ctx["models"]))
    res = prun(jobs, cfg.n_jobs, "cohort pairs")
    pairs = pd.DataFrame([r for a, _ in res for r in a])
    cls = pd.DataFrame([r for _, b in res for r in b])
    if len(pairs):
        pairs.to_csv(os.path.join(T, "G2_pairwise_transfer.csv"), index=False)
        tt = groups.transfer_group_test(pairs, grp, seed=bench.seed_for(cfg.seed, "grouptest"))
        tt.to_csv(os.path.join(T, "G3_within_vs_cross_group_transfer.csv"), index=False)
        out["pairs"], out["transfer_test"] = pairs, tt
        neuro = pairs[(pairs["group_A"] == "neurological") & (pairs["group_B"] == "neurological")]
        if len(neuro):
            neuro.to_csv(os.path.join(T, "G4_neurological_pairs.csv"), index=False)
            out["neuro_pairs"] = neuro
    if len(cls):
        cls.to_csv(os.path.join(T, "G5_marker_transfer_classification.csv"), index=False)
        out["classification"] = cls
    return out


# ============================================================================ main
def make_zip(ctx):
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    z = os.path.join(ctx["project"], "gembench_results_%s%s.zip" % (stamp, "_QUICK" if ctx["cfg"].quick else ""))
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(ctx["out"]):
            for f in files:
                full = os.path.join(root, f)
                zf.write(full, os.path.join("gembench_results", os.path.relpath(full, ctx["out"])))
        jid = os.environ.get("SLURM_JOB_ID", "")
        for f in sorted(os.listdir(ctx["project"])):
            if jid and f.startswith("slurm-gembench-%s" % jid):
                zf.write(os.path.join(ctx["project"], f), os.path.join("gembench_results", "logs", f))
    return z


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="data/datasets")
    ap.add_argument("--external", default="resources")
    ap.add_argument("--work", default="work")
    ap.add_argument("--out", default="results")
    ap.add_argument("--project", default=".")
    ap.add_argument("--models", default="", help="comma-separated subset of model names")
    ap.add_argument("--cohorts", default="", help="comma-separated subset of cohort names")
    ap.add_argument("--arm", default="all", choices=["all", "transcriptome", "proteome"],
                    help="transcriptome: data sets without the _prot suffix; proteome: data sets with the _prot suffix")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--skip", default="", help="comma-separated stages to skip, e.g. paired,flow,groups")
    ap.add_argument("--primary", default="HumanGEM-1.11.0")
    ap.add_argument("--n-jobs", type=int, default=0)
    ap.add_argument("--n-label-perm", type=int, default=-1)
    ap.add_argument("--max-mets", type=int, default=0, help="testing only: limit the number of exchange metabolites per model")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--groups", default="", help="disease groups, e.g. 'AD=neurological,MCI=neurological' (overrides the name rules)")
    a = ap.parse_args(argv)
    a.n_jobs = detect_jobs(a.n_jobs)
    out, work = os.path.abspath(a.out), os.path.abspath(a.work)
    for d in ("", "tables", os.path.join("tables", "scores"), "figures", "logs"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    for d in ("models", "maxsec", "scores", "weights"):
        os.makedirs(os.path.join(work, d), exist_ok=True)
    setup_logging(out)
    cfg = Cfg(a)
    LOG.info("gembench %s | cores %d | quick %s | label permutations %d | primary model %s", __version__, cfg.n_jobs, cfg.quick,
             cfg.n_label_perm, cfg.primary)
    t0 = time.time()
    ext = os.path.abspath(a.external)
    cohorts = discover_cohorts(os.path.abspath(a.datasets))
    if a.arm != "all":
        cohorts = dict((k, v) for k, v in cohorts.items() if k.lower().endswith("_prot") == (a.arm == "proteome"))
    if a.cohorts:
        want = set(s.strip().lower() for s in a.cohorts.split(","))
        cohorts = dict((k, v) for k, v in cohorts.items() if k.lower() in want)
    models = discover_models(ext, set(s.strip() for s in a.models.split(",") if s.strip()))
    LOG.info("cohorts (%d): %s", len(cohorts), ", ".join(cohorts))
    LOG.info("models (%d): %s", len(models), ", ".join(n for n, _ in models))
    if not cohorts:
        raise SystemExit("No cohorts found: expected metabData_<name>.csv and geneData_<name>.csv below %s" % a.datasets)
    if not models:
        raise SystemExit("No model files found in %s/models (see scripts/run_benchmark.sh output for the expected file names)" % ext)
    if cfg.primary not in [n for n, _ in models]:
        cfg.primary = models[0][0]
        LOG.warning("primary model not available -> using %s", cfg.primary)
    genes_tsv = os.path.join(ext, "models", "genes.tsv")
    if any(p.lower().endswith(".yml") for _, p in models) and not os.path.isfile(genes_tsv):
        raise SystemExit("resources/models/genes.tsv (Human-GEM gene annotation) is required for the Human-GEM models")
    if a.check_only:
        for ck, c in cohorts.items():
            for k in ("metabolomics", "transcriptomics"):
                X, y, info = expr.load_table(c[k])
                LOG.info("  %s %s: %d cases, %d controls, %d features", ck, k, info["n_case"], info["n_control"], X.shape[1])
        for name, path in models:
            M = load_model(name, path)
            med, miss = lp.medium_exchanges(M)
            LOG.info("  model %s: %d reactions, %d exchange reactions, medium %d/47 %s", name, len(M.rxn_ids), int(M.is_exchange.sum()),
                     len(med), ("(missing: %s)" % ", ".join(miss)) if miss else "")
        import highspy  # noqa: F401
        LOG.info("input check passed")
        return 0
    latest = None
    for name, path in models[::-1]:
        if path.lower().endswith(".yml") and "2.1" in name:
            latest = load_model(name, path)
            break
    if latest is None:
        for name, path in models:
            if path.lower().endswith(".yml"):
                latest = load_model(name, path)
    rm = refmet.load_cache(os.path.join(ext, "refmet_cache.json"))
    if not rm:
        LOG.warning("resources/refmet_cache.json missing: RefMet standardisation and identifier matching are OFF "
                    "(run scripts/run_benchmark.sh on a node with internet access to create it)")
    hgnc = metmap.hgnc_table(os.path.join(ext, "hgnc_complete_set.txt"))
    LOG.info("resources: RefMet entries %d (standardised %d); HGNC table %s", len(rm),
             sum(1 for v in rm.values() if v.get("status") == "ok"), "yes" if hgnc is not None else "NO (current symbols only)")
    ctx = {"cfg": cfg, "project": os.path.abspath(a.project), "out": out, "work": work, "tables": os.path.join(out, "tables"),
           "figures": os.path.join(out, "figures"), "cohorts": cohorts, "models": models, "M": {}, "sym": {}, "species": {},
           "relax": {}, "maxsec": {}, "refmet": rm, "hgnc": hgnc, "genes_tsv": genes_tsv, "family": {}, "ginfo": {}, "midx": {},
           "genes_tsvs": [genes_tsv] + sorted(glob.glob(os.path.join(ext, "models", "genes_v*.tsv")), reverse=True),
           "hg_mets": os.path.join(ext, "models", "metabolites.tsv"), "recon3d_json": os.path.join(ext, "models", "Recon3D.json")}
    vrows, bad = verify_models(models)
    pd.DataFrame(vrows).to_csv(os.path.join(out, "tables", "S1_model_files.csv"), index=False)
    if bad:
        for b in bad:
            LOG.error("model %s: %s (file %s, %s reactions/metabolites, expected %s)", b["model"], b["status"], b["file"],
                      "%s/%s" % (b.get("reactions"), b.get("metabolites")), b.get("expected"))
        raise SystemExit("Model file check failed. Delete the files listed above from resources/models/ and run "
                         "'bash scripts/download_resources.sh' again on a machine with internet access, or download them by hand from "
                         "the sources in results/tables/S1_model_files.csv.")
    LOG.info("model files verified: %s", ", ".join("%s %s/%s" % (r["model"], r["reactions"], r["metabolites"]) for r in vrows))
    with open(os.path.join(out, "logs", "environment.txt"), "w") as fh:
        fh.write("gembench %s\npython %s\nplatform %s\n" % (__version__, sys.version.replace("\n", " "), platform.platform()))
        for mod in ("numpy", "pandas", "scipy", "sklearn", "matplotlib", "joblib", "highspy"):
            try:
                fh.write("%s %s\n" % (mod, getattr(__import__(mod), "__version__", "?")))
            except Exception as e:
                fh.write("%s MISSING %s\n" % (mod, e))
        fh.write(json.dumps({k: v for k, v in cfg.__dict__.items()}, default=str) + "\n")
    status, R = {}, {}
    skip = set(x.strip() for x in a.skip.split(",") if x.strip())
    for key, fn in (("scores", run_scores), ("equivalence", run_equivalence), ("pool", run_pool), ("paired", run_paired),
                    ("classes", run_classes), ("perturb", run_perturb), ("flow", run_flow), ("verification", run_verification), ("information", run_information),
                    ("degeneracy", run_degeneracy), ("benchmark", run_benchmark), ("groups", run_groups)):
        t = time.time()
        LOG.info("=== stage: %s", key)
        try:
            if key in skip:
                status[key] = "skipped"
                LOG.info("stage %s skipped (--skip)", key)
                continue
            r = fn(ctx, R) if key in ("groups", "classes") else fn(ctx)
            if key == "benchmark":
                R.update(r or {})
            elif key in ("degeneracy", "verification", "information", "groups", "paired", "flow", "equivalence", "pool", "classes", "perturb"):
                R[key] = r
            status[key] = "ok (%.1f min)" % ((time.time() - t) / 60.0)
        except Exception as e:
            status[key] = "FAILED: %s" % e
            LOG.error("%s failed: %s\n%s", key, e, traceback.format_exc())
            if key == "scores":
                break
    try:
        from . import figs, report
        figs.make_all(ctx, R)
        report.write(ctx, R, status, time.time() - t0)
    except Exception as e:
        LOG.error("figures/report failed: %s\n%s", e, traceback.format_exc())
    for h in LOG.handlers:
        h.flush()
    z = make_zip(ctx) if not a.no_zip else "(not created, --no-zip)"
    LOG.info("stage status: %s", status)
    LOG.info("DONE in %.1f min. Results archive: %s", (time.time() - t0) / 60.0, z)
    return 1 if any(str(v).startswith("FAILED") for v in status.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
