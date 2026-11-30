"""Builds the analysis-ready data folder from the processed AMP-AD cohorts (neurological) and the CAMP cancer tables.

Neurological comparisons (case vs Control of the same cohort; individuals matched by sample_id, which is shared by
all omics of one donor):
  ROSMAP (DLPFC):      AD, MCI                       Mayo (MayoRNASeq):  AD, PSP, PA
For every comparison two paired data sets are written:
  <cohort>_<case>        transcriptome + metabolome of the same individuals
  <cohort>_<case>_prot   proteome + metabolome of the same individuals
plus covariates_<name>.csv (age, sex, PMI, APOE e4 dosage, Braak, diagnosis) for adjusted analyses.
Banner (DLPFC proteome, AD vs Control, no metabolome) is written as an external transfer-only cohort.
Cohorts without a metabolome that can be paired with gene or protein data (DiCAD, ACOM, FreshMicro, MCSA) are not used;
the reason is written to the report.
Gene/protein features are mapped to HGNC symbols: UniProt accessions and entry names through the UniProt table
(resources/uniprot_human.tsv), with the HGNC table as fallback; Ensembl gene IDs through HGNC. Several features of one
gene are summed (linear expression) or averaged (log-scale data). Cancer cohorts are copied only when every row of the
gene table has the same label as the same row of the metabolite table."""
from __future__ import print_function
import os, re, sys, glob, json, argparse
import numpy as np
import pandas as pd

NEURO_PLAN = [("ROSMAP", "ROSMAP", ["AD", "MCI"], "Control"), ("MayoRNASeq", "Mayo", ["AD", "PSP", "PA"], "Control")]
TRANSFER_ONLY = [("Banner", "Banner", ["AD"], "Control", "proteomics")]
CANCER = ["breast", "ccRCC3", "ccRCC4", "coad", "pdac", "prostat"]
EXCLUDED = {"DiCAD": "blood metabolome of a diabetes study; no transcriptome, and its proteome shares no sample with the metabolome",
            "ACOM": "iPSC-derived cerebral organoids (n=20), transcriptome only, no metabolome",
            "FreshMicro": "FACS-sorted microglia, transcriptome and methylation only, no metabolome",
            "MCSA": "blood transcriptome of a population cohort (1 AD case), no metabolome"}
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def load_maps(uniprot_tsv, hgnc_txt):
    acc2sym, name2sym, ens2sym = {}, {}, {}
    if uniprot_tsv and os.path.isfile(uniprot_tsv):
        u = pd.read_csv(uniprot_tsv, sep="\t", dtype=str).fillna("")
        ca = [c for c in u.columns if c.lower() in ("entry", "accession")][0]
        cn = [c for c in u.columns if c.lower() in ("entry name", "id")][0]
        cg = [c for c in u.columns if "gene names (primary" in c.lower() or c.lower() == "gene_primary"][0]
        for a, n, g in zip(u[ca], u[cn], u[cg]):
            g = g.split(";")[0].strip()
            if g:
                acc2sym[a] = g
                name2sym[n.replace("_HUMAN", "")] = g
        say("UniProt table: %d accessions with a gene name" % len(acc2sym))
    else:
        say("WARNING: UniProt table missing (%s); only HGNC is used for UniProt accessions" % uniprot_tsv)
    h = pd.read_csv(hgnc_txt, sep="\t", dtype=str, low_memory=False).fillna("")
    h = h[h["status"].str.contains("Approved")]
    for s, us, e in zip(h["symbol"], h["uniprot_ids"], h["ensembl_gene_id"]):
        for a in [x for x in us.split("|") if x]:
            acc2sym.setdefault(a, s)
        if e:
            ens2sym[e] = s
    say("HGNC table: %d approved genes" % len(h))
    return acc2sym, name2sym, ens2sym


def to_symbol(f, maps):
    acc2sym, name2sym, ens2sym = maps
    f = str(f).strip()
    if f.startswith("ENSG"):
        return ens2sym.get(f.split(".")[0], "")
    base = f.split("-")[0] if re.match(r"^[A-Z0-9]{6,10}-\d+$", f) else f        # isoform suffix
    if base in acc2sym:
        return acc2sym[base]
    if f.replace("_HUMAN", "") in name2sym:
        return name2sym[f.replace("_HUMAN", "")]
    return ""


def gene_matrix(X, maps, what):
    """features -> HGNC symbols; returns (matrix samples x symbols, mapping summary)."""
    cols = list(X.columns)
    sym = [to_symbol(c, maps) for c in cols]
    V = X.apply(pd.to_numeric, errors="coerce")
    is_log = bool(np.nanmin(V.values) < 0)
    keep = [i for i, s in enumerate(sym) if s]
    V = V.iloc[:, keep]
    V.columns = [sym[i] for i in keep]
    if is_log:
        G = V.T.groupby(level=0).mean().T
    else:
        G = V.T.groupby(level=0).sum(min_count=1).T
    info = {"features": len(cols), "features_mapped": len(keep), "rate_mapped": round(len(keep) / float(max(len(cols), 1)), 3),
            "genes": G.shape[1], "aggregation": "mean (log-scale)" if is_log else "sum (linear)",
            "all_integer": bool(np.all(np.isclose(np.nan_to_num(V.values), np.round(np.nan_to_num(V.values)))))}
    say("  %s: %d features, %d mapped to %d HGNC genes (%.1f%%), duplicates %s%s" % (
        what, info["features"], info["features_mapped"], info["genes"], 100 * info["rate_mapped"], info["aggregation"],
        "; values are integers (counts)" if info["all_integer"] else ""))
    return G, info


def _col(m, name):
    """Column as plain Python strings, '' for missing (independent of the pandas version's string handling)."""
    if name not in m.columns:
        return pd.Series([""] * len(m), index=m.index, dtype=object)
    return m[name].map(lambda v: "" if pd.isna(v) else str(v).strip())


def _num(m, name):
    return pd.to_numeric(m[name], errors="coerce") if name in m.columns else pd.Series(np.nan, index=m.index)


def _apoe4(s):
    s = s.replace(".0", "")
    return float(s.count("4")) if re.match(r"^[234]{2}$", s) else np.nan


def covariates(m):
    out = pd.DataFrame(index=m.index)
    age = _col(m, "age")
    out["age"] = pd.to_numeric(age.map(lambda s: "90" if s.startswith("90_") or s == "90+" else s), errors="coerce")
    out["age_censored_90"] = age.map(lambda s: 1 if (s.startswith("90_") or s == "90+") else 0)
    out["sex_male"] = _col(m, "sex").map(lambda s: 1.0 if s.lower() == "male" else (0.0 if s.lower() == "female" else np.nan))
    out["pmi"] = _num(m, "pmi")
    out["apoe_e4"] = _col(m, "apoe_genotype").map(_apoe4)
    out["braak"] = _num(m, "braak")
    out["diagnosis"] = _col(m, "diagnosis")
    return out


def read_omic(d, om):
    f = os.path.join(d, "%s_processed.csv" % om)
    mf = os.path.join(d, "%s_metadata.csv" % om)
    if not (os.path.isfile(f) and os.path.isfile(mf)):
        return None, None
    x = pd.read_csv(f, low_memory=False)
    x = x.set_index(x.columns[0])
    x.index = x.index.astype(str)
    m = pd.read_csv(mf, low_memory=False)
    m = m.set_index(m.columns[0])
    m.index = m.index.astype(str)
    return x, m


def write_pair(out, name, G, M, cov, lab):
    """Writes geneData/metabData with identical row order and a 'Factors' column (healthy / c)."""
    fac = np.where(lab, "c", "healthy")
    g = G.copy()
    g.insert(0, "Factors", fac)
    mm = M.copy()
    mm.insert(0, "Factors", fac)
    g.to_csv(os.path.join(out, "geneData_%s.csv" % name), index=False)
    mm.to_csv(os.path.join(out, "metabData_%s.csv" % name), index=False)
    c = cov.copy()
    c.insert(0, "sample_id", G.index)
    c.to_csv(os.path.join(out, "covariates_%s.csv" % name), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neuro", default="data/processed_by_cohort")
    ap.add_argument("--datasets", default="data/cancer")
    ap.add_argument("--out", default="data/datasets")
    ap.add_argument("--uniprot", default="resources/uniprot_human.tsv")
    ap.add_argument("--hgnc", default="resources/hgnc_complete_set.txt")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    maps = load_maps(a.uniprot, a.hgnc)
    summary, groups = [], []
    say("\n=== neurological cohorts (paired by sample_id) ===")
    for folder, short, cases, ctrl in NEURO_PLAN:
        d = os.path.join(a.neuro, folder)
        T, Tm = read_omic(d, "transcriptomics")
        P, Pm = read_omic(d, "proteomics")
        Mt, Mm = read_omic(d, "metabolomics")
        if Mt is None:
            say("%s: no metabolome, skipped" % folder)
            continue
        say("\n%s" % folder)
        GT, it = gene_matrix(T, maps, "transcriptome") if T is not None else (None, None)
        GP, ip = gene_matrix(P, maps, "proteome") if P is not None else (None, None)
        for kind, G, info in (("", GT, it), ("_prot", GP, ip)):
            if G is None:
                continue
            ids = sorted(set(G.index) & set(Mt.index))
            for case in cases:
                dx = _col(Mm.loc[ids], "diagnosis")
                sel = [i for i in ids if dx[i] in (case, ctrl)]
                lab = np.array([dx[i] == case for i in sel])
                name = "%s_%s%s" % (short, case.replace("+", "plus"), kind)
                n1, n0 = int(lab.sum()), int((~lab).sum())
                row = {"dataset": name, "cohort": folder, "data": "proteome" if kind else "transcriptome", "case": case,
                       "n_case_paired": n1, "n_control_paired": n0, "genes": G.shape[1], "metabolites": Mt.shape[1],
                       "feature_mapping_rate": info["rate_mapped"]}
                if min(n1, n0) < 8:
                    row["written"] = "no (fewer than 8 paired samples in a group)"
                    say("  %-22s cases %3d controls %3d -> NOT written (too few)" % (name, n1, n0))
                else:
                    write_pair(a.out, name, G.loc[sel], Mt.loc[sel], covariates(Mm.loc[sel]), lab)
                    row["written"] = "yes"
                    groups.append((name, "neurological"))
                    say("  %-22s cases %3d controls %3d -> written" % (name, n1, n0))
                summary.append(row)
    say("\n=== transfer-only cohorts (no metabolome) ===")
    for folder, short, cases, ctrl, om in TRANSFER_ONLY:
        X, Xm = read_omic(os.path.join(a.neuro, folder), om)
        if X is None:
            continue
        G, info = gene_matrix(X, maps, om)
        for case in cases:
            dx = _col(Xm.loc[G.index], "diagnosis")
            sel = [i for i in G.index if dx[i] in (case, ctrl)]
            lab = np.array([dx[i] == case for i in sel])
            g = G.loc[sel].copy()
            g.insert(0, "Factors", np.where(lab, "c", "healthy"))
            os.makedirs(os.path.join(a.out, "transfer_only"), exist_ok=True)
            g.to_csv(os.path.join(a.out, "transfer_only", "geneData_%s_%s_prot.csv" % (short, case)), index=False)
            say("  %s_%s_prot: cases %d controls %d (expression only; used to predict another cohort's metabolome)"
                % (short, case, int(lab.sum()), int((~lab).sum())))
    say("\n=== not used ===")
    for k, v in EXCLUDED.items():
        say("  %-11s %s" % (k, v))
    say("\n=== cancer cohorts (row-wise pairing check) ===")
    for c in CANCER:
        mf = glob.glob(os.path.join(a.datasets, "**", "metabData_%s.csv" % c), recursive=True)
        gf = glob.glob(os.path.join(a.datasets, "**", "geneData_%s.csv" % c), recursive=True)
        if not mf or not gf:
            say("  %-8s files not found" % c)
            continue
        m = pd.read_csv(mf[0], low_memory=False)
        lg = pd.read_csv(gf[0], low_memory=False, usecols=["Factors"])["Factors"].astype(str).values
        ok = len(m) == len(lg) and (m["Factors"].astype(str).values == lg).all()
        say("  %-8s metab %d rows, gene %d rows, same label in every row: %s%s" % (
            c, len(m), len(lg), ok, "" if ok else "  -> NOT copied"))
        if ok:
            for f in (mf[0], gf[0]):
                dst = os.path.join(a.out, os.path.basename(f))
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(os.path.abspath(f), dst)
            groups.append((c, "cancer"))
            summary.append({"dataset": c, "cohort": c, "data": "transcriptome", "case": "tumour",
                            "n_case_paired": int((m["Factors"] != "healthy").sum()), "n_control_paired": int((m["Factors"] == "healthy").sum()),
                            "genes": np.nan, "metabolites": m.shape[1] - 1, "written": "yes (link)"})
    pd.DataFrame(groups, columns=["cohort", "group"]).to_csv(os.path.join(a.out, "disease_groups.csv"), index=False)
    pd.DataFrame(summary).to_csv(os.path.join(a.out, "prepare_summary.csv"), index=False)
    with open(os.path.join(a.out, "prepare_report.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
    say("\nwritten: %s/ (summary: prepare_summary.csv, report: prepare_report.txt)" % a.out)


if __name__ == "__main__":
    main()
