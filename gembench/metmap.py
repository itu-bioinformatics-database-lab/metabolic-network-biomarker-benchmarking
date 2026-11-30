"""Mapping of measured metabolites and genes onto the genome-scale models.

Metabolites. Every measured name is matched to a compartment-independent model species through independent routes:
  tier 1  exact name: the measured name, or its RefMet standard name, equals a model metabolite name
          (case, spacing and punctuation ignored; trailing '*' and bracketed abbreviations of the measured name ignored)
  tier 2  shared database identifier: an identifier of the RefMet entry (InChIKey connectivity + stereo layer, PubChem
          CID, HMDB, KEGG, ChEBI, LIPID MAPS) equals a cross-reference of the model metabolite
  tier 3  canonical name: equal after removing stereo prefixes and treating '-ic acid' and '-ate' as the same species
          (the convention of genome-scale models, which represent acids as their anions)
  tier 4  InChIKey skeleton only (first block: same connectivity, stereochemistry not confirmed)
A route counts only if it points to exactly one model species. A name is a CONFLICT (excluded) when tier-1 or tier-2
routes point to different species. Accepted for the primary analysis: tiers 1-3, and tier 4 when a second, different
evidence type agrees. High-confidence subset (sensitivity analysis): tiers 1-2. When several measured names reach the
same species, the one with the best evidence is kept and the others are excluded as duplicates. Unidentified features
(e.g. 'X - 12345') are excluded. Every decision is written to an audit table.

Genes. Model gene identifiers are converted to HGNC symbols (Human-GEM annotation; Entrez IDs of Recon3D genes; HGNC
complete set when available) and matched to the expression table by current symbol, then by a previous HGNC symbol,
then by an alias symbol; the last two only when exactly one gene claims that expression column."""
from __future__ import print_function
import os, re, json
import numpy as np
import pandas as pd

UNIDENTIFIED = re.compile(r"^\s*(x\s*-\s*\d+|unknown|unk\b|m/z|mz\s*\d|\d+(\.\d+)?_\d+(\.\d+)?$)", re.I)
STEREO = re.compile(r"^((\((\d+[a-z]?|[rsez]|\+|-|\+/-)(,\s*\d*[a-z]?)*\)|l|d|dl|cis|trans|alpha|beta)-)+", re.I)
ID_TYPES = ("inchikey", "pubchem", "hmdb", "kegg", "chebi", "lipidmaps")


def norm_name(s):
    s = str(s).lower().strip().rstrip("*").strip()
    return re.sub(r"[\s,'\"`_\-\.:;\[\]\(\)\{\}]+", "", s)


def strip_abbrev(s):
    """'S-adenosylmethionine (SAM)' -> 'S-adenosylmethionine'; keeps bracketed chemistry such as '(20:4n6)'."""
    s = str(s).strip().rstrip("*").strip()
    m = re.match(r"^(.*\S)\s+\(([^()]*)\)$", s)
    if m and re.match(r"^[A-Za-z0-9\-+/ ]{1,12}$", m.group(2)) and not re.search(r"\d+:\d+", m.group(2)):
        return m.group(1)
    return s


def canon(s):
    s = strip_abbrev(s).lower()
    s = STEREO.sub("", s)
    s = s.replace("ic acid", "ate")
    s = re.sub(r"\bacid\b", "", s)
    return norm_name(s)


def bigg_base(mid):
    return re.sub(r"_[a-z]$", "", str(mid))


def species_key(mid, name):
    mid = str(mid)
    if re.search(r"_[a-z]$", mid):
        return bigg_base(mid)
    if re.match(r"^(MAM|m)\d+[a-z]$", mid):
        return mid[:-1]
    return norm_name(name)


def _ids(kind, v):
    out = set()
    vals = v if isinstance(v, (list, tuple, set)) else [v]
    for vv in vals:
        for x in re.split(r"[;,|\s]+", str(vv if vv is not None else "")):
            x = x.strip()
            if not x or x.lower() in ("nan", "none", "-"):
                continue
            if kind == "hmdb":
                m = re.match(r"^hmdb0*(\d+)$", x, re.I)
                if m:
                    out.add("HMDB%07d" % int(m.group(1)))
            elif kind == "chebi":
                m = re.match(r"^(chebi:)?(\d+)$", x, re.I)
                if m:
                    out.add("CHEBI:%s" % m.group(2))
            elif kind == "kegg":
                if re.match(r"^[CDG]\d{5}$", x, re.I):
                    out.add(x.upper())
            elif kind == "pubchem":
                if re.match(r"^\d+$", x):
                    out.add(str(int(x)))
            elif kind == "inchikey":
                if re.match(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$", x):
                    out.add(x[:25])                   # connectivity + stereo; protonation state ignored
            elif kind == "lipidmaps":
                if re.match(r"^LM[A-Z]{2}\d{4,}", x, re.I):
                    out.add(x.upper())
    return out


class ModelIndex(object):
    """Compartment-independent species of one model with names and cross-references."""

    def __init__(self, M, model_path, hg_mets_tsv=None, recon3d_json=None):
        self.key = [species_key(m, n) for m, n in zip(M.met_ids, M.met_names)]
        self.species = {}
        for i, k in enumerate(self.key):
            d = self.species.setdefault(k, {"mets": [], "names": set(), "ids": {t: set() for t in ID_TYPES}})
            d["mets"].append(i)
            d["names"].add(str(M.met_names[i]))
        r3d = {}
        if recon3d_json and os.path.isfile(recon3d_json):
            with open(recon3d_json, "r", encoding="utf-8") as fh:
                for x in json.load(fh)["metabolites"]:
                    a = x.get("annotation") or {}
                    r3d[bigg_base(x["id"])] = {"inchikey": a.get("inchi_key"), "pubchem": a.get("pubchem.compound"),
                                               "hmdb": a.get("hmdb"), "kegg": a.get("kegg.compound"), "chebi": a.get("chebi"),
                                               "lipidmaps": a.get("lipidmaps")}

        def add(k, src):
            for t in ID_TYPES:
                self.species[k]["ids"][t] |= _ids(t, src.get(t))
        hg_ids = any(re.match(r"^(MAM|m)\d+$", k) for k in self.species)      # Human-GEM identifiers (also in tissue models)
        if str(model_path).lower().endswith(".json") and not hg_ids:
            for k in self.species:
                if k in r3d:
                    add(k, r3d[k])
        elif hg_mets_tsv and os.path.isfile(hg_mets_tsv):
            t = pd.read_csv(hg_mets_tsv, sep="\t", dtype=str).fillna("")
            for _, r in t.iterrows():
                keys = {r["metsNoComp"]}
                if r.get("metHMR2ID"):
                    keys.add(re.sub(r"[a-z]$", "", r["metHMR2ID"]))
                src = {"pubchem": r["metPubChemID"], "hmdb": r["metHMDBID"], "kegg": r["metKEGGID"],
                       "chebi": r["metChEBIID"], "lipidmaps": r["metLipidMapsID"]}
                for k in keys:
                    if k in self.species:
                        add(k, src)
                        for rid in set([r["metRecon3DID"], r["metBiGGID"]]):
                            if rid in r3d:             # InChIKey and further IDs through the Recon3D cross-reference
                                add(k, r3d[rid])
        self.by = {"name": {}, "canon": {}, "skeleton": {}}
        for t in ID_TYPES:
            self.by[t] = {}
        for k, d in self.species.items():
            for n in d["names"]:
                self.by["name"].setdefault(norm_name(n), set()).add(k)
                self.by["canon"].setdefault(canon(n), set()).add(k)
            for t in ID_TYPES:
                for x in d["ids"][t]:
                    self.by[t].setdefault(x, set()).add(k)
                    if t == "inchikey":
                        self.by["skeleton"].setdefault(x[:14], set()).add(k)
        self.n_with_ids = sum(1 for d in self.species.values() if any(d["ids"][t] for t in ID_TYPES))

    def exchange_of(self, M, exchange_rxns):
        out = {}
        for j in exchange_rxns:
            i = int(M.ex_met[j])
            if i >= 0:
                out.setdefault(self.key[i], int(j))
        return out


def _routes(name, rm, idx):
    """All routes for one measured name: list of (tier, evidence type, looked-up value, set of species)."""
    out = []
    cands = sorted({name, strip_abbrev(name)})
    rn = (rm or {}).get("refmet_name")
    for c in cands:
        out.append((1, "measured name", norm_name(c), idx.by["name"].get(norm_name(c), set())))
    if rn:
        out.append((1, "RefMet name", norm_name(rn), idx.by["name"].get(norm_name(rn), set())))
    for t, f in (("inchikey", "inchi_key"), ("pubchem", "pubchem_cid"), ("hmdb", "hmdb_id"), ("kegg", "kegg_id"),
                 ("chebi", "chebi_id"), ("lipidmaps", "lm_id")):
        for x in _ids(t, (rm or {}).get(f)):
            out.append((2, t, x, idx.by[t].get(x, set())))
    for c in cands + ([rn] if rn else []):
        out.append((3, "canonical name", canon(c), idx.by["canon"].get(canon(c), set())))
    for x in _ids("inchikey", (rm or {}).get("inchi_key")):
        out.append((4, "InChIKey skeleton", x[:14], idx.by["skeleton"].get(x[:14], set())))
    return [r for r in out if r[3]]


def map_metabolites(measured, M, idx, exchange_rxns, refmet):
    """Audit table: one row per measured name. Accepted rows have status 'accepted' and an exchange reaction index."""
    ex = idx.exchange_of(M, exchange_rxns)
    rows = []
    for name in measured:
        rm = refmet.get(name) or {}
        row = {"measured_name": name, "refmet_name": rm.get("refmet_name", ""), "refmet_status": rm.get("status", "not queried"),
               "species": "", "model_metabolite": "", "rxn": -1, "tier": 0, "evidence": "", "n_evidence_types": 0,
               "ambiguous_routes": "", "status": ""}
        if UNIDENTIFIED.match(str(name)):
            row["status"] = "unidentified feature"
            rows.append(row)
            continue
        routes = _routes(name, rm, idx)
        uni = [(t, ev, list(ks)[0]) for t, ev, _, ks in routes if len(ks) == 1]
        amb = [(ev, len(ks)) for t, ev, _, ks in routes if len(ks) > 1]
        row["ambiguous_routes"] = "; ".join("%s->%d species" % a for a in sorted(set(amb)))
        if not uni:
            row["status"] = "ambiguous" if amb else "not in model"
            rows.append(row)
            continue
        strong = set(k for t, ev, k in uni if t <= 2)
        if len(strong) > 1:
            row["status"] = "conflict"
            row["evidence"] = "; ".join(sorted(set("%s->%s" % (ev, k) for t, ev, k in uni if t <= 2)))
            rows.append(row)
            continue
        if strong:
            target = list(strong)[0]
        else:
            best_t = min(t for t, _, _ in uni)
            tops = set(k for t, _, k in uni if t == best_t)
            if len(tops) > 1:
                row["status"] = "ambiguous"
                rows.append(row)
                continue
            target = list(tops)[0]
        agree = sorted(set(ev for t, ev, k in uni if k == target))
        disagree = sorted(set("%s->%s" % (ev, k) for t, ev, k in uni if k != target))
        tier = min(t for t, ev, k in uni if k == target)
        sp = idx.species[target]
        row.update({"species": target, "model_metabolite": sorted(sp["names"])[0], "tier": tier,
                    "evidence": "; ".join(agree) + ((" | weaker routes elsewhere: " + "; ".join(disagree)) if disagree else ""),
                    "n_evidence_types": len(agree)})
        if tier == 4 and len(agree) < 2:
            row["status"] = "skeleton only (stereochemistry unconfirmed)"
        elif target not in ex:
            row["status"] = "in model, no usable exchange reaction"
        else:
            row["rxn"] = ex[target]
            row["status"] = "accepted"
        rows.append(row)
    t = pd.DataFrame(rows)
    acc = t["status"] == "accepted"
    if acc.any():
        order = t[acc].sort_values(["tier", "n_evidence_types", "measured_name"], ascending=[True, False, True])
        dup = order.index[order.duplicated("species", keep="first").values]
        t.loc[dup, "status"] = "duplicate of a better-supported name"
        t.loc[dup, "rxn"] = -1
    t["high_confidence"] = (t["status"] == "accepted") & (t["tier"] <= 2)
    return t


STATUSES = ("accepted", "not in model", "ambiguous", "conflict", "duplicate of a better-supported name",
            "in model, no usable exchange reaction", "skeleton only (stereochemistry unconfirmed)", "unidentified feature")


def metabolite_summary(audit, cohort, model):
    ident = audit["status"] != "unidentified feature"
    acc = audit["status"] == "accepted"
    inm = audit["species"].astype(str) != ""
    row = {"cohort": cohort, "model": model, "measured_usable": len(audit), "identified": int(ident.sum()),
           "refmet_standardised": int((audit["refmet_status"] == "ok").sum()), "found_in_model": int(inm.sum()),
           "accepted": int(acc.sum()), "accepted_high_confidence": int(audit["high_confidence"].sum()),
           "rate_found_in_model": float(inm.sum()) / max(int(ident.sum()), 1),
           "rate_accepted": float(acc.sum()) / max(int(ident.sum()), 1)}
    for s in STATUSES[1:]:
        row["n_" + re.sub(r"[^a-z]+", "_", s.split(" (")[0]).strip("_")] = int((audit["status"] == s).sum())
    for k in (1, 2, 3, 4):
        row["accepted_tier%d" % k] = int((acc & (audit["tier"] == k)).sum())
    return row


# ------------------------------------------------------------------ genes
def hgnc_table(path):
    if not path or not os.path.isfile(path):
        return None
    t = pd.read_csv(path, sep="\t", dtype=str, low_memory=False).fillna("")
    if "status" in t:
        t = t[t["status"].str.contains("Approved")]
    return t


def model_gene_symbols(M, hg_genes_tsvs, hgnc):
    """model gene id -> dict(symbol, source, previous symbols, aliases)."""
    from . import gem
    ens2sym, ent2sym, prev, alias = {}, {}, {}, {}
    if hgnc is not None:
        for s, e, z, p, a in zip(hgnc["symbol"], hgnc.get("ensembl_gene_id", ""), hgnc.get("entrez_id", ""),
                                 hgnc.get("prev_symbol", ""), hgnc.get("alias_symbol", "")):
            if e:
                ens2sym[e] = s
            if z:
                ent2sym[str(z).split(".")[0]] = s
            prev[s] = [x for x in str(p).split("|") if x]
            alias[s] = [x for x in str(a).split("|") if x]
    for f in hg_genes_tsvs:                       # latest Human-GEM annotation first
        if f and os.path.isfile(f):
            t = pd.read_csv(f, sep="\t", dtype=str).fillna("")
            for g, s, z in zip(t["genes"], t["geneSymbols"], t.get("geneEntrezID", [""] * len(t))):
                if s:
                    ens2sym.setdefault(g, s)
                    if z:
                        ent2sym.setdefault(str(z).split(".")[0], s)
    names = getattr(M, "gene_names", None) or {}
    genes = set()
    for r in M.gpr:
        genes |= set(gem.gpr_genes(r))
    out = {}
    for g in genes:
        sym, src = "", ""
        m = re.match(r"^(\d+)(_AT\d+)?$", str(g))
        if g in ens2sym:
            sym, src = ens2sym[g], "Ensembl ID"
        elif m and m.group(1) in ent2sym:
            sym, src = ent2sym[m.group(1)], "Entrez ID"
        elif names.get(g) and names[g] != g:
            sym, src = names[g], "model gene name"
        out[g] = {"symbol": sym, "source": src, "prev": prev.get(sym, []), "alias": alias.get(sym, [])}
    return out


def map_genes(info, columns):
    """Returns (model gene -> expression column, audit DataFrame)."""
    cols = set(columns)
    cur = {g: (d["symbol"], "current symbol") for g, d in info.items() if d["symbol"] in cols}
    claimed = set(v[0] for v in cur.values())
    for level in ("prev", "alias"):
        cand = {}
        for g, d in info.items():
            if g in cur or not d["symbol"]:
                continue
            hits = [s for s in d[level] if s in cols and s not in claimed]
            if len(hits) == 1:
                cand.setdefault(hits[0], []).append(g)
        for col, gs in cand.items():
            if len(set(info[g]["symbol"] for g in gs)) == 1:      # exactly one HGNC gene claims this column
                for g in gs:
                    cur[g] = (col, "previous symbol" if level == "prev" else "alias symbol")
                claimed.add(col)
    rows = [{"model_gene": g, "symbol": d["symbol"], "symbol_source": d["source"],
             "expression_column": cur[g][0] if g in cur else "",
             "match": cur[g][1] if g in cur else ("not measured" if d["symbol"] else "no symbol")}
            for g, d in sorted(info.items())]
    return {g: v[0] for g, v in cur.items()}, pd.DataFrame(rows)


def gene_summary(audit, n_columns, cohort, model):
    m = audit["expression_column"] != ""
    row = {"cohort": cohort, "model": model, "model_genes": len(audit), "model_genes_with_symbol": int((audit["symbol"] != "").sum()),
           "model_genes_matched": int(m.sum()), "rate_model_genes_matched": float(m.sum()) / max(len(audit), 1),
           "expression_genes": n_columns, "expression_genes_used": int(audit.loc[m, "expression_column"].nunique()),
           "rate_expression_genes_used": float(audit.loc[m, "expression_column"].nunique()) / max(n_columns, 1)}
    for k in ("current symbol", "previous symbol", "alias symbol"):
        row["matched_by_" + k.replace(" ", "_")] = int((audit["match"] == k).sum())
    return row
