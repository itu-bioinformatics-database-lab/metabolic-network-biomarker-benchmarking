# -*- coding: utf-8 -*-
"""Genome-scale model loading (Human-GEM yml, COBRA/BiGG json) and irreversible LP construction. No cobrapy needed."""
from __future__ import print_function
import os, re, json
import numpy as np
import scipy.sparse as sp


class Model(object):
    """Minimal stoichiometric model."""

    def __init__(self, name):
        self.name = name
        self.version = ""
        self.met_ids, self.met_names, self.met_comp = [], [], []
        self.rxn_ids, self.rxn_names, self.gpr, self.subsystem = [], [], [], []
        self.lb, self.ub = None, None
        self.S = None
        self.comp_names = {}
        self.objective = {}

    # ---- derived
    def finalize(self, entries, lb, ub):
        """entries: list of (met_index, rxn_index, coef)."""
        r, c, v = zip(*entries)
        self.S = sp.csc_matrix((np.array(v, dtype=float), (np.array(r), np.array(c))),
                               shape=(len(self.met_ids), len(self.rxn_ids)))
        self.lb, self.ub = np.array(lb, dtype=float), np.array(ub, dtype=float)
        self._classify()

    def extracellular_comp(self):
        for k, nm in self.comp_names.items():
            if "extracellular" in str(nm).lower():
                return k
        for k in ("e", "s"):
            if k in set(self.met_comp):
                return k
        return None

    def _classify(self):
        S = self.S
        nnz = np.diff(S.indptr)
        ext = self.extracellular_comp()
        self.is_boundary = nnz == 1
        self.ex_met = np.full(len(self.rxn_ids), -1, dtype=int)     # metabolite index of an exchange reaction
        self.ex_sign = np.zeros(len(self.rxn_ids))                   # +1: positive flux = secretion
        for j in np.where(self.is_boundary)[0]:
            i = S.indices[S.indptr[j]]
            if self.met_comp[i] == ext:
                self.ex_met[j] = i
                self.ex_sign[j] = 1.0 if S.data[S.indptr[j]] < 0 else -1.0
        self.is_exchange = self.ex_met >= 0
        self.biomass = None
        ids = {r: j for j, r in enumerate(self.rxn_ids)}
        for cand in ("MAR13082", "biomass_human", "biomass_components", "BIOMASS_maintenance", "biomass_maintenance", "BIOMASS_reaction", "biomass_reaction"):
            if cand in ids:
                self.biomass = ids[cand]
                break
        if self.biomass is None and self.objective:
            self.biomass = sorted(self.objective.keys())[0]
        comp_of = np.array(self.met_comp, dtype=object)
        self.is_transport = np.zeros(len(self.rxn_ids), dtype=bool)
        for j in range(len(self.rxn_ids)):
            if nnz[j] > 1:
                cs = set(comp_of[S.indices[S.indptr[j]:S.indptr[j + 1]]])
                self.is_transport[j] = len(cs) > 1


_GPR_TOKEN = re.compile(r"\(|\)|[^\s()]+")


def gpr_genes(rule):
    return [t for t in _GPR_TOKEN.findall(rule or "") if t.lower() not in ("(", ")", "and", "or")]


def _unq(s):
    s = s.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    return s.replace('\\"', '"')


def load_humangem_yml(path, name=None):
    """Indentation-agnostic line parser for the Human-GEM yml layout (releases 1.0 - 2.x)."""
    M = Model(name or "Human-GEM")
    section, cur, sub, key_indent = None, None, None, None
    mets, rxns = [], []
    kv = re.compile(r"^- ([A-Za-z_][\w ]*?)\s*:\s*(.*)$")
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip() or line.startswith("---") or line.startswith("!!omap"):
                continue
            if line.startswith("- "):
                section = line[2:].split(":")[0].strip()
                cur, sub, key_indent = None, None, None
                continue
            st = line.lstrip()
            ind = len(line) - len(st)
            if section == "metaData":
                mm = re.match(r"^(?:- )?(\w+)\s*:\s*(.*)$", st)
                if mm and mm.group(1) == "version":
                    M.version = _unq(mm.group(2))
            elif section == "compartments":
                mm = re.match(r"^- ([^:\s]+)\s*:\s*(.*)$", st)
                if mm:
                    M.comp_names[mm.group(1)] = _unq(mm.group(2))
            elif section in ("metabolites", "reactions"):
                if st.startswith("- !!omap") and (key_indent is None or ind < key_indent):
                    if section == "metabolites":
                        cur = {"id": None, "name": "", "compartment": ""}
                        mets.append(cur)
                    else:
                        cur = {"id": None, "name": "", "mets": {}, "lb": 0.0, "ub": 1000.0, "gpr": "", "subsystem": "", "obj": 0.0}
                        rxns.append(cur)
                    sub, key_indent = None, None
                    continue
                if cur is None:
                    continue
                if key_indent is None:
                    key_indent = ind
                if ind == key_indent:
                    mm = kv.match(st)
                    if not mm:
                        continue
                    key, val = mm.group(1).strip(), mm.group(2)
                    sub = None
                    if section == "metabolites":
                        if key in ("id", "name", "compartment"):
                            cur[key] = _unq(val)
                        continue
                    if key == "id":
                        cur["id"] = _unq(val)
                    elif key == "name":
                        cur["name"] = _unq(val)
                    elif key in ("metabolites", "metabolite"):
                        sub = "mets"
                    elif key == "lower_bound":
                        cur["lb"] = float(val)
                    elif key == "upper_bound":
                        cur["ub"] = float(val)
                    elif key == "gene_reaction_rule":
                        cur["gpr"] = _unq(val)
                    elif key == "objective_coefficient":
                        cur["obj"] = float(val)
                    elif key == "subsystem":
                        sub = "subsystem"
                        if val.strip():
                            cur["subsystem"] = _unq(val)
                elif ind > key_indent:
                    if sub == "mets":
                        mm = re.match(r"^- (.+?)\s*:\s*([-+0-9.eE]+)\s*$", st)
                        if mm:
                            cur["mets"][_unq(mm.group(1))] = float(mm.group(2))
                    elif sub == "subsystem" and not cur["subsystem"]:
                        mm = re.match(r"^- (.*)$", st)
                        if mm:
                            cur["subsystem"] = _unq(mm.group(1))
    return _assemble(M, mets, rxns)


def load_cobra_json(path, name=None):
    with open(path, "r", encoding="utf-8") as fh:
        m = json.load(fh)
    M = Model(name or m.get("id", "model"))
    M.version = str(m.get("version", ""))
    M.comp_names = dict(m.get("compartments", {}))
    mets = [{"id": x["id"], "name": x.get("name", ""), "compartment": x.get("compartment", "")} for x in m["metabolites"]]
    rxns = []
    for r in m["reactions"]:
        ss = r.get("subsystem", "")
        if isinstance(ss, list):
            ss = ss[0] if ss else ""
        rxns.append({"id": r["id"], "name": r.get("name", ""), "mets": dict(r.get("metabolites", {})),
                     "lb": float(r.get("lower_bound", 0)), "ub": float(r.get("upper_bound", 1000)),
                     "gpr": r.get("gene_reaction_rule", "") or "", "subsystem": ss,
                     "obj": float(r.get("objective_coefficient", 0) or 0)})
    M.gene_names = {g["id"]: (g.get("name") or g["id"]) for g in m.get("genes", [])}
    return _assemble(M, mets, rxns)


def _assemble(M, mets, rxns):
    # models with explicit boundary metabolites (e.g. Human-GEM 1.0.x, compartment "Boundary"): drop those rows
    bcomp = set(k for k, nm in M.comp_names.items() if "boundary" in str(nm).lower())
    if bcomp:
        dropped = set(x["id"] for x in mets if x["compartment"] in bcomp)
        mets = [x for x in mets if x["id"] not in dropped]
        for r in rxns:
            r["mets"] = dict((k, v) for k, v in r["mets"].items() if k not in dropped)
        rxns = [r for r in rxns if r["mets"]]
        M.comp_names = dict((k, v) for k, v in M.comp_names.items() if k not in bcomp)
    idx = {}
    for x in mets:
        idx[x["id"]] = len(M.met_ids)
        M.met_ids.append(x["id"])
        M.met_names.append(x["name"])
        M.met_comp.append(x["compartment"])
    entries, lb, ub = [], [], []
    for j, r in enumerate(rxns):
        M.rxn_ids.append(r["id"])
        M.rxn_names.append(r["name"])
        M.gpr.append(r["gpr"])
        M.subsystem.append(r["subsystem"])
        lb.append(r["lb"])
        ub.append(r["ub"])
        if r.get("obj"):
            M.objective[j] = r["obj"]
        for mid, coef in r["mets"].items():
            if coef != 0:
                entries.append((idx[mid], j, coef))
    M.finalize(entries, lb, ub)
    return M


# ----------------------------------------------------------------------------- irreversible LP
class IrrevLP(object):
    """Irreversible form following COBRA convertToIrreversible: every reaction with lb < 0 < ub is split into a
    forward and a backward column; reactions that can only run backwards are flipped."""

    def __init__(self, M, lb=None, ub=None):
        lb = M.lb if lb is None else np.asarray(lb, dtype=float)
        ub = M.ub if ub is None else np.asarray(ub, dtype=float)
        n = len(M.rxn_ids)
        rxn, sign, clb, cub = [], [], [], []
        self.fwd = np.full(n, -1, dtype=int)
        self.bwd = np.full(n, -1, dtype=int)
        for j in range(n):
            l, u = lb[j], ub[j]
            if l >= 0:                      # forward only (also blocked reactions l = u = 0)
                self.fwd[j] = len(rxn); rxn.append(j); sign.append(1.0); clb.append(l); cub.append(max(u, l))
            elif u <= 0:                    # backward only
                self.bwd[j] = len(rxn); rxn.append(j); sign.append(-1.0); clb.append(-u); cub.append(-l)
            else:
                self.fwd[j] = len(rxn); rxn.append(j); sign.append(1.0); clb.append(0.0); cub.append(u)
                self.bwd[j] = len(rxn); rxn.append(j); sign.append(-1.0); clb.append(0.0); cub.append(-l)
        self.rxn = np.array(rxn)
        self.sign = np.array(sign)
        self.col_lb = np.array(clb)
        self.col_ub = np.array(cub)
        self.A = (M.S[:, self.rxn] @ sp.diags(self.sign)).tocsc()
        self.n_row, self.n_col = self.A.shape

    def make_solver(self, threads=1):
        import highspy
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", int(threads))
        h.setOptionValue("presolve", "on")
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = int(self.n_col), int(self.n_row)
        lp.col_cost_ = np.zeros(self.n_col)
        lp.col_lower_, lp.col_upper_ = self.col_lb.copy(), self.col_ub.copy()
        lp.row_lower_ = np.zeros(self.n_row)
        lp.row_upper_ = np.zeros(self.n_row)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
        lp.a_matrix_.start_ = self.A.indptr.astype(np.int32)
        lp.a_matrix_.index_ = self.A.indices.astype(np.int32)
        lp.a_matrix_.value_ = self.A.data.astype(float)
        h.passModel(lp)
        return h
