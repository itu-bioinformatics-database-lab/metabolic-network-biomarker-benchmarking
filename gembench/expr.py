# -*- coding: utf-8 -*-
"""Omics loading, differential expression (limma-style moderated t), GPR evaluation and reaction weights."""
from __future__ import print_function
import re, math, logging
import numpy as np
import pandas as pd
from scipy import stats, special

LOG = logging.getLogger("gembench")
CONTROL_LABELS = {"control", "healthy", "ctrl", "normal", "hc", "0"}
CASE_LABELS = {"sick", "c", "case", "disease", "cancer", "tumor", "tumour", "ad", "ad+", "1"}
LABEL_COLUMNS = ["Factors", "factors", "Diagnosis", "diagnosis", "Label", "label", "Group", "group"]


# ----------------------------------------------------------------------------- tables
def load_table(path):
    """Samples x features CSV with a label column. Returns (X float DataFrame with NaN for non-numeric, y bool array, info)."""
    df = pd.read_csv(path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    lab = next((c for c in LABEL_COLUMNS if c in df.columns), None)
    if lab is None:
        raise ValueError("no label column (%s) in %s" % ("/".join(LABEL_COLUMNS), path))
    lv = df[lab].astype(str).str.strip().str.lower()
    ctrl, case = lv.isin(CONTROL_LABELS), lv.isin(CASE_LABELS)
    keep = (ctrl | case).values
    info = {"file": path, "label_column": lab, "labels": {str(k): int(v) for k, v in lv.value_counts().items()},
            "n_rows_dropped_other_labels": int((~keep).sum())}
    X = df.loc[keep].drop(columns=[lab])
    y = case.values[keep]
    X = X.loc[:, ~X.columns.duplicated()]
    X = X.apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    X = X.loc[:, X.notna().any(axis=0)]
    info.update({"n_case": int(y.sum()), "n_control": int((~y).sum()), "n_features_raw": int(X.shape[1])})
    if info["n_case"] < 3 or info["n_control"] < 3:
        raise ValueError("fewer than 3 samples per group in %s (%s)" % (path, info["labels"]))
    return X.astype(float), y.astype(bool), info


def prepare_expression(X, info):
    """Bring expression to a log2 scale: linear-scale data (TPM/FPKM/counts) get log2(x+1). Genes without variance are dropped."""
    v = X.values
    q99 = float(np.nanpercentile(v, 99))
    vmin = float(np.nanmin(v))
    linear = (vmin >= 0) and (q99 > 30.0)
    info["expression_scale_detected"] = "linear -> log2(x+1)" if linear else "log-like (used as is)"
    info["expr_q99"], info["expr_min"] = q99, vmin
    if linear:
        X = np.log2(X + 1.0)
    X = X.loc[:, X.notna().mean() >= 0.5]          # proteomics: genes observed in at least half of the samples
    X = X.fillna(X.mean())
    sd = X.std(ddof=1)
    X = X.loc[:, (sd > 0) & sd.notna()]
    info["n_genes"] = int(X.shape[1])
    return X


def prepare_metabolomics(X, info):
    """Flag missing-coded zeros, drop sparse/constant features. Returns (Xraw with NaN = missing, Xlog for parametric stats)."""
    v = X.values.copy()
    has_neg = np.nanmin(v) < 0
    zero_missing = False
    if not has_neg:
        pos = v[v > 0]
        nz = np.nansum(v == 0)
        if nz > 0 and pos.size and np.nanmin(pos) > 0:
            zero_missing = True            # exact zeros in strictly positive intensity / log-intensity data
            v[v == 0] = np.nan
    info["zeros_treated_as_missing"] = bool(zero_missing)
    info["n_missing_cells"] = int(np.isnan(v).sum())
    Xr = pd.DataFrame(v, columns=X.columns)
    med = float(np.nanmedian(v))
    mx = float(np.nanmax(v))
    lin = (not has_neg) and med > 0 and (mx / med > 100.0)
    info["metabolomics_scale_detected"] = "linear -> log2" if lin else "log-like/scaled (used as is)"
    Xl = np.log2(Xr) if lin else Xr.copy()
    return Xr, Xl


# ----------------------------------------------------------------------------- limma-style moderated t
def _trigamma_inverse(x):
    x = np.asarray(x, dtype=float)
    y = 0.5 + 1.0 / x
    for _ in range(50):
        tri = special.polygamma(1, y)
        dif = tri * (1 - tri / x) / special.polygamma(2, y)
        y = y + dif
        if np.max(-dif / y) < 1e-8:
            break
    return y


def fit_f_dist(s2, df):
    """limma::fitFDist (non-robust, common df). Returns (s0^2, d0)."""
    s2 = np.asarray(s2, dtype=float)
    ok = np.isfinite(s2) & (s2 > 0)
    x = np.maximum(s2[ok], 1e-5 * np.median(s2[ok]))
    z = np.log(x)
    e = z - special.digamma(df / 2.0) + math.log(df / 2.0)
    emean = e.mean()
    evar = np.sum((e - emean) ** 2) / (len(e) - 1.0) - special.polygamma(1, df / 2.0)
    if evar > 0:
        d0 = 2.0 * float(_trigamma_inverse(evar))
        s20 = math.exp(emean + special.digamma(d0 / 2.0) - math.log(d0 / 2.0))
    else:
        d0, s20 = np.inf, math.exp(emean)
    return s20, d0


def moderated_t(X, y):
    """Two-group limma analysis (lmFit + eBayes, least squares) on log2 expression.
    Returns DataFrame: logfc (case - control), t, p, fdr, mean_control, mean_case."""
    v = X.values
    a, b = v[y], v[~y]
    n1, n0 = a.shape[0], b.shape[0]
    m1, m0 = a.mean(0), b.mean(0)
    df = n1 + n0 - 2.0
    s2 = (((a - m1) ** 2).sum(0) + ((b - m0) ** 2).sum(0)) / df
    s20, d0 = fit_f_dist(s2, df)
    if np.isfinite(d0):
        s2post = (d0 * s20 + df * s2) / (d0 + df)
        dft = d0 + df
    else:
        s2post = np.full_like(s2, s20)
        dft = np.inf
    se = np.sqrt(s2post * (1.0 / n1 + 1.0 / n0))
    t = (m1 - m0) / se
    p = 2.0 * (stats.t.sf(np.abs(t), dft) if np.isfinite(dft) else stats.norm.sf(np.abs(t)))
    out = pd.DataFrame({"logfc": m1 - m0, "t": t, "p": p, "mean_control": m0, "mean_case": m1}, index=X.columns)
    out["fdr"] = bh(out["p"].values)
    out.attrs["prior_df"], out.attrs["prior_var"] = d0, s20
    return out


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1.0)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty(len(pv))
    out[o] = np.minimum(r, 1.0)
    q[ok] = out
    return q


# ----------------------------------------------------------------------------- GPR trees
_TOK = re.compile(r"\(|\)|[^\s()]+")
_CACHE = {}


def parse_gpr(rule):
    """Return a nested tree: gene id (str) | ('and', [children]) | ('or', [children]); None for an empty rule."""
    rule = (rule or "").strip()
    if not rule:
        return None
    if rule in _CACHE:
        return _CACHE[rule]
    toks = _TOK.findall(rule)
    pos = [0]

    def factor():
        t = toks[pos[0]]
        pos[0] += 1
        if t == "(":
            v = expr()
            if pos[0] < len(toks) and toks[pos[0]] == ")":
                pos[0] += 1
            return v
        return t

    def term():
        ch = [factor()]
        while pos[0] < len(toks) and toks[pos[0]].lower() == "and":
            pos[0] += 1
            ch.append(factor())
        return ch[0] if len(ch) == 1 else ("and", ch)

    def expr():
        ch = [term()]
        while pos[0] < len(toks) and toks[pos[0]].lower() == "or":
            pos[0] += 1
            ch.append(term())
        return ch[0] if len(ch) == 1 else ("or", ch)

    tree = expr()
    _CACHE[rule] = tree
    return tree


def tree_genes(tree, out=None):
    out = set() if out is None else out
    if tree is None:
        return out
    if isinstance(tree, str):
        out.add(tree)
    else:
        for c in tree[1]:
            tree_genes(c, out)
    return out


def eval_minmax(tree, level):
    """Abdik & Cakir 2024: single gene -> value; isoenzymes (OR) -> max; complexes (AND) -> min. Unmeasured genes ignored."""
    if tree is None:
        return np.nan
    if isinstance(tree, str):
        return level.get(tree, np.nan)
    vals = [eval_minmax(c, level) for c in tree[1]]
    vals = [v for v in vals if v == v]
    if not vals:
        return np.nan
    return min(vals) if tree[0] == "and" else max(vals)


def eval_timbr(tree, logfc, mag):
    """Blais et al. 2017 (ncomm_helper.R: isozyme / complex / subunit rules), generalised recursively:
    OR -> mean of members (logFC and signed significance); AND -> the member with the largest |significance|
    (ties: largest |logFC|). Genes without data are ignored. Returns (logfc, significance) or (nan, nan)."""
    if tree is None:
        return np.nan, np.nan
    if isinstance(tree, str):
        if tree in logfc:
            return logfc[tree], mag[tree]
        return np.nan, np.nan
    ch = [eval_timbr(c, logfc, mag) for c in tree[1]]
    ch = [c for c in ch if c[0] == c[0]]
    if not ch:
        return np.nan, np.nan
    if tree[0] == "or":
        return float(np.mean([c[0] for c in ch])), float(np.mean([c[1] for c in ch]))
    ch.sort(key=lambda c: (-abs(c[1]), -abs(c[0])))
    return ch[0]


def signif3(x):
    x = np.asarray(x, dtype=float)
    out = x.copy()
    nz = (x != 0) & np.isfinite(x)
    mag = np.floor(np.log10(np.abs(x[nz])))
    out[nz] = np.round(x[nz] / 10 ** mag, 2) * 10 ** mag
    return out


# ----------------------------------------------------------------------------- reaction weights
def gene_lookup(model_genes, symbols, gene_symbol_of):
    """Map model gene ids to columns of the expression table (by HGNC symbol)."""
    have = set(symbols)
    out = {}
    for gid in model_genes:
        sym = gene_symbol_of.get(gid)
        if sym in have:
            out[gid] = sym
    return out


def ac_weights(M, gid2sym, mean_control, mean_case, scale="linear"):
    """Abdik & Cakir 2024 weights. Reaction score = GPR(min/max) of group-mean expression; FC = disease / control.
    Control-case weights = base * FC, disease-case weights = base / FC; base = 2 for exchange reactions, 1 otherwise.
    Group means of log2 data are converted back to the linear scale so that FC is a true fold change."""
    if scale == "linear":
        lc = {g: 2.0 ** mean_control[s] for g, s in gid2sym.items()}
        ld = {g: 2.0 ** mean_case[s] for g, s in gid2sym.items()}
    else:
        lc = {g: mean_control[s] for g, s in gid2sym.items()}
        ld = {g: mean_case[s] for g, s in gid2sym.items()}
    n = len(M.rxn_ids)
    fc = np.ones(n)
    C, D = np.full(n, np.nan), np.full(n, np.nan)
    for j, rule in enumerate(M.gpr):
        tree = parse_gpr(rule)
        if tree is None:
            continue
        a, b = eval_minmax(tree, lc), eval_minmax(tree, ld)
        C[j], D[j] = a, b
        if a == a and b == b and a > 0 and b > 0:
            fc[j] = b / a
    base = np.ones(n)
    base[M.is_exchange] = 2.0
    return base * fc, base / fc, {"fc": fc, "score_control": C, "score_disease": D}


def timbr_weights(M, gid2sym, de):
    """Blais et al. 2017 weights from limma log2 fold changes (treatment - control)."""
    logfc = {g: float(de.at[s, "logfc"]) for g, s in gid2sym.items()}
    mag = {g: float(np.sign(de.at[s, "logfc"]) * -math.log10(max(de.at[s, "fdr"], 1e-300))) for g, s in gid2sym.items()}
    n = len(M.rxn_ids)
    glf = np.zeros(n)
    enzymatic = np.zeros(n, dtype=bool)
    for j, rule in enumerate(M.gpr):
        tree = parse_gpr(rule)
        if tree is None:
            continue
        lf, _ = eval_timbr(tree, logfc, mag)
        if lf == lf:
            enzymatic[j] = True
            glf[j] = min(max(lf, -3.0), 3.0)
    base = np.where(enzymatic, 1.0, 2.0) * np.where(M.is_exchange | M.is_transport, 2.0, 1.0)
    return signif3(base * 2.0 ** glf), signif3(base * 2.0 ** (-glf)), {"gpr_logfc": glf, "enzymatic": enzymatic, "base": base}
