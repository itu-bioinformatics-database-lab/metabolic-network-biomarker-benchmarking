# -*- coding: utf-8 -*-
"""Benchmark statistics: reference effects from metabolomics, concordance metrics, nulls, meta-analysis."""
from __future__ import print_function
import math, logging, zlib
import numpy as np
import pandas as pd
from scipy import stats
from .expr import bh

LOG = logging.getLogger("gembench")
ZERO_TOL = 1e-9


def seed_for(base, *salt):
    return (int(base) + zlib.crc32("|".join(str(s) for s in salt).encode())) % (2 ** 31 - 1)


# ----------------------------------------------------------------------------- reference
def rank_biserial(X, y):
    """Vectorised, NaN-aware rank-biserial correlation (2*AUC - 1; > 0 = higher in cases)."""
    r = stats.rankdata(X, axis=0, nan_policy="omit")
    ok = np.isfinite(X)
    n1 = (ok & y[:, None]).sum(0).astype(float)
    n0 = (ok & ~y[:, None]).sum(0).astype(float)
    r1 = np.where(ok & y[:, None], r, 0.0).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (r1 - n1 * (n1 + 1) / 2.0) / (n1 * n0)
    return 2.0 * auc - 1.0


def hedges_g(X, y):
    a, b = X[y], X[~y]
    n1, n0 = np.sum(np.isfinite(a), 0).astype(float), np.sum(np.isfinite(b), 0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = ((n1 - 1) * np.nanvar(a, 0, ddof=1) + (n0 - 1) * np.nanvar(b, 0, ddof=1)) / (n1 + n0 - 2.0)
        g = (np.nanmean(a, 0) - np.nanmean(b, 0)) / np.sqrt(v) * (1.0 - 3.0 / (4.0 * (n1 + n0) - 9.0))
    g[~np.isfinite(g)] = np.nan
    return g


def reference_table(Xraw, Xlog, y, min_frac=0.5):
    """Per-metabolite reference effects. Primary: rank-biserial correlation with Mann-Whitney p (scale-free)."""
    V = Xraw.values
    ok = np.isfinite(V)
    f1, f0 = ok[y].mean(0), ok[~y].mean(0)
    n1, n0 = ok[y].sum(0), ok[~y].sum(0)
    rb = rank_biserial(V, y)
    p = np.full(V.shape[1], np.nan)
    nun = np.array([np.unique(V[ok[:, j], j]).size for j in range(V.shape[1])])
    usable = (f1 >= min_frac) & (f0 >= min_frac) & (n1 >= 3) & (n0 >= 3) & (nun > 1)
    for j in np.where(usable)[0]:
        a, b = V[y & ok[:, j], j], V[(~y) & ok[:, j], j]
        try:
            p[j] = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        except ValueError:
            p[j] = np.nan
    g = hedges_g(Xlog.values, y)
    with np.errstate(invalid="ignore"):
        tt = stats.ttest_ind(Xlog.values[y], Xlog.values[~y], equal_var=False, nan_policy="omit")
    ref = pd.DataFrame({"measured_name": Xraw.columns, "n_case": n1, "n_control": n0,
                        "frac_present_case": f1, "frac_present_control": f0, "usable": usable,
                        "rank_biserial": rb, "p_mwu": p, "hedges_g": g, "p_welch": np.asarray(tt.pvalue, dtype=float)})
    ref.loc[~ref["usable"], ["rank_biserial", "p_mwu", "hedges_g", "p_welch"]] = np.nan
    ref["q_mwu"] = bh(ref["p_mwu"].values)
    ref["q_welch"] = bh(ref["p_welch"].values)
    return ref


def split_half_reliability(V, y, n_split, rng, absolute=False):
    i1, i0 = np.where(y)[0], np.where(~y)[0]
    rs = []
    for _ in range(n_split):
        rng.shuffle(i1)
        rng.shuffle(i0)
        a = np.concatenate([i1[:len(i1) // 2], i0[:len(i0) // 2]])
        b = np.concatenate([i1[len(i1) // 2:], i0[len(i0) // 2:]])
        ra, rb_ = rank_biserial(V[a], y[a]), rank_biserial(V[b], y[b])
        if absolute:
            ra, rb_ = np.abs(ra), np.abs(rb_)
        rs.append(spearman(ra, rb_)[0])
    r = float(np.nanmean(rs))
    return r, (2 * r / (1 + r)) if r > -1 else np.nan


# ----------------------------------------------------------------------------- generic statistics
def spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.unique(a[ok]).size < 2 or np.unique(b[ok]).size < 2:
        return np.nan, int(ok.sum())
    return float(stats.spearmanr(a[ok], b[ok])[0]), int(ok.sum())


def perm_spearman(a, b, n_perm, rng):
    """Two-sided permutation p for Spearman rho (items of `a` shuffled)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 5:
        return np.nan, np.nan, n
    ra, rb_ = stats.rankdata(a[ok]), stats.rankdata(b[ok])
    if ra.std() == 0 or rb_.std() == 0:
        return np.nan, np.nan, n
    ra, rb_ = (ra - ra.mean()) / ra.std(), (rb_ - rb_.mean()) / rb_.std()
    obs = float(ra.dot(rb_) / n)
    cnt, done = 0, 0
    while done < n_perm:
        m = min(2000, n_perm - done)
        idx = np.argsort(rng.random((m, n)), axis=1)
        cnt += int(np.sum(np.abs(ra[idx].dot(rb_) / n) >= abs(obs) - 1e-12))
        done += m
    return obs, (1.0 + cnt) / (1.0 + n_perm), n


def auroc(score, label):
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=bool)
    ok = np.isfinite(score)
    score, label = score[ok], label[ok]
    n1, n0 = int(label.sum()), int((~label).sum())
    if n1 < 5 or n0 < 5:
        return np.nan
    r = stats.rankdata(score)
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def mcc(a, b):
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    tp, tn, fp, fn = np.sum(a & b), np.sum(~a & ~b), np.sum(a & ~b), np.sum(~a & b)
    den = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else np.nan


def min_detectable_rho(n, alpha=0.05, power=0.80):
    if n is None or n < 6:
        return np.nan
    return math.tanh((stats.norm.isf(alpha / 2.0) + stats.norm.isf(1 - power)) / math.sqrt((n - 3) / 1.06))


def meta_random(rhos, ns):
    """Random-effects pooling of correlations (Fisher z, DerSimonian-Laird tau^2, Hartung-Knapp interval)."""
    rhos, ns = np.asarray(rhos, dtype=float), np.asarray(ns, dtype=float)
    ok = np.isfinite(rhos) & (ns > 5)
    k = int(ok.sum())
    out = {"k": k}
    if k == 0:
        return out
    z = np.arctanh(np.clip(rhos[ok], -0.999999, 0.999999))
    v = 1.06 / (ns[ok] - 3.0)
    w = 1.0 / v
    zf = np.sum(w * z) / np.sum(w)
    q = float(np.sum(w * (z - zf) ** 2))
    tau2 = 0.0
    if k > 1:
        c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
        tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    wr = 1.0 / (v + tau2)
    zr = np.sum(wr * z) / np.sum(wr)
    if k > 1:
        se = math.sqrt(max(np.sum(wr * (z - zr) ** 2) / ((k - 1) * np.sum(wr)), 1e-12))     # Hartung-Knapp
        tcrit = stats.t.isf(0.025, k - 1)
        p = float(2 * stats.t.sf(abs(zr / se), k - 1))
    else:
        se = math.sqrt(1.0 / np.sum(wr))
        tcrit = 1.96
        p = float(2 * stats.norm.sf(abs(zr / se)))
    out.update({"rho_pooled": math.tanh(zr), "ci_lo": math.tanh(zr - tcrit * se), "ci_hi": math.tanh(zr + tcrit * se),
                "p": p, "tau2": tau2, "Q": q, "I2": max(0.0, (q - (k - 1)) / q) if (k > 1 and q > 0) else 0.0,
                "n_positive": int(np.sum(z > 0)), "p_sign_test": float(stats.binomtest(int(np.sum(z > 0)), k, 0.5).pvalue)})
    return out


def gini(x):
    x = np.abs(np.asarray(x, dtype=float))
    x = np.sort(x[np.isfinite(x)])
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return np.nan
    return float((2.0 * np.sum(np.arange(1, n + 1) * x) / (n * x.sum())) - (n + 1.0) / n)


def norm_entropy(x):
    x = np.abs(np.asarray(x, dtype=float))
    x = x[np.isfinite(x)]
    if len(x) < 2 or x.sum() <= 0:
        return np.nan
    p = x / x.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / math.log(len(x)))


# ----------------------------------------------------------------------------- concordance of one predictor
def concordance(s, ref_rb, q, V, y, signed, n_perm, n_boot, rng, fdr=0.05):
    """s: predictor per metabolite (aligned with ref_rb, q and the columns of V = samples x metabolites)."""
    s, ref_rb, q = np.asarray(s, dtype=float), np.asarray(ref_rb, dtype=float), np.asarray(q, dtype=float)
    row = {}
    ok = np.isfinite(s) & np.isfinite(ref_rb)
    row["n"] = int(ok.sum())
    row["n_nonzero_score"] = int(np.sum(ok & (np.abs(s) > ZERO_TOL)))
    row["min_detectable_rho_80pct"] = min_detectable_rho(row["n"])
    if row["n"] < 8:
        return row
    if signed:
        rho, p, _ = perm_spearman(s, ref_rb, n_perm, rng)
        row.update({"rho_signed": rho, "p_signed": p})
    rho_a, p_a, _ = perm_spearman(np.abs(s), np.abs(ref_rb), n_perm, rng)
    row.update({"rho_abs": rho_a, "p_abs": p_a})
    lab = (q < fdr)
    au = auroc(np.abs(s[ok]), lab[ok])
    row["n_DA"] = int(lab[ok].sum())
    row["auroc_detect_DA"] = au
    if np.isfinite(au):
        sa, lb_ = np.abs(s[ok]), lab[ok]
        null = np.array([auroc(rng.permutation(sa), lb_) for _ in range(min(n_perm, 2000))])
        row["p_auroc_detect_DA"] = (1.0 + np.sum(np.abs(null - 0.5) >= abs(au - 0.5) - 1e-12)) / (1.0 + len(null))
    if signed:
        da = ok & lab & (np.abs(s) > ZERO_TOL)
        row["n_direction"] = int(da.sum())
        if da.sum() >= 10:
            ss, gg = np.sign(s[da]), np.sign(ref_rb[da])
            acc = float(np.mean(ss == gg))
            null = np.array([np.mean(rng.permutation(ss) == gg) for _ in range(min(n_perm, 5000))])
            row.update({"direction_accuracy": acc, "direction_accuracy_null_mean": float(null.mean()),
                        "p_direction": (1.0 + np.sum(np.abs(null - null.mean()) >= abs(acc - null.mean()) - 1e-12)) / (1.0 + len(null)),
                        "direction_mcc": mcc(ss, gg), "frac_ref_up": float(np.mean(gg > 0)), "frac_pred_up": float(np.mean(ss > 0))})
    # two-level bootstrap: samples (reference uncertainty) and metabolites
    if n_boot > 0 and V is not None:
        i1, i0 = np.where(y)[0], np.where(~y)[0]
        P = len(s)
        bs, ba = [], []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(i1, len(i1)), rng.choice(i0, len(i0))])
            rb = rank_biserial(V[idx], y[idx])
            j = rng.integers(0, P, P)
            if signed:
                bs.append(spearman(s[j], rb[j])[0])
            ba.append(spearman(np.abs(s[j]), np.abs(rb[j]))[0])
        if signed and np.isfinite(bs).any():
            row.update({"rho_signed_ci_lo": np.nanpercentile(bs, 2.5), "rho_signed_ci_hi": np.nanpercentile(bs, 97.5)})
        if np.isfinite(ba).any():
            row.update({"rho_abs_ci_lo": np.nanpercentile(ba, 2.5), "rho_abs_ci_hi": np.nanpercentile(ba, 97.5)})
    return row


# ----------------------------------------------------------------------------- classification utility
def cv_splits(y, folds, repeats, seed):
    from sklearn.model_selection import RepeatedStratifiedKFold
    return list(RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed).split(np.zeros(len(y)), y))


def cv_auc(X, y, splits):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    out = []
    for tr, te in splits:
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd == 0] = 1.0
        clf = LogisticRegression(C=1.0, max_iter=2000)
        clf.fit((X[tr] - mu) / sd, y[tr])
        out.append(roc_auc_score(y[te], clf.decision_function((X[te] - mu) / sd)))
    return float(np.mean(out))


def null_batch(X, y, splits, sets):
    return [cv_auc(X[:, s], y, splits) for s in sets]
