"""Does the DIRECTION predicted by an algorithm move individuals between the disease and the control state?

All analyses use stratified 10-fold cross-validation (fewer folds only if the smaller group has < 10 individuals).
Leakage control: in every fold the algorithm scores are recomputed from the TRAINING individuals' expression only
(differential expression, TIMBR / TIMBR-AC weights and the production LPs), the classifiers, imputation medians and
standardisation are fitted on training individuals only, and nothing about the test individuals is used before
their prediction.

Q1  In-silico perturbation. A classifier (logistic regression, random forest, RBF-SVM, gradient boosting/XGBoost) is
    trained on the training individuals' measured metabolome (all usable metabolites). For each test individual the K
    metabolites with the largest |score| (training-fold scores) are shifted by delta = 1 training standard deviation:
    controls in the predicted disease direction (sign of the score), cases in the opposite direction. Outcomes: change
    of the predicted disease probability (delta_p) and the share of correctly classified individuals that cross the
    0.5 threshold. Nulls (same K, same delta): random signs on the same metabolites (direction null) and random
    metabolites with random signs (set null), 100 draws each. Positive control (upper bound): signs from the
    training-fold measured rank-biserial on the same metabolites.
Q2  Classification vs random sets over a grid of K (1 ... 50): logistic regression on the training-fold top-K
    metabolites, out-of-fold AUC, against 100 random K-sets of the mapped metabolites. The algorithm-specific natural
    K is the elbow (largest distance to the chord) of the sorted |score| curve of each fold (median over folds)."""
from __future__ import print_function
import numpy as np
import pandas as pd
from . import expr, lpmethods as lp

K_GRID = (1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 40, 50)
METHODS = ("TIMBR", "TIMBR-AC", "E-TIMBR", "TAMBOOR")


def folds(y, seed, k=10):
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y).astype(int)
    n = int(min(k, y.sum(), (1 - y).sum()))
    return list(StratifiedKFold(max(n, 2), shuffle=True, random_state=seed % (2 ** 31)).split(np.zeros(len(y)), y))


def worker_fold_scores(cf, relax_ac, relax_bl, M_genes, Xg, y, tr, tasks_ac, tasks_bl):
    """Scores of the four LP methods from the training individuals of one fold."""
    M = lp._load(cf)
    g2s = M_genes
    de = expr.moderated_t(Xg.iloc[tr], np.asarray(y)[tr])
    out = dict((m, {}) for m in METHODS)
    wc, wd = expr.ac_weights(M, g2s, de["mean_control"].to_dict(), de["mean_case"].to_dict(), "linear")[:2]
    rows, _ = lp.worker_demand(cf, "ac", relax_ac, wc, wd, tasks_ac)
    for r in rows:
        for k, nm in (("objective", "TIMBR-AC"), ("sum_internal", "E-TIMBR"), ("n_active", "TAMBOOR")):
            c, d = r["%s_control" % k], r["%s_disease" % k]
            out[nm][r["rxn"]] = float(lp.production_score(c, d)) if np.isfinite(c) and np.isfinite(d) else np.nan
    bc, bd = expr.timbr_weights(M, g2s, de)[:2]
    rows, _ = lp.worker_demand(cf, "blais", relax_bl, bc, bd, tasks_bl)
    for r in rows:
        c, d = r["objective_control"], r["objective_disease"]
        out["TIMBR"][r["rxn"]] = float(lp.production_score(c, d)) if np.isfinite(c) and np.isfinite(d) else np.nan
    return out


def elbow(v):
    """Index (1-based count) of the elbow of a decreasing curve: largest distance to the line joining its ends."""
    v = np.sort(np.abs(np.asarray(v, dtype=float)[np.isfinite(v)]))[::-1]
    if len(v) < 3:
        return len(v)
    x = np.arange(len(v), dtype=float)
    x1, y1, x2, y2 = 0.0, v[0], x[-1], v[-1]
    d = np.abs((y2 - y1) * x - (x2 - x1) * v + x2 * y1 - y2 * x1) / np.hypot(y2 - y1, x2 - x1)
    return int(np.argmax(d)) + 1


def _classifiers(seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    out = {"LR": LogisticRegression(C=1.0, max_iter=5000),
           "RF": RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=seed % (2 ** 31), n_jobs=1),
           "SVM": SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=seed % (2 ** 31))}
    try:
        from xgboost import XGBClassifier
        out["XGB"] = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                                   random_state=seed % (2 ** 31), n_jobs=1, verbosity=0, eval_metric="logloss")
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        out["GB"] = HistGradientBoostingClassifier(max_depth=3, random_state=seed % (2 ** 31))
    return out


def _prep(Xtr, Xte):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def perturbation(X, y, mapped_cols, fold_list, fold_scores, rb_train, K, seed, n_null=100, delta=1.0):
    """X: individuals x usable metabolites (log); mapped_cols: column index of each mapped metabolite (list aligned with
    the rxn order used in fold_scores[f][method] dicts, given as list of (col, rxn)); rb_train[f]: training-fold
    rank-biserial of every usable metabolite. Returns per-sample records."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    recs = []
    cols_all = np.array([c for c, _ in mapped_cols])
    for f, (tr, te) in enumerate(fold_list):
        Ztr, Zte = _prep(X[tr], X[te])
        for cname, clf in _classifiers(seed + f).items():
            clf.fit(Ztr, y[tr])
            p0 = clf.predict_proba(Zte)[:, 1]
            s = np.where(y[te] == 1, -1.0, 1.0)                     # controls -> disease direction, cases -> back

            def shifted(cols, signs):
                Z = Zte.copy()
                Z[:, cols] += delta * s[:, None] * signs[None, :]
                return clf.predict_proba(Z)[:, 1] - p0
            for m in METHODS:
                sc = np.array([fold_scores[f][m].get(r, np.nan) for _, r in mapped_cols])
                ok = np.isfinite(sc) & (sc != 0)
                if ok.sum() < K:
                    continue
                order = np.where(ok)[0][np.argsort(-np.abs(sc[ok]), kind="stable")][:K]
                cols, signs = cols_all[order], np.sign(sc[order])
                dp = shifted(cols, signs)
                orc = np.sign(rb_train[f][cols])
                orc = np.where(orc == 0, 1.0, orc)
                dpo = shifted(cols, orc)
                nd = np.array([shifted(cols, rng.choice([-1.0, 1.0], K)) for _ in range(n_null)])
                ns = []
                for _ in range(n_null):
                    pick = rng.choice(len(cols_all), K, replace=False)
                    ns.append(shifted(cols_all[pick], rng.choice([-1.0, 1.0], K)))
                ns = np.array(ns)
                for i in range(len(te)):
                    recs.append({"fold": f, "classifier": cname, "method": m, "case": int(y[te][i]), "p0": p0[i],
                                 "correct_at_baseline": bool((p0[i] >= 0.5) == (y[te][i] == 1)),
                                 "dp_algorithm": dp[i], "dp_oracle": dpo[i], "dp_null_direction_mean": nd[:, i].mean(),
                                 "dp_null_direction_sd": nd[:, i].std(), "dp_null_set_mean": ns[:, i].mean(),
                                 "cross_algorithm": bool((p0[i] + dp[i] >= 0.5) != (p0[i] >= 0.5)),
                                 "cross_null_direction": float(np.mean((p0[i] + nd[:, i] >= 0.5) != (p0[i] >= 0.5))),
                                 "cross_null_set": float(np.mean((p0[i] + ns[:, i] >= 0.5) != (p0[i] >= 0.5)))})
    return pd.DataFrame(recs)


def summarise_perturbation(t, ck):
    rows = []
    for (cname, m, case), g in t.groupby(["classifier", "method", "case"]):
        sign = -1.0 if case == 1 else 1.0                          # expected direction of delta_p
        a = sign * g["dp_algorithm"].values
        nd = sign * g["dp_null_direction_mean"].values
        ns = sign * g["dp_null_set_mean"].values
        o = sign * g["dp_oracle"].values
        from scipy.stats import wilcoxon
        try:
            p_dir = float(wilcoxon(a, nd, alternative="greater").pvalue)
            p_set = float(wilcoxon(a, ns, alternative="greater").pvalue)
        except Exception:
            p_dir = p_set = np.nan
        cc = g[g["correct_at_baseline"]]
        rows.append({"cohort": ck, "classifier": cname, "method": m, "shifted_group": "cases -> control direction" if case else "controls -> disease direction",
                     "individuals": len(g), "mean_shift_towards_target_algorithm": float(a.mean()),
                     "mean_shift_null_direction": float(nd.mean()), "mean_shift_null_set": float(ns.mean()),
                     "mean_shift_oracle": float(o.mean()), "p_algorithm_vs_direction_null": p_dir, "p_algorithm_vs_set_null": p_set,
                     "share_crossing_algorithm": float(cc["cross_algorithm"].mean()) if len(cc) else np.nan,
                     "share_crossing_null_direction": float(cc["cross_null_direction"].mean()) if len(cc) else np.nan,
                     "share_crossing_null_set": float(cc["cross_null_set"].mean()) if len(cc) else np.nan})
    return pd.DataFrame(rows)


def kcurve(X, y, mapped_cols, fold_list, fold_scores, seed, n_null=100):
    """Out-of-fold AUC of LR on the training-fold top-K metabolites vs random K-sets, for every K in K_GRID."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    cols_all = np.array([c for c, _ in mapped_cols])
    P = len(cols_all)
    ks = [k for k in K_GRID if k <= max(1, P // 2)]
    prep = [_prep(X[tr], X[te]) for tr, te in fold_list]
    rows, elbows = [], {}
    for m in METHODS:
        el = []
        orders = []
        for f in range(len(fold_list)):
            sc = np.array([fold_scores[f][m].get(r, np.nan) for _, r in mapped_cols])
            ok = np.isfinite(sc)
            orders.append(np.where(ok)[0][np.argsort(-np.abs(sc[ok]), kind="stable")])
            el.append(elbow(sc[ok]))
        elbows[m] = int(np.median(el)) if el else np.nan
        for k in ks:
            pr = np.full(len(y), np.nan)
            for f, (tr, te) in enumerate(fold_list):
                if len(orders[f]) < k:
                    continue
                c = cols_all[orders[f][:k]]
                Ztr, Zte = prep[f]
                pr[te] = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr[:, c], y[tr]).predict_proba(Zte[:, c])[:, 1]
            auc = roc_auc_score(y, pr) if np.isfinite(pr).all() else np.nan
            rows.append({"method": m, "k": k, "auc": auc})
    nulls = {}
    for k in ks:
        aucs = []
        for _ in range(n_null):
            c = cols_all[rng.choice(P, k, replace=False)]
            pr = np.full(len(y), np.nan)
            for f, (tr, te) in enumerate(fold_list):
                Ztr, Zte = prep[f]
                pr[te] = LogisticRegression(C=1.0, max_iter=5000).fit(Ztr[:, c], y[tr]).predict_proba(Zte[:, c])[:, 1]
            aucs.append(roc_auc_score(y, pr))
        nulls[k] = np.array(aucs)
    out = pd.DataFrame(rows)
    out["null_median"] = out["k"].map(lambda k: float(np.median(nulls[k])))
    out["null_q025"] = out["k"].map(lambda k: float(np.percentile(nulls[k], 2.5)))
    out["null_q975"] = out["k"].map(lambda k: float(np.percentile(nulls[k], 97.5)))
    out["p_vs_random"] = [float((1 + np.sum(nulls[k] >= a - 1e-12)) / (1.0 + len(nulls[k]))) if np.isfinite(a) else np.nan
                          for k, a in zip(out["k"], out["auc"])]
    out["auc_gain_over_random_median"] = out["auc"] - out["null_median"]
    out["elbow_k"] = out["method"].map(elbows)
    return out
