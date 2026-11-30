"""Additional, model-based references of which metabolites separate cases from controls (metabolomics only).

shap_logistic  signed mean |SHAP| of an L2 logistic regression (standardised log-metabolites; C chosen by inner
               5-fold CV); sign = sign of the coefficient (positive = higher in cases). LinearExplainer, interventional.
shap_forest    mean |SHAP| of a random forest (500 trees; TreeExplainer), unsigned.
rfe_logistic   recursive feature elimination with the same logistic regression, one feature removed per step;
               importance = (n_features - rank + 1) / n_features, so 1 = last feature to be eliminated. Unsigned.
All three are fitted on all samples of a cohort (they describe the cohort; they are not used to predict anything),
with missing values imputed by the feature median. Their out-of-fold AUC is reported so that a weak classifier,
whose importances carry little information, can be recognised."""
from __future__ import print_function
import logging
import numpy as np
import pandas as pd
LOG = logging.getLogger("gembench")


def _prep(Xl, cols):
    X = Xl[cols].astype(float)
    X = X.fillna(X.median())
    X = X.loc[:, X.std(ddof=1) > 0]
    Z = (X - X.mean()) / X.std(ddof=1)
    return Z


def add_references(ref, Xl, y, seed, n_jobs=1):
    from sklearn.linear_model import LogisticRegressionCV, LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_selection import RFE
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    cols = list(ref.loc[ref["usable"], "measured_name"])
    Z = _prep(Xl, cols)
    yy = np.asarray(y, dtype=int)
    info = {"n_features": Z.shape[1]}
    for c in ("shap_logistic", "shap_forest", "rfe_logistic"):
        ref[c] = np.nan
    if Z.shape[1] < 3 or min(yy.sum(), (1 - yy).sum()) < 5:
        LOG.warning("ML references skipped (too few features or samples)")
        return ref, info
    folds = min(10, int(min(yy.sum(), (1 - yy).sum())))
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed % (2 ** 31))
    lr_cv = LogisticRegressionCV(Cs=np.logspace(-3, 2, 12), cv=cv, penalty="l2", scoring="roc_auc", max_iter=5000,
                                 n_jobs=1).fit(Z.values, yy)
    C = float(lr_cv.C_[0])
    lr = LogisticRegression(C=C, max_iter=5000).fit(Z.values, yy)
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, random_state=seed % (2 ** 31), n_jobs=n_jobs).fit(Z.values, yy)
    info["C_logistic"] = C
    try:
        info["cv_auc_logistic"] = float(roc_auc_score(yy, cross_val_predict(LogisticRegression(C=C, max_iter=5000), Z.values, yy,
                                                                                cv=cv, method="predict_proba")[:, 1]))
        info["cv_auc_forest"] = float(roc_auc_score(yy, cross_val_predict(
            RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=seed % (2 ** 31), n_jobs=n_jobs),
            Z.values, yy, cv=cv, method="predict_proba")[:, 1]))
    except Exception as e:
        LOG.warning("cross-validated AUC failed: %s", e)
    import shap
    sv_lr = shap.LinearExplainer(lr, Z.values).shap_values(Z.values)
    sv_lr = np.asarray(sv_lr)
    imp_lr = np.abs(sv_lr).mean(axis=0) * np.sign(lr.coef_[0])
    sv_rf = shap.TreeExplainer(rf).shap_values(Z.values)
    if isinstance(sv_rf, list):
        sv_rf = sv_rf[1]
    sv_rf = np.asarray(sv_rf)
    if sv_rf.ndim == 3:
        sv_rf = sv_rf[:, :, 1]
    imp_rf = np.abs(sv_rf).mean(axis=0)
    rfe = RFE(LogisticRegression(C=C, max_iter=5000), n_features_to_select=1, step=1).fit(Z.values, yy)
    imp_rfe = (Z.shape[1] - rfe.ranking_ + 1.0) / Z.shape[1]
    m = pd.DataFrame({"shap_logistic": imp_lr, "shap_forest": imp_rf, "rfe_logistic": imp_rfe}, index=Z.columns)
    ref = ref.set_index("measured_name")
    for c in m.columns:
        ref.loc[m.index, c] = m[c]
    ref = ref.reset_index()
    from scipy.stats import spearmanr
    rb = ref.set_index("measured_name").loc[m.index, "rank_biserial"].values
    for c in m.columns:
        a = m[c].values if c == "shap_logistic" else np.abs(m[c].values)
        b = rb if c == "shap_logistic" else np.abs(rb)
        info["spearman_with_rank_biserial_" + c] = float(spearmanr(a, b)[0])
    return ref, info
