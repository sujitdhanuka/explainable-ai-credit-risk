"""Altman Z-score baseline, logistic regression and XGBoost."""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBClassifier


def altman_z(df):
    """Altman (1968), with book equity standing in for market equity."""
    return (1.2 * df["Attr3"] + 1.4 * df["Attr6"] + 3.3 * df["Attr7"]
            + 0.6 * df["Attr8"] + 1.0 * df["Attr9"])


def logistic():
    # Ratios have extreme tails, so they are mapped to normal scores first.
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                         QuantileTransformer(output_distribution="normal", random_state=0),
                         LogisticRegression(max_iter=2000, C=0.1))


def xgboost(seed=42, n_jobs=4):
    """Missing ratios are left as NaN; XGBoost learns a direction for them."""
    return XGBClassifier(n_estimators=1500, learning_rate=0.05, max_depth=5, subsample=0.8,
                         colsample_bytree=0.5, min_child_weight=3, eval_metric="aucpr",
                         early_stopping_rounds=75, tree_method="hist",
                         random_state=seed, n_jobs=n_jobs)


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return thresholds[np.argmax(f1[:-1])]


def score(y, p, threshold, probabilistic=True):
    pred = p >= threshold
    out = {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
           "precision": precision_score(y, pred), "recall": recall_score(y, pred),
           "f1": f1_score(y, pred)}
    if probabilistic:
        out["brier"] = brier_score_loss(y, p)
    return out
