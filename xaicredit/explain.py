"""SHAP explanations, plus checks on whether they can be trusted."""
import textwrap

import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from .features import RATIO_NAMES

# Attr5 is too long for a chart label.
CHART_NAMES = {**RATIO_NAMES, "Attr5": "net quick assets in days of operating costs"}


def shap_values(model, X) -> shap.Explanation:
    """Exact TreeSHAP values in log-odds units."""
    ex = shap.TreeExplainer(model)(X)
    ex.feature_names = [textwrap.fill(CHART_NAMES.get(c, c), 44) for c in X.columns]
    return ex


def additivity_error(model, X, ex) -> float:
    """Largest gap between the model margin and base value plus SHAP values."""
    margin = model.predict(X, output_margin=True)
    return float(np.abs(ex.base_values + ex.values.sum(axis=1) - margin).max())


def global_importance(ex, columns) -> pd.Series:
    return pd.Series(np.abs(ex.values).mean(axis=0), index=columns).sort_values(ascending=False)


def reason_codes(ex, row: int, columns, k=4) -> pd.DataFrame:
    """The k ratios that raise this firm's predicted risk the most."""
    values = pd.Series(ex.values[row], index=columns)
    top = values[values > 0].nlargest(k)
    return pd.DataFrame({"ratio": [RATIO_NAMES.get(c, c) for c in top.index],
                         "value": [ex.data[row][columns.get_loc(c)] for c in top.index],
                         "log_odds": top.to_numpy()})


def deletion_curve(model, X, order, steps) -> list[float]:
    """Mean predicted risk after blanking the first k ratios in each row's `order`."""
    out = []
    for k in steps:
        Z = X.to_numpy(dtype=float, copy=True)
        np.put_along_axis(Z, order[:, :k], np.nan, axis=1)
        out.append(float(model.predict_proba(pd.DataFrame(Z, columns=X.columns))[:, 1].mean()))
    return out


def rank_stability(importances: list[pd.Series]) -> float:
    """Mean pairwise Spearman correlation of importance across refitted models."""
    m = pd.concat(importances, axis=1).to_numpy()
    n = m.shape[1]
    return float(np.mean([spearmanr(m[:, i], m[:, j])[0] for i in range(n) for j in range(i + 1, n)]))
