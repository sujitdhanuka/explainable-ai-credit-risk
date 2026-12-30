"""Train on one yearly file at a time.

The data has no firm identifier, so one firm may appear in several files and end up
on both sides of the pooled split. Working within a single file avoids that.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from xaicredit.data import RATIOS, load
from xaicredit.model import xgboost

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=ROOT / "data")
args = ap.parse_args()

rows = []
for h, part in load(args.data).groupby("horizon"):
    train, rest = train_test_split(part, test_size=0.4, stratify=part["class"], random_state=42)
    valid, test = train_test_split(rest, test_size=0.5, stratify=rest["class"], random_state=42)
    m = xgboost().fit(train[RATIOS], train["class"], eval_set=[(valid[RATIOS], valid["class"])], verbose=False)
    p = m.predict_proba(test[RATIOS])[:, 1]
    rows.append({"horizon_years": h, "test_rows": len(test), "bankrupt": int(test["class"].sum()),
                 "roc_auc": roc_auc_score(test["class"], p), "pr_auc": average_precision_score(test["class"], p)})
out = pd.DataFrame(rows).round(3)
out.to_csv(ROOT / "results/single_horizon.csv", index=False)
print(out.to_string(index=False))
