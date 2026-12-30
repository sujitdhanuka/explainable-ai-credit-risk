"""Train, evaluate and explain. Writes tables and figures to results/."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from xaicredit import explain, model
from xaicredit.data import RATIOS, load, split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=ROOT / "data")
args = ap.parse_args()

df = load(args.data)
train, valid, test = split(df)
features = RATIOS + ["horizon"]
X, y = {}, {}
for name, part in (("train", train), ("valid", valid), ("test", test)):
    X[name], y[name] = part[features], part["class"]


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=130, bbox_inches="tight")
    plt.close("all")


def fit_xgb(seed):
    return model.xgboost(seed).fit(X["train"], y["train"], eval_set=[(X["valid"], y["valid"])], verbose=False)


# --- Performance: thresholds come from validation, never from test.
rows = []
z = -model.altman_z(test.fillna(0))
rows.append({"model": "Altman Z < 1.81", **model.score(y["test"], z, -1.81, probabilistic=False)})
logit, xgb = model.logistic().fit(X["train"], y["train"]), fit_xgb(42)
for name, m in (("Logistic", logit), ("XGBoost", xgb)):
    t = model.best_f1_threshold(y["valid"], m.predict_proba(X["valid"])[:, 1])
    rows.append({"model": name, **model.score(y["test"], m.predict_proba(X["test"])[:, 1], t)})
perf = pd.DataFrame(rows).round(3)
perf.to_csv(OUT / "performance.csv", index=False)
print(perf.to_string(index=False))

# --- Explanations
ex = explain.shap_values(xgb, X["test"])
importance = explain.global_importance(ex, X["test"].columns)
shap.plots.beeswarm(ex, max_display=12, show=False, plot_size=(11, 7))
save("shap_summary.png")
prob = xgb.predict_proba(X["test"])[:, 1]
row = int(np.argmax(np.where(y["test"] == 1, prob, -1)))
shap.plots.waterfall(ex[row], max_display=10, show=False)
save("shap_waterfall.png")
explain.reason_codes(ex, row, X["test"].columns).round(3).to_csv(OUT / "reason_codes.csv", index=False)

# --- Can the explanations be trusted?
flagged = np.argsort(-prob)[:300]
Xf, steps = X["test"].iloc[flagged], [0, 1, 2, 4, 8, 16, 32]
by_shap = np.argsort(-ex.values[flagged], axis=1)
rng = np.random.default_rng(0)
by_chance = np.array([rng.permutation(len(features)) for _ in flagged])
curves = {"SHAP order": explain.deletion_curve(xgb, Xf, by_shap, steps),
          "Random order": explain.deletion_curve(xgb, Xf, by_chance, steps)}
plt.figure(figsize=(7, 4))
for (name, c), color in zip(curves.items(), ["#2a78d6", "#8a8f98"]):
    plt.plot(steps, c, marker="o", label=name, color=color)
plt.xlabel("Ratios blanked per firm")
plt.ylabel("Mean predicted risk")
plt.title("Deletion test on the 300 riskiest test firms")
plt.legend(frameon=False)
plt.gca().spines[["top", "right"]].set_visible(False)
save("deletion_test.png")

refits = [importance] + [explain.global_importance(explain.shap_values(fit_xgb(s), X["test"]), features)
                         .reindex(importance.index) for s in (1, 2)]
checks = {"test_rows": len(test), "test_bankrupt": int(y["test"].sum()),
          "additivity_max_error": explain.additivity_error(xgb, X["test"], ex),
          "importance_rank_stability": round(explain.rank_stability(refits), 3),
          "deletion": {"steps": steps, **{k: [round(v, 3) for v in c] for k, c in curves.items()}},
          "top_ratios": [explain.RATIO_NAMES.get(c, c) for c in importance.index[:5]]}
(OUT / "checks.json").write_text(json.dumps(checks, indent=2))
print(json.dumps(checks, indent=2))
