# Explainable AI for Credit Risk

[![tests](https://github.com/sujitdhanuka/explainable-ai-credit-risk/actions/workflows/tests.yml/badge.svg)](https://github.com/sujitdhanuka/explainable-ai-credit-risk/actions/workflows/tests.yml)

Predicts company bankruptcy from 64 financial ratios, explains each prediction with SHAP, then **tests whether the explanations hold up**.

![SHAP summary](results/shap_summary.png)

## Performance

8,601 held-out statements, 417 of them from firms that went bankrupt. Thresholds were chosen on a separate validation set.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Altman Z-score < 1.81 | 0.675 | 0.106 | 0.10 | 0.50 | 0.17 |
| Logistic regression | 0.890 | 0.472 | 0.48 | 0.57 | 0.52 |
| XGBoost | 0.978 | 0.855 | 0.85 | 0.72 | 0.78 |

**Treat the pooled scores as optimistic.** The data has no firm identifier, so one firm may appear in several yearly files and reach both train and test. Training within a single file avoids this. It gives ROC-AUC of 0.93 to 0.96 and PR-AUC of 0.67 to 0.77 ([table](results/single_horizon.csv)), though part of that drop comes from having less training data.

## Paper

[Bankruptcy Prediction Using Financial Ratios and Explainable Machine Learning](paper/paper.pdf) covers the data, method, results and limitations ([LaTeX source](paper/paper.tex)).

## Can the explanations be trusted?

| Check | Question | Result |
|---|---|---|
| Additivity | Do SHAP values sum to the model's output? | Yes, within 0.00002 log-odds |
| Stability | Do refits with new seeds rank the ratios alike? | Yes, mean rank correlation 0.97 |
| Deletion | Does blanking the top ratios lower the risk score? | 0.82 to 0.14 after 4 ratios, against 0.70 for random ones |

![Deletion test](results/deletion_test.png)

### One firm, explained

The highest-risk firm in the test set that did go bankrupt. Weak liquid assets relative to short-term debt add the most risk.

![SHAP waterfall](results/shap_waterfall.png)

`reason_codes()` turns this into the short list of adverse factors that a credit decision would need.

## Data traps handled here

- **Row order gives away the answer.** Every bankrupt firm sits at the end of its file, so a stray index column becomes a near-perfect feature.
- **401 repeated statements** are removed, since copies could land in both train and test.
- **Missing values carry signal.** They stay missing instead of being filled with zero, and several of the strongest SHAP effects come from missing ratios.

## Run it

```sh
pip install -r requirements.txt
pytest
export PYTHONPATH=.
python scripts/run.py
python scripts/check_horizons.py
```

The data is included in `data/`. `scripts/download_data.py` fetches a fresh copy from UCI.

## Notebooks

The original exploratory work, kept as a record. The scripts above supersede its results.

| Notebook | Contents |
|---|---|
| [Bankruptcy](Notebook/Bankruptcy.ipynb) | Main exploration: missing values, derived ratios, Altman Z-score and XGBoost |
| [Bankruptcy_first_version](Notebook/Bankruptcy_first_version.ipynb) | Earlier version, with a grid search that takes a long time to run |
| [ratio_groups](Notebook/ratio_groups.ipynb) | Splits the ratios into two groups and writes them to `data/ratio_groups/` |
| [Pycaret_explainable_AI](Notebook/Pycaret_explainable_AI.ipynb) | Data exploration, Altman baseline, PyCaret models and SHAP plots |
| [RFE_IQR_clipping](Notebook/RFE_IQR_clipping.ipynb) | Feature selection and outlier clipping |
| [SMOTE-ing](Notebook/SMOTE-ing.ipynb) | Oversampling the bankrupt class |

Some need extra packages such as PyCaret, and the PyCaret notebook has the row-order trap described above: `reset_index()` adds the row number as a column.

## Limitations

- SHAP explains the model, not the causes of bankruptcy.
- Many ratios are correlated, so credit can be split between near-duplicates.
- The deletion test uses blanked ratios, which can create unrealistic firms.
- The data covers Polish firms from 2000 to 2013 and may not transfer elsewhere.

## Data

[Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data), UCI Machine Learning Repository, CC BY 4.0. Zięba, Tomczak and Tomczak (2016), *Ensemble boosted trees with synthetic features generation in application to bankruptcy prediction*.

`data/taiwan_bankruptcy.csv` is a second dataset, not used by the code yet: [Taiwanese Bankruptcy Prediction](https://archive.ics.uci.edu/dataset/572/taiwanese+bankruptcy+prediction), UCI Machine Learning Repository, CC BY 4.0, 6,819 firms with 95 ratios.

## Related

[Financial-Models](https://github.com/sujitdhanuka/Financial-Models) · [portfolio-optimisation](https://github.com/sujitdhanuka/portfolio-optimisation)
