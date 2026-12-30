import numpy as np
import pandas as pd
import pytest

from xaicredit import explain, model
from xaicredit.data import RATIOS, clean, split
from xaicredit.features import RATIO_NAMES


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.normal(size=(1500, 64)), columns=RATIOS)
    d["class"] = (d["Attr1"] + 0.3 * rng.normal(size=1500) < -1).astype(int)
    d["horizon"] = rng.integers(1, 6, 1500)
    return d


@pytest.fixture(scope="module")
def fitted(df):
    train, valid, test = split(df)
    m = model.xgboost().fit(train[RATIOS], train["class"],
                            eval_set=[(valid[RATIOS], valid["class"])], verbose=False)
    return m, test[RATIOS]


def test_names_cover_all_ratios():
    assert list(RATIO_NAMES) == RATIOS


def test_clean_drops_duplicates(df):
    assert len(clean(pd.concat([df, df.head(50)]))) == len(df)


def test_split_is_disjoint_and_stratified(df):
    parts = split(df)
    assert sum(map(len, parts)) == len(set().union(*(p.index for p in parts))) == len(df)
    rates = [p["class"].mean() for p in parts]
    assert max(rates) - min(rates) < 0.02


def test_altman():
    row = pd.DataFrame([dict.fromkeys(["Attr3", "Attr6", "Attr7", "Attr8", "Attr9"], 1.0)])
    assert model.altman_z(row)[0] == pytest.approx(7.5)


def test_shap_is_additive_and_finds_the_true_driver(fitted):
    m, X = fitted
    ex = explain.shap_values(m, X)
    assert explain.additivity_error(m, X, ex) < 1e-2
    assert explain.global_importance(ex, X.columns).index[0] == "Attr1"
    codes = explain.reason_codes(ex, int(m.predict_proba(X)[:, 1].argmax()), X.columns)
    assert codes["ratio"].iloc[0] == RATIO_NAMES["Attr1"]
    assert (codes["log_odds"] > 0).all()


def test_deletion_and_stability(fitted):
    m, X = fitted
    order = np.tile(np.arange(64), (len(X), 1))
    base, _ = explain.deletion_curve(m, X, order, [0, 1])
    assert base == pytest.approx(m.predict_proba(X)[:, 1].mean(), abs=1e-6)
    s = pd.Series(range(5))
    assert explain.rank_stability([s, s]) == pytest.approx(1)
