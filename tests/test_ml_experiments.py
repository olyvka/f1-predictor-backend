"""
Стенд експериментів (app/ml/experiments.py): Cfg() за замовчуванням має
відтворювати продакшен-модель (app.ml.train.fit_bundle) точно - інакше
різниця "варіант - поточна модель" у звіті змішувала б ефект варіанта з
відмінністю самих реалізацій. Плюс перевірки метрик і маскування.
"""
import numpy as np
import pandas as pd
import pytest

from app.ml import experiments as ex
from app.ml.train import QUALI_FEATURES, _predict_two_stage_internal, fit_bundle


def test_per_race_metrics_on_a_known_ordering():
    df = pd.DataFrame({
        "raceId": [1] * 5, "year": [2024] * 5, "driverId": [10, 11, 12, 13, 14],
        "positionOrder": [1, 2, 3, 4, 5],
        "score": [2.0, 1.0, 3.0, 4.0, 5.0],  # P1 і P2 переставлені
    })
    m = ex.per_race(df, "score").iloc[0]
    assert m["mae"] == pytest.approx(0.4)
    assert m["podium"] == 1.0 and m["top1"] == 0.0
    assert m["spearman"] == pytest.approx(0.9)


def test_paired_bootstrap_flags_only_consistent_differences():
    races = np.arange(200)
    a = pd.DataFrame({"raceId": races, **{k: 0.5 for k in ex.METRICS}})
    b = a.copy()
    b["mae"] = 0.4  # стабільно на 0.1 менше
    out = ex.paired_bootstrap(a, b, n_boot=500)
    assert out["mae"][0] == pytest.approx(0.1) and out["mae"][3] is True
    assert out["spearman"][3] is False


def test_mask_quali_empties_exactly_the_quali_features():
    row = pd.DataFrame({c: [1.0] for c in QUALI_FEATURES} | {"driver_avg_pos_5": [7.0]})
    m = ex.mask_quali(row)
    assert m["driver_avg_pos_5"].iloc[0] == 7.0
    assert m["progressed_to_q3"].iloc[0] == 0 and m["grid_penalty"].iloc[0] == 0.0
    for c in QUALI_FEATURES - {"progressed_to_q3", "grid_penalty"}:
        assert np.isnan(m[c].iloc[0])


@pytest.mark.integration
def test_default_cfg_reproduces_production_model():
    from app.ml.dataset import get_dataset

    ds = get_dataset()
    dm = ds.df_model
    year = 2024
    train, val, test = dm[dm["year"] <= year - 2], dm[dm["year"] == year - 1], dm[dm["year"] == year]

    bundle = fit_bundle(ds, train, val)
    assert bundle.use_dnf is False  # стенд не тренує DNF-класифікатор - див. docstring модуля
    prod = _predict_two_stage_internal(ds, bundle.dnf_clf, bundle.ranker, bundle.xgb_reg,
                                       test, bundle.best_alpha, bundle.use_dnf)
    pred, alpha = ex.fit_predict(list(ds.features), list(ds.categorical), train, val, test, ex.Cfg())

    assert alpha == bundle.best_alpha
    np.testing.assert_allclose(pred["expected"].to_numpy(), prod["expected_pos"].to_numpy(), rtol=0, atol=1e-6)
