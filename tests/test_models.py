from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor

from bike_forecast.models import (
    build_point_model_candidates,
    build_quantile_models,
    build_ridge_model,
    naive_baseline_predictions,
    PredictionOffsetRegressor,
    predict_interval,
    predict_nonnegative,
)
from bike_forecast.train import finite_sample_conformal_offset


def test_naive_baselines_use_only_lag_features() -> None:
    frame = pd.DataFrame(
        {
            "cnt": [999.0, 999.0],
            "cnt_lag_1": [-1.0, 11.0],
            "cnt_lag_24": [20.0, 30.0],
            "cnt_lag_168": [40.0, 50.0],
        }
    )
    predictions = naive_baseline_predictions(frame)

    assert list(predictions) == [
        "naive_lag1",
        "naive_lag24",
        "naive_lag168",
        "naive_blend",
    ]
    assert predictions.loc[0, "naive_lag1"] == 0.0
    assert predictions.loc[1, "naive_blend"] == pytest.approx(36.2)


def test_ridge_pipeline_handles_scaling_missing_values_and_clips() -> None:
    X = pd.DataFrame({"a": [0.0, 1.0, np.nan, 3.0], "b": [1, 2, 3, 4]})
    y = np.array([0.0, 2.0, 4.0, 8.0])
    model = build_ridge_model(alpha=1.0)
    model.fit(X, y)
    predictions = predict_nonnegative(model, X)
    assert predictions.shape == (4,)
    assert np.all(predictions >= 0)


def test_candidate_search_has_ridge_and_poisson_histogram_models() -> None:
    candidates = build_point_model_candidates(
        {"point_model": {"max_iter": 20}}, quick=True
    )
    assert any(name.startswith("ridge_") for name in candidates)
    hist_models = [
        model
        for name, model in candidates.items()
        if name.startswith("histgb_")
    ]
    assert len(hist_models) == 1
    assert isinstance(hist_models[0], HistGradientBoostingRegressor)
    assert hist_models[0].loss == "poisson"


def test_quantile_models_fit_and_return_ordered_nonnegative_interval() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 3))
    y = rng.poisson(np.exp(0.2 * X[:, 0]) + 2.0)
    lower, upper = build_quantile_models({"max_iter": 15}, quick=True)
    lower.fit(X, y)
    upper.fit(X, y)
    low_prediction, high_prediction = predict_interval(lower, upper, X[:10])
    assert np.all(low_prediction >= 0)
    assert np.all(high_prediction >= low_prediction)


def test_quantile_configuration_is_validated() -> None:
    with pytest.raises(ValueError, match="0 < lower < upper < 1"):
        build_quantile_models(lower_quantile=0.95, upper_quantile=0.05)


def test_prediction_offset_regressor_persists_conformal_correction() -> None:
    X = np.arange(8, dtype=float).reshape(-1, 1)
    y = np.full(8, 10.0)
    base = DummyRegressor(strategy="constant", constant=10.0).fit(X, y)

    lower = PredictionOffsetRegressor(base, offset=-3.0)
    upper = PredictionOffsetRegressor(base, offset=4.0)

    assert np.array_equal(lower.predict(X[:2]), [7.0, 7.0])
    assert np.array_equal(upper.predict(X[:2]), [14.0, 14.0])


def test_finite_sample_conformal_offset_uses_corrected_order_statistic() -> None:
    offset, level = finite_sample_conformal_offset(
        np.arange(10, dtype=float), target_coverage=0.8
    )
    # ceil((10 + 1) * .8) = the ninth (one-indexed) score.
    assert level == pytest.approx(0.9)
    assert offset == 8.0
