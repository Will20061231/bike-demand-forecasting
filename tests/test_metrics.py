from __future__ import annotations

import numpy as np
import pytest

from bike_forecast.metrics import (
    clip_nonnegative,
    interval_metrics,
    normalize_prediction_interval,
    regression_metrics,
)


def test_regression_metrics_match_hand_calculation() -> None:
    actual = np.array([0.0, 1.0, 3.0])
    predicted = np.array([0.0, 2.0, 2.0])

    metrics = regression_metrics(actual, predicted)

    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics["rmsle"] == pytest.approx(
        np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2))
    )
    assert metrics["wape"] == pytest.approx(0.5)
    assert metrics["r2"] == pytest.approx(0.5714285714285714)


def test_negative_predictions_are_clipped_for_count_metrics() -> None:
    actual = np.array([0.0, 2.0])
    predicted = np.array([-10.0, 2.0])
    assert np.array_equal(clip_nonnegative(predicted), [0.0, 2.0])
    assert regression_metrics(actual, predicted)["mae"] == 0.0


def test_interval_metrics_are_inclusive_and_repair_crossing() -> None:
    actual = np.array([1.0, 5.0, 9.0])
    lower = np.array([1.0, 6.0, 12.0])
    upper = np.array([2.0, 4.0, 8.0])

    low, high = normalize_prediction_interval(lower, upper)
    assert np.array_equal(low, [1.0, 4.0, 8.0])
    assert np.array_equal(high, [2.0, 6.0, 12.0])
    values = interval_metrics(actual, lower, upper)
    assert values["coverage"] == 1.0
    assert values["mean_width"] == pytest.approx(7 / 3)


def test_metrics_reject_nonfinite_or_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="same number"):
        regression_metrics([1, 2], [1])
    with pytest.raises(ValueError, match="NaN"):
        regression_metrics([1, np.nan], [1, 2])


def test_wape_and_r2_are_undefined_for_all_zero_constant_target() -> None:
    metrics = regression_metrics([0, 0], [0, 0])
    assert np.isnan(metrics["wape"])
    assert np.isnan(metrics["r2"])
