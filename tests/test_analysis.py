from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bike_forecast.analysis import (
    add_relative_degradation,
    build_ablation_feature_sets,
    build_robustness_perturbations,
    evaluate_error_slices,
)
from bike_forecast.features import MODEL_FEATURE_COLUMNS, WEATHER_FEATURE_COLUMNS


def test_declared_ablation_and_robustness_feature_sets_are_exact() -> None:
    feature_sets = build_ablation_feature_sets(MODEL_FEATURE_COLUMNS)

    assert list(feature_sets) == [
        "full",
        "no_recent_lags",
        "no_history",
        "no_weather",
        "calendar_weather_only",
    ]
    assert not {"cnt_lag_1", "cnt_lag_2", "cnt_lag_3"}.intersection(
        feature_sets["no_recent_lags"]
    )
    assert not any(column.startswith("cnt_") for column in feature_sets["no_history"])
    assert not set(WEATHER_FEATURE_COLUMNS).intersection(feature_sets["no_weather"])
    assert feature_sets["no_history"] == feature_sets["calendar_weather_only"]

    perturbations = build_robustness_perturbations(MODEL_FEATURE_COLUMNS)
    assert perturbations["lag1_nan"] == ["cnt_lag_1"]
    assert perturbations["short_lags_nan"] == [
        "cnt_lag_1",
        "cnt_lag_2",
        "cnt_lag_3",
    ]
    assert all(
        column.startswith("cnt_") for column in perturbations["all_history_nan"]
    )
    assert perturbations["weather_nan"] == list(WEATHER_FEATURE_COLUMNS)


def test_relative_degradation_uses_consistent_direction_for_r2() -> None:
    results = pd.DataFrame(
        [
            {
                "scenario": "full",
                "mae": 10.0,
                "rmse": 20.0,
                "rmsle": 0.2,
                "r2": 0.8,
                "wape": 0.1,
            },
            {
                "scenario": "perturbed",
                "mae": 12.0,
                "rmse": 22.0,
                "rmsle": 0.22,
                "r2": 0.72,
                "wape": 0.11,
            },
        ]
    )

    output = add_relative_degradation(results, baseline_scenario="full")

    reference = output.iloc[0]
    changed = output.iloc[1]
    for metric in ("mae", "rmse", "rmsle", "r2", "wape"):
        assert reference[f"{metric}_degradation_pct_vs_full"] == 0.0
        assert changed[f"{metric}_degradation_pct_vs_full"] == pytest.approx(
            10.0 if metric != "mae" else 20.0
        )


def test_error_slices_report_metrics_bias_and_complete_counts() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2012-11-01 00:00",
                    "2012-11-01 01:00",
                    "2012-12-01 00:00",
                    "2012-12-01 01:00",
                ]
            ),
            "workingday": [1, 1, 0, 0],
            "weathersit": [1, 2, 1, 2],
        }
    )
    actual = np.array([10.0, 20.0, 30.0, 40.0])
    predicted = np.array([12.0, 18.0, 33.0, 36.0])

    slices = evaluate_error_slices(frame, actual, predicted)

    assert set(slices["slice_dimension"]) == {
        "hour",
        "workingday",
        "weathersit",
        "month",
    }
    assert int(slices["count"].sum()) == 4 * len(frame)
    month_11 = slices.loc[
        (slices["slice_dimension"] == "month") & (slices["slice_value"] == "11")
    ].iloc[0]
    assert month_11["mae"] == pytest.approx(2.0)
    assert month_11["rmse"] == pytest.approx(2.0)
    assert month_11["wape"] == pytest.approx(4.0 / 30.0)
    assert month_11["bias"] == pytest.approx(0.0)
    assert month_11["count"] == 2
