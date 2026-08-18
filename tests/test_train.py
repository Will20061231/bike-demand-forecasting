from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from bike_forecast.features import MODEL_FEATURE_COLUMNS
from bike_forecast.inference import validate_artifact
from bike_forecast.train import (
    make_calendar_time_series_split,
    prepare_feature_table,
    train_feature_table,
)


def _synthetic_feature_table(hours: int = 24 * 20) -> pd.DataFrame:
    timestamps = pd.date_range("2012-01-01", periods=hours, freq="h")
    target = 40.0 + 15.0 * np.sin(2.0 * np.pi * timestamps.hour / 24.0)
    frame = pd.DataFrame({"timestamp": timestamps, "cnt": target})
    for index, column in enumerate(MODEL_FEATURE_COLUMNS):
        if column == "hour":
            frame[column] = timestamps.hour.astype(float)
        elif column == "day_of_week":
            frame[column] = timestamps.dayofweek.astype(float)
        elif column.startswith("cnt_lag_"):
            lag = int(column.rsplit("_", 1)[1])
            frame[column] = pd.Series(target).shift(lag).bfill().to_numpy()
        else:
            frame[column] = float(index % 7) / 7.0
    return frame


def test_calendar_split_uses_clock_boundaries_despite_missing_rows() -> None:
    timestamps = pd.date_range("2012-01-01", periods=24 * 8, freq="h").delete(
        [30, 31, 100]
    )
    splitter = make_calendar_time_series_split(
        timestamps, n_splits=2, test_days=2, gap_hours=1
    )
    folds = list(splitter.split(np.zeros((len(timestamps), 1))))

    expected_starts = [pd.Timestamp("2012-01-05"), pd.Timestamp("2012-01-07")]
    for (train_index, validation_index), expected_start in zip(
        folds, expected_starts, strict=True
    ):
        validation_times = timestamps[validation_index]
        assert validation_times.min() >= expected_start
        assert validation_times.max() < expected_start + pd.Timedelta(days=2)
        assert timestamps[train_index].max() < expected_start - pd.Timedelta(hours=1)


def test_prepare_feature_table_retains_missing_predictors() -> None:
    frame = _synthetic_feature_table(48)
    frame.loc[20, MODEL_FEATURE_COLUMNS[0]] = np.nan

    cleaned, audit = prepare_feature_table(frame, MODEL_FEATURE_COLUMNS)

    assert len(cleaned) == len(frame)
    assert np.isnan(cleaned.loc[20, MODEL_FEATURE_COLUMNS[0]])
    assert audit["missing_predictors_retained"] is True


def test_quick_training_writes_semantic_artifact_and_generic_interval_columns(
    tmp_path: Path,
) -> None:
    result = train_feature_table(
        _synthetic_feature_table(),
        project_root=tmp_path,
        config={
            "test_days": 2,
            "cv_splits": 2,
            "cv_test_days": 2,
            "cv_gap_hours": 1,
            "interval": {"lower_quantile": 0.10, "upper_quantile": 0.80},
        },
        data_audit={"archive_sha256": "a" * 64},
        quick=True,
    )

    artifact_path = tmp_path / "artifacts" / "bike_demand_forecast.joblib"
    artifact = validate_artifact(joblib.load(artifact_path))
    predictions = pd.read_csv(tmp_path / "outputs" / "test_predictions.csv")

    assert artifact["metadata"]["feature_schema_version"] == "bike_forecast_v1"
    assert "lower_prediction" in predictions
    assert "upper_prediction" in predictions
    assert "lower_0_05" not in predictions
    assert result["metrics"]["evaluation_disclosure"][
        "aggregate_results_informed_project_iteration"
    ] is True
