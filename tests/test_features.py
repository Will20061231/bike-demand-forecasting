from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bike_forecast.data import PROHIBITED_FEATURE_COLUMNS
from bike_forecast.features import (
    MODEL_FEATURE_COLUMNS,
    WEATHER_FEATURE_COLUMNS,
    build_feature_row,
    build_feature_table,
)


def _weather(value: float = 0.5) -> dict[str, float]:
    return {
        "season": 1,
        "holiday": 0,
        "workingday": 1,
        "weathersit": 1,
        "temp": value,
        "atemp": value + 0.05,
        "hum": 0.7,
        "windspeed": 0.1,
    }


def _frame(timestamps: pd.DatetimeIndex, counts: list[float]) -> pd.DataFrame:
    rows = []
    for timestamp, count in zip(timestamps, counts, strict=True):
        rows.append({"timestamp": timestamp, "cnt": count, **_weather()})
    return pd.DataFrame(rows)


def test_model_feature_allowlist_explicitly_excludes_leakage() -> None:
    assert not set(PROHIBITED_FEATURE_COLUMNS).intersection(MODEL_FEATURE_COLUMNS)
    assert "casual" not in MODEL_FEATURE_COLUMNS
    assert "registered" not in MODEL_FEATURE_COLUMNS
    assert "cnt" not in MODEL_FEATURE_COLUMNS


def test_missing_hour_is_reindexed_and_lags_use_exact_clock_offsets() -> None:
    timestamps = pd.DatetimeIndex(
        ["2024-01-01 00:00", "2024-01-01 02:00", "2024-01-01 03:00"]
    )
    table = build_feature_table(_frame(timestamps, [10.0, 30.0, 40.0])).set_index(
        "timestamp"
    )

    assert table.index.equals(pd.date_range(timestamps.min(), timestamps.max(), freq="h"))
    assert np.isnan(table.loc["2024-01-01 01:00", "cnt"])
    assert np.isnan(table.loc["2024-01-01 02:00", "cnt_lag_1"])
    assert table.loc["2024-01-01 02:00", "cnt_lag_2"] == 10.0
    assert table.loc["2024-01-01 03:00", "cnt_lag_1"] == 30.0
    assert table.loc["2024-01-01 02:00", "cnt_rolling_mean_24"] == 10.0


def test_target_features_never_use_current_or_future_counts() -> None:
    timestamps = pd.date_range("2024-02-01", periods=200, freq="h")
    original = _frame(timestamps, list(np.arange(200, dtype=float)))
    changed = original.copy()
    pivot = 175
    changed.loc[pivot:, "cnt"] = 1_000_000.0

    original_features = build_feature_table(original).set_index("timestamp")
    changed_features = build_feature_table(changed).set_index("timestamp")
    target_derived = [column for column in MODEL_FEATURE_COLUMNS if column.startswith("cnt_")]

    pd.testing.assert_series_equal(
        original_features.loc[timestamps[pivot], target_derived],
        changed_features.loc[timestamps[pivot], target_derived],
    )
    # The changed target first becomes visible exactly one hour later via lag 1.
    assert (
        original_features.loc[timestamps[pivot + 1], "cnt_lag_1"]
        != changed_features.loc[timestamps[pivot + 1], "cnt_lag_1"]
    )


def test_rolling_windows_end_at_t_minus_one_on_complete_hour_axis() -> None:
    timestamps = pd.date_range("2024-03-01", periods=30, freq="h")
    counts = list(np.arange(1, 31, dtype=float))
    table = build_feature_table(_frame(timestamps, counts)).set_index("timestamp")
    current = timestamps[24]

    assert table.loc[current, "cnt_rolling_mean_24"] == pytest.approx(
        np.mean(np.arange(1, 25, dtype=float))
    )
    assert table.loc[current, "cnt_rolling_std_24"] == pytest.approx(
        np.std(np.arange(1, 25, dtype=float), ddof=0)
    )
    assert table.loc[current, "cnt_lag_24"] == 1.0


def test_feature_row_matches_batch_features_with_missing_hours() -> None:
    timestamp = pd.Timestamp("2024-01-08 12:00")
    full_history = pd.date_range(timestamp - pd.Timedelta(hours=168), timestamp, freq="h")
    frame = _frame(full_history, list(np.arange(len(full_history), dtype=float)))
    # Remove t-2: exact lag 2 must be NaN in both online and batch paths.
    frame = frame.loc[frame["timestamp"] != timestamp - pd.Timedelta(hours=2)].copy()
    batch = build_feature_table(frame).set_index("timestamp").loc[timestamp]

    history = frame.loc[frame["timestamp"] < timestamp, ["timestamp", "cnt"]]
    online = build_feature_row(timestamp, _weather(), history).iloc[0]

    pd.testing.assert_series_equal(
        online.loc[list(MODEL_FEATURE_COLUMNS)],
        batch.loc[list(MODEL_FEATURE_COLUMNS)],
        check_names=False,
    )
    assert np.isnan(online["cnt_lag_2"])


def test_feature_row_rejects_future_history_and_leakage_fields() -> None:
    timestamp = pd.Timestamp("2024-04-01 10:00")
    with pytest.raises(ValueError, match="only timestamps before"):
        build_feature_row(
            timestamp,
            _weather(),
            [(timestamp - pd.Timedelta(hours=1), 10), (timestamp, 20)],
        )

    leaking_weather = {**_weather(), "registered": 999}
    with pytest.raises(ValueError, match="forbidden"):
        build_feature_row(timestamp, leaking_weather, [])


def test_feature_table_requires_all_current_weather_fields() -> None:
    frame = _frame(pd.date_range("2024-01-01", periods=2, freq="h"), [1.0, 2.0])
    frame = frame.drop(columns=[WEATHER_FEATURE_COLUMNS[-1]])
    with pytest.raises(KeyError, match="windspeed"):
        build_feature_table(frame)
