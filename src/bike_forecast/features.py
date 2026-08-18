"""Leakage-safe features for one-hour-ahead bike-demand forecasting."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
import math
from typing import Any

import numpy as np
import pandas as pd

from bike_forecast.data import PROHIBITED_FEATURE_COLUMNS


TARGET_COLUMN = "cnt"
LAGS: tuple[int, ...] = (1, 2, 3, 24, 48, 72, 168)
ROLLING_WINDOWS: tuple[int, ...] = (24, 168)

CALENDAR_FEATURE_COLUMNS: tuple[str, ...] = (
    "year",
    "month",
    "day",
    "hour",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
    "year_sin",
    "year_cos",
)

WEATHER_FEATURE_COLUMNS: tuple[str, ...] = (
    "season",
    "holiday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
)

LAG_FEATURE_COLUMNS: tuple[str, ...] = tuple(f"cnt_lag_{lag}" for lag in LAGS)
ROLLING_FEATURE_COLUMNS: tuple[str, ...] = tuple(
    column
    for window in ROLLING_WINDOWS
    for column in (f"cnt_rolling_mean_{window}", f"cnt_rolling_std_{window}")
)

MODEL_FEATURE_COLUMNS: tuple[str, ...] = (
    *CALENDAR_FEATURE_COLUMNS,
    *WEATHER_FEATURE_COLUMNS,
    *LAG_FEATURE_COLUMNS,
    *ROLLING_FEATURE_COLUMNS,
)
"""The sole model-input allowlist; target/decomposition columns are absent."""


def _coerce_timestamp(value: Any, *, field_name: str = "timestamp") -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} is not a valid timestamp: {value!r}") from exc
    if pd.isna(timestamp):
        raise ValueError(f"{field_name} cannot be missing")
    if timestamp.tzinfo is not None:
        raise ValueError(f"{field_name} must be timezone-naive local time")
    if timestamp != timestamp.floor("h"):
        raise ValueError(f"{field_name} must be aligned to an exact hour")
    return timestamp


def _calendar_values(index: pd.DatetimeIndex) -> pd.DataFrame:
    hour = index.hour.to_numpy(dtype=float)
    weekday = index.dayofweek.to_numpy(dtype=float)
    day_of_year = index.dayofyear.to_numpy(dtype=float)
    values = pd.DataFrame(index=index)
    values["year"] = index.year.astype(float)
    values["month"] = index.month.astype(float)
    values["day"] = index.day.astype(float)
    values["hour"] = hour
    values["day_of_week"] = weekday
    values["day_of_year"] = day_of_year
    values["is_weekend"] = (weekday >= 5).astype(float)
    values["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    values["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    values["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 7.0)
    values["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 7.0)
    # A 365.2425-day tropical-year period avoids a discontinuity special case
    # while preserving a smooth annual signal across leap years.
    annual_phase = 2.0 * np.pi * (day_of_year - 1.0) / 365.2425
    values["year_sin"] = np.sin(annual_phase)
    values["year_cos"] = np.cos(annual_phase)
    return values


def _target_features(target: pd.Series) -> pd.DataFrame:
    """Create target-derived features using observations strictly before t."""

    output = pd.DataFrame(index=target.index)
    for lag in LAGS:
        output[f"cnt_lag_{lag}"] = target.shift(lag)

    # shift(1) is non-negotiable: at timestamp t the rolling windows end at
    # t-1.  Because callers first reindex to a complete hourly axis, a 24-row
    # window is exactly the preceding 24 clock hours even when observations are
    # missing.  Missing observations are ignored in the summary but never
    # collapse the time axis.
    known_past = target.shift(1)
    for window in ROLLING_WINDOWS:
        rolling = known_past.rolling(window=window, min_periods=1)
        output[f"cnt_rolling_mean_{window}"] = rolling.mean()
        output[f"cnt_rolling_std_{window}"] = rolling.std(ddof=0)
    return output


def _timestamps_from_frame(frame: pd.DataFrame) -> pd.DatetimeIndex:
    if "timestamp" in frame.columns:
        parsed = pd.to_datetime(frame["timestamp"], errors="raise")
    elif {"dteday", "hr"}.issubset(frame.columns):
        dates = pd.to_datetime(frame["dteday"], format="%Y-%m-%d", errors="raise")
        hours = pd.to_numeric(frame["hr"], errors="raise")
        if hours.isna().any() or (hours % 1 != 0).any() or not hours.between(0, 23).all():
            raise ValueError("hr must contain integer values from 0 through 23")
        parsed = dates + pd.to_timedelta(hours.astype(int), unit="h")
    else:
        raise KeyError("df must contain timestamp, or both dteday and hr")

    index = pd.DatetimeIndex(parsed)
    if index.isna().any():
        raise ValueError("timestamp contains missing or invalid values")
    if index.tz is not None:
        raise ValueError("timestamp values must be timezone-naive local time")
    if not index.equals(index.floor("h")):
        raise ValueError("every timestamp must be aligned to an exact hour")
    if index.duplicated().any():
        duplicates = index[index.duplicated(keep=False)].unique().astype(str).tolist()
        raise ValueError(f"duplicate timestamps are ambiguous: {duplicates[:5]}")
    return index


def build_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build a complete-hour, leakage-safe training feature table.

    The result contains only ``timestamp``, the ``cnt`` label, and the explicit
    :data:`MODEL_FEATURE_COLUMNS` allowlist.  Raw ``casual`` and ``registered``
    columns are deliberately discarded.  Rows inserted for absent hours remain
    in the table with missing current weather/target values, which prevents a
    row-based shift from masquerading as an hourly lag.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    required = {TARGET_COLUMN, *WEATHER_FEATURE_COLUMNS}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise KeyError(f"df is missing required columns: {missing}")
    if df.empty:
        return pd.DataFrame(columns=("timestamp", TARGET_COLUMN, *MODEL_FEATURE_COLUMNS))

    timestamps = _timestamps_from_frame(df)
    working = df.loc[:, [TARGET_COLUMN, *WEATHER_FEATURE_COLUMNS]].copy()
    working.index = timestamps
    working = working.sort_index()
    full_index = pd.date_range(working.index.min(), working.index.max(), freq="h")
    working = working.reindex(full_index)

    numeric_columns = [TARGET_COLUMN, *WEATHER_FEATURE_COLUMNS]
    for column in numeric_columns:
        working[column] = pd.to_numeric(working[column], errors="coerce")

    calendar = _calendar_values(full_index)
    target_features = _target_features(working[TARGET_COLUMN])
    result = pd.concat([working, calendar, target_features], axis=1)
    result.insert(0, "timestamp", full_index)
    result = result.loc[:, ["timestamp", TARGET_COLUMN, *MODEL_FEATURE_COLUMNS]]
    return result.reset_index(drop=True)


def _history_to_series(history: Any) -> pd.Series:
    if history is None:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="timestamp"))

    if isinstance(history, pd.Series):
        if not isinstance(history.index, pd.DatetimeIndex):
            raise TypeError("history Series must have a DatetimeIndex")
        series = history.copy()
    elif isinstance(history, pd.DataFrame):
        if "timestamp" not in history.columns:
            raise KeyError("history DataFrame must contain timestamp")
        value_column = "cnt" if "cnt" in history.columns else "count" if "count" in history.columns else None
        if value_column is None:
            raise KeyError("history DataFrame must contain cnt or count")
        series = pd.Series(history[value_column].to_numpy(), index=history["timestamp"])
    elif isinstance(history, Mapping):
        # A single {timestamp: ..., count/cnt: ...} record is also accepted.
        if "timestamp" in history and ("count" in history or "cnt" in history):
            value = history["cnt"] if "cnt" in history else history["count"]
            series = pd.Series([value], index=[history["timestamp"]])
        else:
            series = pd.Series(list(history.values()), index=list(history.keys()))
    else:
        records = list(history)
        if not records:
            return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="timestamp"))
        first = records[0]
        if isinstance(first, Mapping):
            timestamps: list[Any] = []
            counts: list[Any] = []
            for record in records:
                if "timestamp" not in record or not ("count" in record or "cnt" in record):
                    raise KeyError("each history record needs timestamp and count/cnt")
                timestamps.append(record["timestamp"])
                counts.append(record["cnt"] if "cnt" in record else record["count"])
            series = pd.Series(counts, index=timestamps)
        else:
            try:
                timestamps, counts = zip(*records, strict=True)
            except (TypeError, ValueError) as exc:
                raise TypeError(
                    "history must be timestamp/count pairs or mappings"
                ) from exc
            series = pd.Series(counts, index=timestamps)

    try:
        index = pd.DatetimeIndex(pd.to_datetime(series.index, errors="raise"))
    except (TypeError, ValueError) as exc:
        raise ValueError("history contains an invalid timestamp") from exc
    if index.tz is not None:
        raise ValueError("history timestamps must be timezone-naive local time")
    if not index.equals(index.floor("h")):
        raise ValueError("history timestamps must be aligned to exact hours")
    if index.duplicated().any():
        raise ValueError("history contains duplicate timestamps")
    values = pd.to_numeric(series.to_numpy(), errors="coerce")
    result = pd.Series(values, index=index, dtype=float).sort_index()
    if (result.dropna() < 0).any():
        raise ValueError("historical counts must be non-negative")
    return result


def _validate_weather_fields(weather_fields: Mapping[str, Any]) -> dict[str, float]:
    if not isinstance(weather_fields, Mapping):
        raise TypeError("weather_fields must be a mapping")
    leaked = sorted(set(weather_fields).intersection(PROHIBITED_FEATURE_COLUMNS))
    if leaked:
        raise ValueError(f"target/leakage fields are forbidden model inputs: {leaked}")
    missing = sorted(set(WEATHER_FEATURE_COLUMNS).difference(weather_fields))
    if missing:
        raise KeyError(f"weather_fields is missing required values: {missing}")

    values: dict[str, float] = {}
    for column in WEATHER_FEATURE_COLUMNS:
        try:
            value = float(weather_fields[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"weather field {column!r} must be numeric") from exc
        if not math.isfinite(value):
            raise ValueError(f"weather field {column!r} must be finite")
        values[column] = value
    return values


def build_feature_row(
    timestamp: str | datetime | pd.Timestamp,
    weather_fields: Mapping[str, Any],
    history: Any,
) -> pd.DataFrame:
    """Build one inference row using current exogenous data and prior counts.

    ``history`` may be a DatetimeIndex Series, a DataFrame with ``timestamp``
    and ``cnt``/``count``, a timestamp-to-count mapping, or an iterable of
    ``(timestamp, count)`` pairs / record mappings.  Any observation at or after
    the forecast timestamp is rejected rather than silently risking leakage.
    """

    forecast_time = _coerce_timestamp(timestamp)
    weather = _validate_weather_fields(weather_fields)
    history_series = _history_to_series(history)
    if not history_series.empty and (history_series.index >= forecast_time).any():
        raise ValueError("history must contain only timestamps before the forecast time")

    start = forecast_time - pd.Timedelta(hours=max(max(LAGS), max(ROLLING_WINDOWS)))
    complete_history_index = pd.date_range(
        start=start,
        end=forecast_time - pd.Timedelta(hours=1),
        freq="h",
    )
    aligned_history = history_series.reindex(complete_history_index)

    # Append a missing target at t and use exactly the same target-feature
    # implementation as batch construction, eliminating training/API skew.
    target_index = complete_history_index.append(pd.DatetimeIndex([forecast_time]))
    target = aligned_history.reindex(target_index)
    target_features = _target_features(target).loc[[forecast_time]]
    calendar = _calendar_values(pd.DatetimeIndex([forecast_time]))

    row = pd.DataFrame(index=pd.DatetimeIndex([forecast_time]))
    for column, value in weather.items():
        row[column] = value
    row = pd.concat([calendar, row, target_features], axis=1)
    row = row.loc[:, MODEL_FEATURE_COLUMNS]
    return row.reset_index(drop=True)


assert not set(PROHIBITED_FEATURE_COLUMNS).intersection(MODEL_FEATURE_COLUMNS)


__all__ = [
    "CALENDAR_FEATURE_COLUMNS",
    "LAGS",
    "LAG_FEATURE_COLUMNS",
    "MODEL_FEATURE_COLUMNS",
    "ROLLING_FEATURE_COLUMNS",
    "ROLLING_WINDOWS",
    "TARGET_COLUMN",
    "WEATHER_FEATURE_COLUMNS",
    "build_feature_row",
    "build_feature_table",
]
