"""End-to-end, leakage-safe numerical training pipeline.

The final 60 calendar days form a chronologically later evaluation window.
Within a run, every fitted parameter and model-family choice uses only the
earlier development period and timestamp-based expanding windows. Project
reports separately disclose that aggregate evaluation results informed a later
method iteration, so this window is not described as a pristine confirmatory
test set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import RegressorMixin, clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

from . import __version__
from . import data as data_module
from . import features as feature_module
from .metrics import interval_metrics, regression_metrics
from .models import (
    PredictionOffsetRegressor,
    build_point_model_candidates,
    build_quantile_models,
    naive_baseline_predictions,
    predict_interval,
    predict_nonnegative,
)
from .plots import (
    hourly_mae_table,
    interval_coverage_by_hour,
    plot_feature_importance,
    plot_forecast,
    plot_hourly_mae,
    plot_interval_coverage,
    plot_residuals,
)


ARTIFACT_SCHEMA_VERSION = "1.0"
ARTIFACT_FILENAME = "bike_demand_forecast.joblib"
TARGET_COLUMN = "cnt"
TIMESTAMP_COLUMN = "timestamp"
DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "test_days": 60,
    "cv_splits": 4,
    "cv_test_days": 30,
    "cv_gap_hours": 1,
    "ridge_alphas": [0.1, 1.0, 10.0],
    "point_model": {
        "loss": "poisson",
        "learning_rate": 0.08,
        "max_iter": 350,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
        "early_stopping": False,
    },
    "quantile_model": {
        "learning_rate": 0.06,
        "max_iter": 350,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 30,
        "l2_regularization": 2.0,
        "early_stopping": False,
    },
    "interval": {"lower_quantile": 0.05, "upper_quantile": 0.95},
}


class CalendarTimeSeriesSplit:
    """Expanding-window splits whose validation windows are calendar durations.

    Unlike :class:`TimeSeriesSplit`, this splitter does not equate one observed
    row with one hour. That distinction matters because the UCI series has 165
    absent timestamps. Each validation fold spans exactly ``test_days`` on the
    clock, and ``gap_hours`` is likewise enforced in elapsed time.
    """

    def __init__(
        self,
        timestamps: Sequence[Any],
        *,
        n_splits: int = 4,
        test_days: int = 30,
        gap_hours: int = 1,
    ) -> None:
        parsed = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="raise"))
        if parsed.isna().any() or not parsed.is_monotonic_increasing:
            raise ValueError("timestamps must be non-missing and chronologically sorted")
        if parsed.duplicated().any():
            raise ValueError("timestamps must be unique")
        if n_splits < 2 or test_days <= 0 or gap_hours < 0:
            raise ValueError("invalid calendar split dimensions")
        self.timestamps = parsed
        self.n_splits = int(n_splits)
        self.test_days = int(test_days)
        self.gap_hours = int(gap_hours)
        self.test_size = None
        self.gap = self.gap_hours
        list(self.split(np.empty((len(parsed), 1))))

    def split(self, X: Any, y: Any = None, groups: Any = None):
        del y, groups
        if len(X) != len(self.timestamps):
            raise ValueError("X length does not match splitter timestamps")
        final_end = self.timestamps.max().normalize() + pd.Timedelta(days=1)
        first_validation_start = final_end - pd.Timedelta(
            days=self.n_splits * self.test_days
        )
        positions = np.arange(len(self.timestamps))
        for fold in range(self.n_splits):
            validation_start = first_validation_start + pd.Timedelta(
                days=fold * self.test_days
            )
            validation_end = validation_start + pd.Timedelta(days=self.test_days)
            train_end = validation_start - pd.Timedelta(hours=self.gap_hours)
            train_index = positions[self.timestamps < train_end]
            validation_index = positions[
                (self.timestamps >= validation_start)
                & (self.timestamps < validation_end)
            ]
            if not len(train_index) or not len(validation_index):
                raise ValueError(
                    "calendar split leaves an empty train or validation fold; "
                    "reduce n_splits/test_days"
                )
            yield train_index, validation_index

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        del X, y, groups
        return self.n_splits


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_training_config(
    config_path: str | Path | None = None,
    *,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    """Load, merge, and validate a JSON training configuration."""

    path: Path | None
    if config_path is None and project_root is not None:
        candidate = Path(project_root) / "configs" / "default.json"
        path = candidate if candidate.exists() else None
    elif config_path is None:
        path = None
    else:
        path = Path(config_path)
        if not path.is_absolute() and project_root is not None:
            path = Path(project_root) / path

    supplied: dict[str, Any] = {}
    if path is not None:
        try:
            with path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"invalid training config JSON at line {exc.lineno}: {path}"
            ) from exc
        if not isinstance(loaded, Mapping):
            raise ValueError("training config must contain a JSON object")
        supplied = dict(loaded)

    config = _deep_merge(DEFAULT_CONFIG, supplied)
    for name in ("seed", "test_days", "cv_splits", "cv_test_days", "cv_gap_hours"):
        try:
            config[name] = int(config[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"config field {name!r} must be an integer") from exc
    if config["test_days"] <= 0 or config["cv_test_days"] <= 0:
        raise ValueError("test_days and cv_test_days must be positive")
    if config["cv_splits"] < 2:
        raise ValueError("cv_splits must be at least 2")
    if config["cv_gap_hours"] < 0:
        raise ValueError("cv_gap_hours cannot be negative")
    interval = config.get("interval", {})
    lower = float(interval.get("lower_quantile", 0.05))
    upper = float(interval.get("upper_quantile", 0.95))
    if not 0 < lower < upper < 1:
        raise ValueError("interval quantiles must satisfy 0 < lower < upper < 1")
    config["interval"] = {"lower_quantile": lower, "upper_quantile": upper}
    return config


def validate_model_features(
    frame: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    target_column: str = TARGET_COLUMN,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> list[str]:
    """Validate the explicit feature allowlist and return it as a list."""

    features = list(feature_columns)
    if not features:
        raise ValueError("feature_columns cannot be empty")
    if len(features) != len(set(features)):
        raise ValueError("feature_columns contains duplicate names")
    missing = [column for column in (timestamp_column, target_column, *features) if column not in frame]
    if missing:
        raise KeyError(f"feature table is missing required columns: {missing}")
    prohibited = set(getattr(data_module, "PROHIBITED_FEATURE_COLUMNS", ()))
    prohibited.update({target_column, timestamp_column, "casual", "registered"})
    leaked = sorted(prohibited.intersection(features))
    if leaked:
        raise ValueError(f"target/leakage columns cannot be model features: {leaked}")
    nonnumeric = [column for column in features if not pd.api.types.is_numeric_dtype(frame[column])]
    if nonnumeric:
        raise TypeError(f"all model features must be numeric: {nonnumeric}")
    return features


def prepare_feature_table(
    feature_table: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    target_column: str = TARGET_COLUMN,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and explicitly remove rows that cannot be used for training.

    Feature construction keeps gap rows and the initial lag warm-up period so
    their absence is auditable.  Rows without a target cannot supervise a
    model and are explicitly excluded.  Missing predictors are retained:
    HistGradientBoosting handles them natively, while the Ridge pipeline uses a
    train-fold median imputer.  This avoids turning a single missing source hour
    into seven unnecessarily discarded future observations.
    """

    if not isinstance(feature_table, pd.DataFrame):
        raise TypeError("feature_table must be a pandas DataFrame")
    features = validate_model_features(
        feature_table,
        feature_columns,
        target_column=target_column,
        timestamp_column=timestamp_column,
    )
    working = feature_table.loc[:, [timestamp_column, target_column, *features]].copy()
    working[timestamp_column] = pd.to_datetime(working[timestamp_column], errors="raise")
    if working[timestamp_column].isna().any():
        raise ValueError("timestamp contains missing values")
    if working[timestamp_column].duplicated().any():
        raise ValueError("feature table contains duplicate timestamps")
    working = working.sort_values(timestamp_column, kind="mergesort").reset_index(drop=True)

    target_numeric = pd.to_numeric(working[target_column], errors="coerce")
    target_missing = target_numeric.isna()
    feature_missing = working[features].isna().any(axis=1)
    feature_values = working[features].to_numpy(dtype=float)
    feature_nonfinite = pd.Series(
        np.isinf(feature_values).any(axis=1), index=working.index
    )
    target_nonfinite = ~np.isfinite(target_numeric.to_numpy(dtype=float)) & ~target_missing
    invalid_mask = target_missing | feature_nonfinite | target_nonfinite
    cleaned = working.loc[~invalid_mask].copy().reset_index(drop=True)
    cleaned[target_column] = target_numeric.loc[~invalid_mask].to_numpy(dtype=float)
    if cleaned.empty:
        raise ValueError("no complete modeling rows remain after feature validation")
    if (cleaned[target_column] < 0).any():
        raise ValueError("count target must be non-negative")

    audit = {
        "feature_table_rows": int(len(working)),
        "modeling_rows": int(len(cleaned)),
        "excluded_rows": int(invalid_mask.sum()),
        "rows_missing_target": int(target_missing.sum()),
        "rows_missing_any_feature": int(feature_missing.sum()),
        "rows_nonfinite_feature": int(feature_nonfinite.sum()),
        "missing_predictors_retained": True,
        "rows_nonfinite_target": int(np.sum(target_nonfinite)),
        "feature_count": int(len(features)),
        "feature_columns": features,
        "modeling_timestamp_start": cleaned[timestamp_column].min().isoformat(),
        "modeling_timestamp_end": cleaned[timestamp_column].max().isoformat(),
    }
    return cleaned, audit


def temporal_holdout_split(
    frame: pd.DataFrame,
    *,
    test_days: int = 60,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Seal the final ``test_days`` calendar dates as the holdout set."""

    if test_days <= 0:
        raise ValueError("test_days must be positive")
    if timestamp_column not in frame:
        raise KeyError(timestamp_column)
    if frame.empty:
        raise ValueError("cannot split an empty frame")
    timestamps = pd.to_datetime(frame[timestamp_column], errors="raise")
    if timestamps.isna().any() or not timestamps.is_monotonic_increasing:
        raise ValueError("frame timestamps must be non-missing and chronologically sorted")
    last_calendar_date = timestamps.max().normalize()
    test_start = last_calendar_date - pd.Timedelta(days=test_days - 1)
    test_mask = timestamps >= test_start
    development = frame.loc[~test_mask].copy().reset_index(drop=True)
    test = frame.loc[test_mask].copy().reset_index(drop=True)
    if development.empty or test.empty:
        raise ValueError(
            f"test_days={test_days} does not leave non-empty development and test sets"
        )
    if development[timestamp_column].max() >= test[timestamp_column].min():
        raise AssertionError("temporal holdout boundary overlaps")
    return development, test


# A familiar alias for callers using conventional train/test terminology; the
# exported metrics disclose that this project's later window informed iteration.
temporal_train_test_split = temporal_holdout_split


def make_time_series_split(
    n_samples: int,
    *,
    n_splits: int = 4,
    test_size: int = 30 * 24,
    gap: int = 1,
) -> TimeSeriesSplit:
    """Create a feasible expanding-window ``TimeSeriesSplit`` instance.

    If a requested validation window is too large for a smaller fixture, it is
    reduced deterministically while retaining the requested fold count and gap.
    """

    n_samples = int(n_samples)
    n_splits = int(n_splits)
    test_size = int(test_size)
    gap = int(gap)
    if n_samples <= 0 or n_splits < 2 or test_size <= 0 or gap < 0:
        raise ValueError("invalid TimeSeriesSplit dimensions")
    largest_feasible = (n_samples - gap - 1) // n_splits
    if largest_feasible < 1:
        raise ValueError(
            f"{n_samples} samples are insufficient for {n_splits} folds with gap={gap}"
        )
    resolved_test_size = min(test_size, largest_feasible)
    splitter = TimeSeriesSplit(
        n_splits=n_splits,
        test_size=resolved_test_size,
        gap=gap,
    )
    # Materialize once to fail here with a clear contract instead of mid-run.
    list(splitter.split(np.arange(n_samples)))
    return splitter


def make_calendar_time_series_split(
    timestamps: Sequence[Any],
    *,
    n_splits: int = 4,
    test_days: int = 30,
    gap_hours: int = 1,
) -> CalendarTimeSeriesSplit:
    """Create timestamp-aware expanding windows for an irregular hourly series."""

    return CalendarTimeSeriesSplit(
        timestamps,
        n_splits=n_splits,
        test_days=test_days,
        gap_hours=gap_hours,
    )


def _candidate_family(candidate_id: str) -> str:
    if candidate_id.startswith("naive_"):
        return "naive"
    if candidate_id.startswith("ridge_"):
        return "ridge"
    if candidate_id.startswith("histgb_"):
        return "hist_gradient_boosting"
    return "other"


def cross_validate_models(
    development: pd.DataFrame,
    feature_columns: Sequence[str],
    candidates: Mapping[str, RegressorMixin],
    splitter: TimeSeriesSplit | CalendarTimeSeriesSplit,
    *,
    target_column: str = TARGET_COLUMN,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> pd.DataFrame:
    """Evaluate naïve baselines and learned candidates on identical CV folds."""

    features = validate_model_features(
        development,
        feature_columns,
        target_column=target_column,
        timestamp_column=timestamp_column,
    )
    if not candidates:
        raise ValueError("at least one learned candidate is required")
    X = development.loc[:, features]
    y = development[target_column].to_numpy(dtype=float)
    baseline_predictions = naive_baseline_predictions(development)
    rows: list[dict[str, Any]] = []

    for fold_number, (train_index, validation_index) in enumerate(
        splitter.split(X), start=1
    ):
        train_timestamps = development.iloc[train_index][timestamp_column]
        validation_timestamps = development.iloc[validation_index][timestamp_column]
        common = {
            "fold": fold_number,
            "train_rows": int(len(train_index)),
            "validation_rows": int(len(validation_index)),
            "train_start": pd.Timestamp(train_timestamps.iloc[0]).isoformat(),
            "train_end": pd.Timestamp(train_timestamps.iloc[-1]).isoformat(),
            "validation_start": pd.Timestamp(validation_timestamps.iloc[0]).isoformat(),
            "validation_end": pd.Timestamp(validation_timestamps.iloc[-1]).isoformat(),
        }

        for baseline_name in baseline_predictions.columns:
            prediction = baseline_predictions.iloc[validation_index][baseline_name].to_numpy()
            valid_prediction = np.isfinite(prediction)
            if not valid_prediction.any():
                raise ValueError(
                    f"baseline {baseline_name} has no finite predictions in CV fold {fold_number}"
                )
            metrics = regression_metrics(
                y[validation_index][valid_prediction], prediction[valid_prediction]
            )
            rows.append(
                {
                    "candidate_id": baseline_name,
                    "model_family": "naive",
                    "is_baseline": True,
                    "parameters": "{}",
                    "metric_rows": int(valid_prediction.sum()),
                    **common,
                    **metrics,
                }
            )

        for candidate_id, prototype in candidates.items():
            estimator = clone(prototype)
            estimator.fit(X.iloc[train_index], y[train_index])
            prediction = predict_nonnegative(estimator, X.iloc[validation_index])
            metrics = regression_metrics(y[validation_index], prediction)
            parameters = _json_safe(estimator.get_params(deep=False))
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "model_family": _candidate_family(candidate_id),
                    "is_baseline": False,
                    "parameters": json.dumps(
                        parameters, ensure_ascii=False, sort_keys=True
                    ),
                    "metric_rows": int(len(validation_index)),
                    **common,
                    **metrics,
                }
            )

    return pd.DataFrame(rows)


def summarize_cv_results(cv_results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-level results into a model-selection leaderboard."""

    required = {
        "candidate_id",
        "model_family",
        "is_baseline",
        "parameters",
        "mae",
        "rmse",
        "rmsle",
        "r2",
        "wape",
    }
    missing = required.difference(cv_results.columns)
    if missing:
        raise KeyError(f"CV results missing columns: {sorted(missing)}")
    grouped = cv_results.groupby(
        ["candidate_id", "model_family", "is_baseline", "parameters"],
        as_index=False,
        dropna=False,
    )
    leaderboard = grouped.agg(
        cv_folds=("fold", "nunique"),
        cv_mae=("mae", "mean"),
        cv_mae_std=("mae", "std"),
        cv_rmse=("rmse", "mean"),
        cv_rmsle=("rmsle", "mean"),
        cv_r2=("r2", "mean"),
        cv_wape=("wape", "mean"),
    )
    leaderboard = leaderboard.sort_values(
        ["cv_mae", "candidate_id"], kind="mergesort"
    ).reset_index(drop=True)
    leaderboard.insert(0, "cv_rank", np.arange(1, len(leaderboard) + 1))
    return leaderboard


def select_point_model(leaderboard: pd.DataFrame) -> str:
    """Select the learned candidate with the smallest development CV MAE."""

    learned = leaderboard.loc[~leaderboard["is_baseline"].astype(bool)].copy()
    learned = learned[np.isfinite(learned["cv_mae"].to_numpy(dtype=float))]
    if learned.empty:
        raise ValueError("no learned candidate has a finite CV MAE")
    return str(learned.sort_values(["cv_mae", "candidate_id"]).iloc[0]["candidate_id"])


def finite_sample_conformal_offset(
    conformity_scores: Sequence[float] | np.ndarray,
    *,
    target_coverage: float = 0.90,
) -> tuple[float, float]:
    """Return a finite-sample-corrected empirical score quantile and level.

    This helper computes the usual order statistic only. Whether a formal
    conformal coverage guarantee applies depends on how the scores and final
    predictor were produced; the project's dependent time-series OOF scheme
    is explicitly reported as empirical rather than guaranteed.
    """

    scores = np.asarray(conformity_scores, dtype=float).reshape(-1)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        raise ValueError("conformity_scores contains no finite observations")
    if np.any(scores < 0):
        raise ValueError("conformity scores must be non-negative")
    if not 0 < target_coverage < 1:
        raise ValueError("target_coverage must be strictly between 0 and 1")
    # Select the exact corrected order statistic directly.  Using a generic
    # interpolated quantile here can be off by one because NumPy indexes its
    # quantiles over ``n - 1`` intervals.
    rank = min(scores.size, math.ceil((scores.size + 1) * target_coverage))
    level = rank / scores.size
    offset = float(np.partition(scores, rank - 1)[rank - 1])
    return offset, float(level)


def calibrate_quantile_interval_oof(
    development: pd.DataFrame,
    feature_columns: Sequence[str],
    splitter: TimeSeriesSplit | CalendarTimeSeriesSplit,
    *,
    quantile_config: Mapping[str, Any] | None = None,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    quick: bool = False,
    random_state: int = 42,
    target_column: str = TARGET_COLUMN,
    timestamp_column: str = TIMESTAMP_COLUMN,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Calibrate interval width from development-only time-series OOF errors.

    Each validation fold is predicted by quantile models fitted solely on that
    fold's earlier training window.  The nonconformity score is exactly
    ``max(lower - y, y - upper, 0)``.  No held-out test labels participate.
    """

    features = list(feature_columns)
    X = development.loc[:, features]
    y = development[target_column].to_numpy(dtype=float)
    rows: list[pd.DataFrame] = []
    for fold_number, (train_index, validation_index) in enumerate(
        splitter.split(X), start=1
    ):
        lower_model, upper_model = build_quantile_models(
            quantile_config,
            lower_quantile=lower_quantile,
            upper_quantile=upper_quantile,
            quick=quick,
            random_state=random_state + fold_number,
        )
        lower_model.fit(X.iloc[train_index], y[train_index])
        upper_model.fit(X.iloc[train_index], y[train_index])
        lower_prediction, upper_prediction = predict_interval(
            lower_model, upper_model, X.iloc[validation_index]
        )
        actual = y[validation_index]
        scores = np.maximum.reduce(
            [lower_prediction - actual, actual - upper_prediction, np.zeros_like(actual)]
        )
        rows.append(
            pd.DataFrame(
                {
                    "fold": fold_number,
                    "timestamp": pd.to_datetime(
                        development.iloc[validation_index][timestamp_column]
                    ).dt.strftime("%Y-%m-%dT%H:%M:%S"),
                    "actual": actual,
                    "raw_lower": lower_prediction,
                    "raw_upper": upper_prediction,
                    "conformity_score": scores,
                }
            )
        )
    calibration_rows = pd.concat(rows, ignore_index=True)
    target_coverage = upper_quantile - lower_quantile
    offset, quantile_level = finite_sample_conformal_offset(
        calibration_rows["conformity_score"].to_numpy(),
        target_coverage=target_coverage,
    )
    summary = {
        "method": "development rolling-origin OOF conformal-style empirical calibration",
        "score_definition": "max(lower - y, y - upper, 0)",
        "sample_count": int(len(calibration_rows)),
        "fold_count": int(calibration_rows["fold"].nunique()),
        "target_coverage": float(target_coverage),
        "finite_sample_quantile_level": quantile_level,
        "offset": offset,
        "raw_oof_coverage": float(
            np.mean(calibration_rows["conformity_score"].to_numpy() == 0)
        ),
        "calibrated_oof_coverage": float(
            np.mean(calibration_rows["conformity_score"].to_numpy() <= offset)
        ),
        "later_window_labels_used": False,
        "formal_finite_sample_guarantee": False,
        "caveat": (
            "Time-series OOF scores are dependent and endpoint models are refit on "
            "all development data; the split-conformal finite-sample guarantee does "
            "not directly apply. Coverage is empirical."
        ),
    }
    return summary, calibration_rows


def fit_final_models(
    development: pd.DataFrame,
    feature_columns: Sequence[str],
    point_model: RegressorMixin,
    *,
    quantile_config: Mapping[str, Any] | None = None,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    quick: bool = False,
    random_state: int = 42,
    conformal_offset: float = 0.0,
    target_column: str = TARGET_COLUMN,
) -> tuple[RegressorMixin, RegressorMixin, RegressorMixin]:
    """Refit the chosen point model and two quantile models on development data."""

    features = list(feature_columns)
    X = development.loc[:, features]
    y = development[target_column].to_numpy(dtype=float)
    fitted_point = clone(point_model).fit(X, y)
    lower_model, upper_model = build_quantile_models(
        quantile_config,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        quick=quick,
        random_state=random_state,
    )
    lower_model.fit(X, y)
    upper_model.fit(X, y)
    if conformal_offset < 0 or not np.isfinite(conformal_offset):
        raise ValueError("conformal_offset must be finite and non-negative")
    calibrated_lower = PredictionOffsetRegressor(
        lower_model, offset=-float(conformal_offset)
    )
    calibrated_upper = PredictionOffsetRegressor(
        upper_model, offset=float(conformal_offset)
    )
    return fitted_point, calibrated_lower, calibrated_upper


def create_model_artifact(
    *,
    feature_columns: Sequence[str],
    point_model: RegressorMixin,
    lower_model: RegressorMixin,
    upper_model: RegressorMixin,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Create the stable schema consumed by :mod:`bike_forecast.inference`."""

    columns = list(feature_columns)
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "artifact_version": __version__,
        "feature_columns": columns,
        "point_model": point_model,
        "lower_model": lower_model,
        "upper_model": upper_model,
        "metadata": dict(metadata),
        # Descriptive aliases make the file easy to inspect without weakening
        # the flat schema required by the inference layer.
        "features": columns,
        "models": {
            "point": point_model,
            "lower": lower_model,
            "upper": upper_model,
        },
    }


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(payload),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        handle.write("\n")


def runtime_environment() -> dict[str, Any]:
    """Return portable runtime/version metadata for reproducibility."""

    dependency_names = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "joblib",
    )
    versions: dict[str, str | None] = {}
    for name in dependency_names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "package_version": __version__,
        "sklearn_version": sklearn.__version__,
        "dependencies": versions,
    }


def source_manifest(project_root: str | Path) -> dict[str, Any]:
    """Hash source, tests, configuration, and dependency declarations."""

    root = Path(project_root).resolve()
    files: list[Path] = []
    for directory, pattern in (("src", "*.py"), ("tests", "*.py"), ("configs", "*.json")):
        base = root / directory
        if base.exists():
            files.extend(
                path
                for path in base.rglob(pattern)
                if path.is_file() and "__pycache__" not in path.parts
            )
    for name in ("pyproject.toml", "requirements.txt"):
        path = root / name
        if path.is_file():
            files.append(path)
    entries = [
        {
            "path": path.relative_to(root).as_posix(),
            "sha256": data_module.sha256_file(path),
        }
        for path in sorted(set(files), key=lambda item: item.as_posix())
    ]
    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return {
        "algorithm": "sha256",
        "combined_sha256": hashlib.sha256(canonical).hexdigest(),
        "file_count": len(entries),
        "files": entries,
    }


def _data_sha256(audit: Mapping[str, Any]) -> str | None:
    for key in ("archive_sha256", "sha256", "data_sha256"):
        value = audit.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _test_metrics_by_model(
    test: pd.DataFrame,
    point_prediction: np.ndarray,
    lower_prediction: np.ndarray,
    upper_prediction: np.ndarray,
) -> tuple[dict[str, Any], pd.DataFrame]:
    actual = test[TARGET_COLUMN].to_numpy(dtype=float)
    baseline_frame = naive_baseline_predictions(test)
    baseline_metrics = {
        name: regression_metrics(
            actual[np.isfinite(baseline_frame[name].to_numpy(dtype=float))],
            baseline_frame[name].to_numpy(dtype=float)[
                np.isfinite(baseline_frame[name].to_numpy(dtype=float))
            ],
        )
        for name in baseline_frame.columns
    }
    baseline_observations = {
        name: int(np.isfinite(baseline_frame[name].to_numpy(dtype=float)).sum())
        for name in baseline_frame.columns
    }
    common_mask = np.isfinite(baseline_frame.to_numpy(dtype=float)).all(axis=1)
    common_support = {
        "observations": int(common_mask.sum()),
        "point": regression_metrics(actual[common_mask], point_prediction[common_mask]),
        "baselines": {
            name: regression_metrics(
                actual[common_mask],
                baseline_frame.loc[common_mask, name].to_numpy(dtype=float),
            )
            for name in baseline_frame.columns
        },
    }
    metrics = {
        "point": regression_metrics(actual, point_prediction),
        "interval": interval_metrics(actual, lower_prediction, upper_prediction),
        "baselines": baseline_metrics,
        "baseline_observations": baseline_observations,
        "common_support": common_support,
    }
    return metrics, baseline_frame


def train_feature_table(
    feature_table: pd.DataFrame,
    *,
    project_root: str | Path,
    config: Mapping[str, Any] | None = None,
    data_audit: Mapping[str, Any] | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Train from an already-built feature table and persist all artifacts."""

    root = Path(project_root).resolve()
    effective_config = _deep_merge(DEFAULT_CONFIG, dict(config or {}))
    # Reuse validation while avoiding another filesystem read.
    interval = effective_config.get("interval", {})
    lower_quantile = float(interval.get("lower_quantile", 0.05))
    upper_quantile = float(interval.get("upper_quantile", 0.95))
    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError("interval quantiles must satisfy 0 < lower < upper < 1")
    seed = int(effective_config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)

    feature_columns = list(feature_module.MODEL_FEATURE_COLUMNS)
    modeling_frame, feature_audit = prepare_feature_table(
        feature_table, feature_columns
    )
    development, test = temporal_holdout_split(
        modeling_frame, test_days=int(effective_config.get("test_days", 60))
    )

    requested_splits = int(effective_config.get("cv_splits", 4))
    cv_splits = min(requested_splits, max(2, len(development) - 1))
    cv_test_days = int(effective_config.get("cv_test_days", 30))
    if quick:
        cv_splits = min(cv_splits, 2)
        cv_test_days = min(cv_test_days, 7)
    splitter = make_calendar_time_series_split(
        development[TIMESTAMP_COLUMN],
        n_splits=cv_splits,
        test_days=cv_test_days,
        gap_hours=int(effective_config.get("cv_gap_hours", 1)),
    )
    candidates = build_point_model_candidates(
        effective_config,
        quick=quick,
        random_state=seed,
    )
    cv_results = cross_validate_models(
        development, feature_columns, candidates, splitter
    )
    leaderboard = summarize_cv_results(cv_results)
    selected_candidate = select_point_model(leaderboard)
    leaderboard["selected_point_model"] = (
        leaderboard["candidate_id"] == selected_candidate
    )

    conformal_summary, conformal_rows = calibrate_quantile_interval_oof(
        development,
        feature_columns,
        splitter,
        quantile_config=effective_config.get("quantile_model", {}),
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        quick=quick,
        random_state=seed,
    )

    point_model, lower_model, upper_model = fit_final_models(
        development,
        feature_columns,
        candidates[selected_candidate],
        quantile_config=effective_config.get("quantile_model", {}),
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        quick=quick,
        random_state=seed,
        conformal_offset=float(conformal_summary["offset"]),
    )
    X_test = test.loc[:, feature_columns]
    actual = test[TARGET_COLUMN].to_numpy(dtype=float)
    point_prediction = predict_nonnegative(point_model, X_test)
    lower_prediction, upper_prediction = predict_interval(
        lower_model, upper_model, X_test
    )
    # Keep deployed and reported intervals coherent: inference uses the same
    # point-envelope rule after repairing independently fitted quantile crossing.
    lower_prediction = np.minimum(lower_prediction, point_prediction)
    upper_prediction = np.maximum(upper_prediction, point_prediction)
    test_metrics, baseline_test = _test_metrics_by_model(
        test, point_prediction, lower_prediction, upper_prediction
    )

    for metric_name in ("mae", "rmse", "rmsle", "r2", "wape"):
        leaderboard[f"test_{metric_name}"] = np.nan
    for baseline_name, values in test_metrics["baselines"].items():
        mask = leaderboard["candidate_id"] == baseline_name
        for metric_name, value in values.items():
            leaderboard.loc[mask, f"test_{metric_name}"] = value
    selected_mask = leaderboard["candidate_id"] == selected_candidate
    for metric_name, value in test_metrics["point"].items():
        leaderboard.loc[selected_mask, f"test_{metric_name}"] = value

    predictions = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(test[TIMESTAMP_COLUMN]).dt.strftime(
                "%Y-%m-%dT%H:%M:%S"
            ),
            "actual": actual,
            "point_prediction": point_prediction,
            "lower_prediction": lower_prediction,
            "upper_prediction": upper_prediction,
        }
    )
    for baseline_name in baseline_test.columns:
        predictions[baseline_name] = baseline_test[baseline_name].to_numpy(dtype=float)
    predictions["residual"] = actual - point_prediction
    predictions["interval_covered"] = (
        (actual >= lower_prediction) & (actual <= upper_prediction)
    )
    predictions["interval_width"] = upper_prediction - lower_prediction

    repeats = 2 if quick else 8
    importance_result = permutation_importance(
        point_model,
        X_test,
        actual,
        scoring="neg_mean_absolute_error",
        n_repeats=repeats,
        random_state=seed,
        n_jobs=1,
    )
    importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance_mean": importance_result.importances_mean,
            "importance_std": importance_result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False, kind="mergesort")

    output_dir = root / "outputs"
    figure_dir = output_dir / "figures"
    artifact_dir = root / "artifacts"
    for directory in (output_dir, figure_dir, artifact_dir):
        directory.mkdir(parents=True, exist_ok=True)

    paths = {
        "artifact": artifact_dir / ARTIFACT_FILENAME,
        "leaderboard": output_dir / "leaderboard.csv",
        "cv_results": output_dir / "cv_results.csv",
        "predictions": output_dir / "test_predictions.csv",
        "metrics": output_dir / "metrics.json",
        "config": output_dir / "config.json",
        "environment": output_dir / "environment.json",
        "source_manifest": output_dir / "source_manifest.json",
        "audit": output_dir / "data_audit.json",
        "run_summary": output_dir / "run_summary.json",
        "feature_importance": output_dir / "feature_importance.csv",
        "hourly_mae": output_dir / "hourly_mae.csv",
        "interval_coverage": output_dir / "interval_coverage_by_hour.csv",
        "conformal_calibration": output_dir / "conformal_calibration.csv",
    }
    cv_results.to_csv(paths["cv_results"], index=False)
    leaderboard.to_csv(paths["leaderboard"], index=False)
    predictions.to_csv(paths["predictions"], index=False)
    importance.to_csv(paths["feature_importance"], index=False)
    hourly_values = hourly_mae_table(
        test[TIMESTAMP_COLUMN], actual, point_prediction
    )
    hourly_values.to_csv(paths["hourly_mae"], index=False)
    coverage_values = interval_coverage_by_hour(
        test[TIMESTAMP_COLUMN], actual, lower_prediction, upper_prediction
    )
    coverage_values.to_csv(paths["interval_coverage"], index=False)
    conformal_rows.to_csv(paths["conformal_calibration"], index=False)

    figure_paths = {
        "forecast": figure_dir / "test_forecast.png",
        "residuals": figure_dir / "residual_diagnostics.png",
        "hourly_mae": figure_dir / "hourly_mae.png",
        "feature_importance": figure_dir / "permutation_importance.png",
        "interval_coverage": figure_dir / "interval_coverage.png",
    }
    plot_forecast(
        test[TIMESTAMP_COLUMN],
        actual,
        point_prediction,
        figure_paths["forecast"],
        lower=lower_prediction,
        upper=upper_prediction,
        interval_coverage=upper_quantile - lower_quantile,
    )
    plot_residuals(actual, point_prediction, figure_paths["residuals"])
    plot_hourly_mae(
        test[TIMESTAMP_COLUMN], actual, point_prediction, figure_paths["hourly_mae"]
    )
    plot_feature_importance(importance, figure_paths["feature_importance"])
    plot_interval_coverage(
        test[TIMESTAMP_COLUMN],
        actual,
        lower_prediction,
        upper_prediction,
        figure_paths["interval_coverage"],
        nominal_coverage=upper_quantile - lower_quantile,
    )

    environment = runtime_environment()
    code_manifest = source_manifest(root)
    combined_audit = dict(data_audit or {})
    combined_audit["feature_engineering"] = feature_audit
    combined_audit["split"] = {
        "method": (
            "chronologically later evaluation window excluded from numerical fitting "
            "and from the current run's automated candidate selection"
        ),
        "test_days": int(effective_config.get("test_days", 60)),
        "development_rows": int(len(development)),
        "test_rows": int(len(test)),
        "development_start": pd.Timestamp(
            development[TIMESTAMP_COLUMN].iloc[0]
        ).isoformat(),
        "development_end": pd.Timestamp(
            development[TIMESTAMP_COLUMN].iloc[-1]
        ).isoformat(),
        "test_start": pd.Timestamp(test[TIMESTAMP_COLUMN].iloc[0]).isoformat(),
        "test_end": pd.Timestamp(test[TIMESTAMP_COLUMN].iloc[-1]).isoformat(),
        "cv_splits": int(splitter.n_splits),
        "cv_test_days": int(splitter.test_days),
        "cv_gap_hours": int(splitter.gap_hours),
        "cv_validation_rows": [
            int(value)
            for value in cv_results.groupby("fold")["validation_rows"]
            .first()
            .sort_index()
            .tolist()
        ],
    }
    cv_selected = leaderboard.loc[selected_mask].iloc[0]
    metrics_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "primary_metric": "mae",
        "selected_point_model": selected_candidate,
        "selected_development_cv": {
            key: cv_selected[key]
            for key in (
                "cv_mae",
                "cv_mae_std",
                "cv_rmse",
                "cv_rmsle",
                "cv_r2",
                "cv_wape",
            )
        },
        "test": test_metrics,
        "interval_quantiles": [lower_quantile, upper_quantile],
        "conformal_calibration": conformal_summary,
        "split": combined_audit["split"],
        "evaluation_disclosure": {
            "labels_used_in_model_fit_or_interval_calibration": False,
            "aggregate_results_informed_project_iteration": True,
            "interpretation": (
                "time-later iterative evaluation, not a pristine never-observed "
                "confirmatory test set"
            ),
        },
    }
    selected_parameters = _json_safe(
        candidates[selected_candidate].get_params(deep=False)
    )
    trained_at = datetime.now(timezone.utc).isoformat()
    metadata = {
        "target": TARGET_COLUMN,
        "forecast_horizon_hours": 1,
        "feature_schema_version": "bike_forecast_v1",
        "clip_nonnegative": True,
        "interval_quantiles": [lower_quantile, upper_quantile],
        "selected_point_model": selected_candidate,
        "selected_point_model_parameters": selected_parameters,
        "trained_at_utc": trained_at,
        "train_start": combined_audit["split"]["development_start"],
        "train_end": combined_audit["split"]["development_end"],
        "test_start": combined_audit["split"]["test_start"],
        "test_end": combined_audit["split"]["test_end"],
        "training_rows": int(len(development)),
        "test_rows": int(len(test)),
        "data_sha256": _data_sha256(combined_audit),
        "config": _json_safe(effective_config),
        "metrics": _json_safe(metrics_payload),
        "conformal_calibration": _json_safe(conformal_summary),
        "runtime_versions": environment,
        "source_manifest": code_manifest,
        "quick": bool(quick),
    }
    artifact = create_model_artifact(
        feature_columns=feature_columns,
        point_model=point_model,
        lower_model=lower_model,
        upper_model=upper_model,
        metadata=metadata,
    )
    joblib.dump(artifact, paths["artifact"], compress=3)
    artifact_sha256 = data_module.sha256_file(paths["artifact"])

    config_payload = dict(effective_config)
    config_payload["quick"] = bool(quick)
    _write_json(paths["config"], config_payload)
    _write_json(paths["environment"], environment)
    _write_json(paths["source_manifest"], code_manifest)
    _write_json(paths["audit"], combined_audit)
    _write_json(paths["metrics"], metrics_payload)

    run_summary = {
        "status": "success",
        "schema_version": "1.0",
        "trained_at_utc": trained_at,
        "selected_point_model": selected_candidate,
        "primary_test_mae": test_metrics["point"]["mae"],
        "artifact_path": paths["artifact"].relative_to(root).as_posix(),
        "artifact_sha256": artifact_sha256,
        "source_manifest_sha256": code_manifest["combined_sha256"],
        "table_paths": {
            key: value.relative_to(root).as_posix()
            for key, value in paths.items()
            if key
            in {
                "leaderboard",
                "cv_results",
                "predictions",
                "feature_importance",
                "hourly_mae",
                "interval_coverage",
                "conformal_calibration",
            }
        },
        "figure_paths": {
            key: value.relative_to(root).as_posix()
            for key, value in figure_paths.items()
        },
        "metrics_path": paths["metrics"].relative_to(root).as_posix(),
        "config_path": paths["config"].relative_to(root).as_posix(),
        "environment_path": paths["environment"].relative_to(root).as_posix(),
        "source_manifest_path": paths["source_manifest"].relative_to(root).as_posix(),
        "audit_path": paths["audit"].relative_to(root).as_posix(),
        "quick": bool(quick),
    }
    _write_json(paths["run_summary"], run_summary)

    return {
        **run_summary,
        "run_summary_path": str(paths["run_summary"]),
        "leaderboard_path": str(paths["leaderboard"]),
        "cv_results_path": str(paths["cv_results"]),
        "predictions_path": str(paths["predictions"]),
        "metrics": _json_safe(metrics_payload),
    }


def run_training(
    project_root: str | Path,
    config_path: str | Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Download/audit data, train models, and write the complete result bundle."""

    root = Path(project_root).resolve()
    config = load_training_config(config_path, project_root=root)
    data_config = config.get("data", {})
    if not isinstance(data_config, Mapping):
        raise ValueError("config data section must be an object")
    raw_dir_value = data_config.get("raw_dir", "data/raw")
    raw_dir = Path(raw_dir_value)
    if not raw_dir.is_absolute():
        raw_dir = root / raw_dir
    prepare_kwargs: dict[str, Any] = {}
    if "url" in data_config:
        prepare_kwargs["url"] = str(data_config["url"])
    if "expected_sha256" in data_config:
        prepare_kwargs["expected_sha256"] = data_config["expected_sha256"]
    raw_frame, audit = data_module.prepare_dataset(raw_dir, **prepare_kwargs)
    feature_table = feature_module.build_feature_table(raw_frame)
    return train_feature_table(
        feature_table,
        project_root=root,
        config=config,
        data_audit=audit,
        quick=quick,
    )


__all__ = [
    "ARTIFACT_FILENAME",
    "ARTIFACT_SCHEMA_VERSION",
    "CalendarTimeSeriesSplit",
    "DEFAULT_CONFIG",
    "create_model_artifact",
    "calibrate_quantile_interval_oof",
    "cross_validate_models",
    "fit_final_models",
    "finite_sample_conformal_offset",
    "load_training_config",
    "make_calendar_time_series_split",
    "make_time_series_split",
    "prepare_feature_table",
    "run_training",
    "runtime_environment",
    "source_manifest",
    "select_point_model",
    "summarize_cv_results",
    "temporal_holdout_split",
    "temporal_train_test_split",
    "train_feature_table",
    "validate_model_features",
]
