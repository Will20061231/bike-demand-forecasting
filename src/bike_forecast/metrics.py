"""Metrics and prediction post-processing for count forecasts.

All public metric helpers accept one-dimensional array-like inputs and return
plain Python ``float`` values so their results can be serialized directly to
JSON.  Point predictions are clipped at zero by default because bicycle demand
is a non-negative count.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import r2_score


def _as_float_vector(values: ArrayLike, *, name: str) -> NDArray[np.float64]:
    """Return *values* as a validated one-dimensional float array."""

    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        array = np.ravel(array)
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array.astype(np.float64, copy=False)


def _paired_vectors(
    y_true: ArrayLike, y_pred: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    actual = _as_float_vector(y_true, name="y_true")
    predicted = _as_float_vector(y_pred, name="y_pred")
    if actual.shape != predicted.shape:
        raise ValueError(
            "y_true and y_pred must have the same number of observations "
            f"({actual.size} != {predicted.size})"
        )
    return actual, predicted


def clip_nonnegative(values: ArrayLike) -> NDArray[np.float64]:
    """Clip count predictions to the physically meaningful range ``[0, inf)``."""

    array = np.asarray(values, dtype=float)
    return np.maximum(array, 0.0)


def regression_metrics(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    clip_predictions: bool = True,
) -> dict[str, float]:
    """Calculate the project's five point-forecast metrics.

    WAPE is undefined when the total absolute actual demand is zero.  In that
    case this function returns ``NaN`` (rather than an arbitrary large number).
    A constant target likewise gives ``NaN`` for R-squared because there is no
    target variance to explain.
    """

    actual, predicted = _paired_vectors(y_true, y_pred)
    if np.any(actual < 0):
        raise ValueError("y_true must be non-negative for count metrics")
    if clip_predictions:
        predicted = clip_nonnegative(predicted)
    elif np.any(predicted < 0):
        raise ValueError("y_pred must be non-negative when clipping is disabled")

    errors = predicted - actual
    absolute_errors = np.abs(errors)
    mae = float(np.mean(absolute_errors))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    rmsle = float(
        np.sqrt(np.mean(np.square(np.log1p(predicted) - np.log1p(actual))))
    )

    denominator = float(np.sum(np.abs(actual)))
    wape = float(np.sum(absolute_errors) / denominator) if denominator > 0 else float("nan")
    r2 = float(r2_score(actual, predicted)) if actual.size >= 2 and np.ptp(actual) > 0 else float("nan")

    return {
        "mae": mae,
        "rmse": rmse,
        "rmsle": rmsle,
        "r2": r2,
        "wape": wape,
    }


def normalize_prediction_interval(
    lower: ArrayLike,
    upper: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Clip interval endpoints at zero and fix any quantile crossing."""

    low = _as_float_vector(lower, name="lower")
    high = _as_float_vector(upper, name="upper")
    if low.shape != high.shape:
        raise ValueError("lower and upper must have the same number of observations")
    low = clip_nonnegative(low)
    high = clip_nonnegative(high)
    return np.minimum(low, high), np.maximum(low, high)


def interval_metrics(
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
) -> dict[str, float]:
    """Return empirical interval coverage and mean/median interval width.

    Quantile crossing is repaired observation-by-observation before the metrics
    are calculated.  Coverage includes observations exactly on an endpoint.
    """

    actual = _as_float_vector(y_true, name="y_true")
    low, high = normalize_prediction_interval(lower, upper)
    if actual.shape != low.shape:
        raise ValueError("y_true, lower, and upper must have the same length")
    if np.any(actual < 0):
        raise ValueError("y_true must be non-negative for count metrics")

    widths = high - low
    covered = (actual >= low) & (actual <= high)
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }


def evaluate_forecast(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    lower: ArrayLike | None = None,
    upper: ArrayLike | None = None,
) -> dict[str, Any]:
    """Evaluate a point forecast and, when supplied, its prediction interval."""

    result: dict[str, Any] = {"point": regression_metrics(y_true, y_pred)}
    if (lower is None) != (upper is None):
        raise ValueError("lower and upper must either both be supplied or both omitted")
    if lower is not None and upper is not None:
        result["interval"] = interval_metrics(y_true, lower, upper)
    return result


def flatten_metrics(
    metrics: Mapping[str, Any], *, prefix: str = ""
) -> dict[str, float]:
    """Flatten nested metric dictionaries for leaderboard rows."""

    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        output_key = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(flatten_metrics(value, prefix=output_key))
        else:
            flattened[output_key] = float(value)
    return flattened


# Descriptive aliases retained for callers that prefer ``compute_*`` names.
compute_regression_metrics = regression_metrics
compute_interval_metrics = interval_metrics


__all__ = [
    "clip_nonnegative",
    "compute_interval_metrics",
    "compute_regression_metrics",
    "evaluate_forecast",
    "flatten_metrics",
    "interval_metrics",
    "normalize_prediction_interval",
    "regression_metrics",
]
