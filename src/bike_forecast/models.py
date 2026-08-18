"""Model and baseline factories for leakage-safe bike-demand forecasting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .metrics import clip_nonnegative, normalize_prediction_interval


DEFAULT_RANDOM_STATE = 42
BASELINE_LAGS: dict[str, int] = {
    "naive_lag1": 1,
    "naive_lag24": 24,
    "naive_lag168": 168,
}


class PredictionOffsetRegressor(BaseEstimator, RegressorMixin):
    """Apply a fixed conformal offset to a fitted endpoint estimator.

    The wrapped estimator remains the independently fitted quantile model.  A
    negative offset expands the lower endpoint downward and a positive offset
    expands the upper endpoint upward.  Keeping the correction in ``predict``
    ensures batch evaluation, CLI inference, and API inference use precisely
    the same calibrated interval.
    """

    def __init__(self, estimator: RegressorMixin, offset: float = 0.0) -> None:
        self.estimator = estimator
        self.offset = offset

    def fit(self, X: ArrayLike | pd.DataFrame, y: ArrayLike) -> "PredictionOffsetRegressor":
        self.estimator.fit(X, y)
        return self

    def predict(self, X: ArrayLike | pd.DataFrame) -> NDArray[np.float64]:
        prediction = np.asarray(self.estimator.predict(X), dtype=float).reshape(-1)
        return prediction + float(self.offset)


def resolve_lag_column(frame: pd.DataFrame, lag: int) -> str:
    """Resolve a lag feature while preferring the project's canonical name."""

    candidates = (
        f"cnt_lag_{lag}",
        f"lag_{lag}",
        f"cnt_lag_{lag}h",
        f"lag_{lag}h",
        f"demand_lag_{lag}",
    )
    for column in candidates:
        if column in frame.columns:
            return column
    raise KeyError(
        f"No feature column found for lag {lag}. Expected one of: "
        + ", ".join(candidates)
    )


def naive_baseline_predictions(
    frame: pd.DataFrame,
    *,
    blend_weights: tuple[float, ...] = (0.2, 0.3, 0.5),
) -> pd.DataFrame:
    """Build lag-1, lag-24, lag-168 and daily/weekly blend forecasts.

    The default blend combines recent, daily, and weekly history with fixed
    weights ``0.2/0.3/0.5``.  It does not use the current target, and therefore
    remains valid for one-hour-ahead rolling-origin evaluation.  A two-weight
    tuple is also accepted as a daily/weekly-only blend.
    """

    if len(blend_weights) not in (2, 3) or not np.all(np.isfinite(blend_weights)):
        raise ValueError("blend_weights must contain two or three finite numbers")
    weight_sum = float(sum(blend_weights))
    if weight_sum <= 0 or min(blend_weights) < 0:
        raise ValueError("blend_weights must be non-negative with a positive sum")
    normalized_weights = tuple(float(v) / weight_sum for v in blend_weights)

    predictions = pd.DataFrame(index=frame.index)
    for name, lag in BASELINE_LAGS.items():
        column = resolve_lag_column(frame, lag)
        predictions[name] = clip_nonnegative(frame[column].to_numpy(dtype=float))
    if len(normalized_weights) == 3:
        recent_weight, daily_weight, weekly_weight = normalized_weights
        blend_values = predictions[
            ["naive_lag1", "naive_lag24", "naive_lag168"]
        ].to_numpy(dtype=float)
        weights = np.asarray(
            [recent_weight, daily_weight, weekly_weight], dtype=float
        )
    else:
        daily_weight, weekly_weight = normalized_weights
        blend_values = predictions[["naive_lag24", "naive_lag168"]].to_numpy(
            dtype=float
        )
        weights = np.asarray([daily_weight, weekly_weight], dtype=float)
    # Gaps in the source series legitimately make an exact timestamp lag
    # unavailable.  The blend re-normalizes only over available historical
    # values instead of filling a gap with a row-shifted (wrong-hour) target.
    available = np.isfinite(blend_values)
    available_weight = np.sum(available * weights, axis=1)
    weighted_sum = np.nansum(blend_values * weights, axis=1)
    blended = np.divide(
        weighted_sum,
        available_weight,
        out=np.full(len(frame), np.nan, dtype=float),
        where=available_weight > 0,
    )
    predictions["naive_blend"] = clip_nonnegative(blended)
    return predictions


def build_ridge_model(
    alpha: float = 1.0,
    *,
    log_target: bool = False,
) -> RegressorMixin:
    """Create a median-imputed, standardized Ridge regression pipeline.

    Predictions are clipped by the shared prediction helper rather than hidden
    inside the estimator.  ``log_target=True`` remains available for explicit
    experiments, but is not the default because exponentiating a linear model
    can amplify time-trend extrapolation at later validation folds.
    """

    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=float(alpha))),
        ]
    )
    if not log_target:
        return pipeline
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def build_hist_gradient_boosting_model(
    *,
    loss: str = "poisson",
    quantile: float | None = None,
    learning_rate: float = 0.08,
    max_iter: int = 350,
    max_leaf_nodes: int = 31,
    min_samples_leaf: int = 20,
    l2_regularization: float = 1.0,
    early_stopping: bool | str = False,
    random_state: int = DEFAULT_RANDOM_STATE,
    **overrides: Any,
) -> HistGradientBoostingRegressor:
    """Create a configured histogram gradient boosting count regressor."""

    if loss == "quantile":
        if quantile is None or not 0 < quantile < 1:
            raise ValueError("quantile loss requires a quantile strictly between 0 and 1")
    elif quantile is not None:
        raise ValueError("quantile may only be set when loss='quantile'")

    parameters: dict[str, Any] = {
        "loss": loss,
        "learning_rate": float(learning_rate),
        "max_iter": int(max_iter),
        "max_leaf_nodes": int(max_leaf_nodes),
        "min_samples_leaf": int(min_samples_leaf),
        "l2_regularization": float(l2_regularization),
        "early_stopping": early_stopping,
        "random_state": int(random_state),
    }
    if loss == "quantile":
        parameters["quantile"] = float(quantile)  # type: ignore[arg-type]
    parameters.update(overrides)
    return HistGradientBoostingRegressor(**parameters)


def _filtered_hist_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    if config is None:
        return {}
    allowed = {
        "loss",
        "learning_rate",
        "max_iter",
        "max_leaf_nodes",
        "min_samples_leaf",
        "l2_regularization",
        "early_stopping",
        "max_bins",
        "max_depth",
        "tol",
        "validation_fraction",
        "n_iter_no_change",
    }
    return {key: value for key, value in config.items() if key in allowed}


def build_point_model_candidates(
    config: Mapping[str, Any] | None = None,
    *,
    quick: bool = False,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, RegressorMixin]:
    """Return the deterministic small search space used by time-series CV."""

    full_config = dict(config or {})
    ridge_alphas: Sequence[float] = full_config.get(
        "ridge_alphas", [0.1, 1.0, 10.0]
    )
    if quick:
        ridge_alphas = [1.0]

    candidates: dict[str, RegressorMixin] = {}
    for alpha in ridge_alphas:
        alpha_value = float(alpha)
        candidates[f"ridge_alpha_{alpha_value:g}"] = build_ridge_model(alpha_value)

    base = _filtered_hist_config(full_config.get("point_model", full_config))
    base.setdefault("loss", "poisson")
    if base["loss"] != "poisson":
        raise ValueError("the point HistGradientBoosting candidate must use poisson loss")
    if quick:
        base["max_iter"] = min(int(base.get("max_iter", 350)), 80)
    candidates["histgb_poisson_base"] = build_hist_gradient_boosting_model(
        random_state=random_state, **base
    )

    if not quick:
        reference = dict(base)
        reference.update(
            {
                "learning_rate": 0.08,
                "max_iter": 300,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 20,
                "l2_regularization": 1.0,
            }
        )
        candidates["histgb_poisson_iter300"] = build_hist_gradient_boosting_model(
            random_state=random_state, **reference
        )

        shallow = dict(base)
        shallow.update(
            {
                "max_leaf_nodes": min(int(base.get("max_leaf_nodes", 31)), 15),
                "min_samples_leaf": max(int(base.get("min_samples_leaf", 20)), 30),
            }
        )
        candidates["histgb_poisson_shallow"] = build_hist_gradient_boosting_model(
            random_state=random_state, **shallow
        )

        regularized = dict(base)
        regularized.update(
            {
                "learning_rate": min(float(base.get("learning_rate", 0.08)), 0.05),
                "l2_regularization": max(
                    float(base.get("l2_regularization", 1.0)), 5.0
                ),
            }
        )
        candidates["histgb_poisson_regularized"] = (
            build_hist_gradient_boosting_model(
                random_state=random_state, **regularized
            )
        )
    return candidates


def build_quantile_models(
    config: Mapping[str, Any] | None = None,
    *,
    lower_quantile: float = 0.05,
    upper_quantile: float = 0.95,
    quick: bool = False,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[HistGradientBoostingRegressor, HistGradientBoostingRegressor]:
    """Create the lower and upper quantile models for a central interval."""

    if not 0 < lower_quantile < upper_quantile < 1:
        raise ValueError("quantiles must satisfy 0 < lower < upper < 1")
    parameters = _filtered_hist_config(config)
    parameters.pop("loss", None)
    if quick:
        parameters["max_iter"] = min(int(parameters.get("max_iter", 350)), 80)
    lower = build_hist_gradient_boosting_model(
        loss="quantile",
        quantile=lower_quantile,
        random_state=random_state,
        **parameters,
    )
    upper = build_hist_gradient_boosting_model(
        loss="quantile",
        quantile=upper_quantile,
        random_state=random_state,
        **parameters,
    )
    return lower, upper


def predict_nonnegative(
    model: RegressorMixin, X: ArrayLike | pd.DataFrame
) -> NDArray[np.float64]:
    """Predict with an arbitrary sklearn regressor and clip to non-negative."""

    prediction = np.asarray(model.predict(X), dtype=float).reshape(-1)
    if not np.all(np.isfinite(prediction)):
        raise ValueError("model produced NaN or infinite predictions")
    return clip_nonnegative(prediction)


def predict_interval(
    lower_model: RegressorMixin,
    upper_model: RegressorMixin,
    X: ArrayLike | pd.DataFrame,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Predict and normalize a lower/upper quantile interval."""

    lower = predict_nonnegative(lower_model, X)
    upper = predict_nonnegative(upper_model, X)
    return normalize_prediction_interval(lower, upper)


# Backward-friendly concise aliases for external callers.
make_ridge_pipeline = build_ridge_model
make_poisson_model = build_hist_gradient_boosting_model
make_naive_predictions = naive_baseline_predictions


__all__ = [
    "BASELINE_LAGS",
    "DEFAULT_RANDOM_STATE",
    "PredictionOffsetRegressor",
    "build_hist_gradient_boosting_model",
    "build_point_model_candidates",
    "build_quantile_models",
    "build_ridge_model",
    "make_naive_predictions",
    "make_poisson_model",
    "make_ridge_pipeline",
    "naive_baseline_predictions",
    "predict_interval",
    "predict_nonnegative",
    "resolve_lag_column",
]
