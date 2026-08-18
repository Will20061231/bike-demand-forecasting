"""Non-interactive diagnostic plots for the training pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import ArrayLike  # noqa: E402


plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 220,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _output_path(path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _vector(values: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a non-empty finite vector")
    return array


def _timestamps(values: Any, expected_length: int) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(values, errors="raise"))
    if len(index) != expected_length:
        raise ValueError("timestamps and predictions must have the same length")
    return index


def plot_forecast(
    timestamps: Any,
    y_true: ArrayLike,
    y_pred: ArrayLike,
    path: str | Path,
    *,
    lower: ArrayLike | None = None,
    upper: ArrayLike | None = None,
    interval_coverage: float = 0.90,
    max_points: int | None = 24 * 14,
    title: str = "Chronological bike demand evaluation",
) -> Path:
    """Plot observed and predicted demand, optionally with a central interval."""

    actual = _vector(y_true, "y_true")
    predicted = _vector(y_pred, "y_pred")
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same length")
    time_index = _timestamps(timestamps, len(actual))
    low = _vector(lower, "lower") if lower is not None else None
    high = _vector(upper, "upper") if upper is not None else None
    if (low is None) != (high is None):
        raise ValueError("lower and upper must both be supplied")
    if low is not None and (low.shape != actual.shape or high.shape != actual.shape):
        raise ValueError("interval endpoints must have the same length as y_true")
    if not 0 < interval_coverage < 1:
        raise ValueError("interval_coverage must be strictly between 0 and 1")

    start = max(0, len(actual) - max_points) if max_points else 0
    selection = slice(start, None)
    fig, ax = plt.subplots(figsize=(13, 5.2))
    if low is not None and high is not None:
        ax.fill_between(
            time_index[selection],
            low[selection],
            high[selection],
            color="#4C78A8",
            alpha=0.18,
            label=f"{interval_coverage:.0%} prediction interval",
            linewidth=0,
        )
    ax.plot(
        time_index[selection],
        actual[selection],
        color="#333333",
        linewidth=1.15,
        label="Observed",
    )
    ax.plot(
        time_index[selection],
        predicted[selection],
        color="#E45756",
        linewidth=1.05,
        label="Forecast",
    )
    ax.set(title=title, xlabel="Timestamp", ylabel="Hourly rentals")
    ax.legend(loc="upper left", ncols=3)
    fig.autofmt_xdate()
    fig.tight_layout()
    output = _output_path(path)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_residuals(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    path: str | Path,
    *,
    title: str = "Chronological residual diagnostics",
) -> Path:
    """Plot residuals against fitted values and their distribution."""

    actual = _vector(y_true, "y_true")
    predicted = _vector(y_pred, "y_pred")
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same length")
    residuals = actual - predicted

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].scatter(predicted, residuals, s=11, alpha=0.35, color="#4C78A8")
    axes[0].axhline(0, color="#E45756", linewidth=1.2)
    axes[0].set(xlabel="Forecast", ylabel="Residual (observed - forecast)")
    axes[1].hist(residuals, bins=40, color="#72B7B2", alpha=0.9)
    axes[1].axvline(0, color="#E45756", linewidth=1.2)
    axes[1].set(xlabel="Residual", ylabel="Hours")
    fig.suptitle(title)
    fig.tight_layout()
    output = _output_path(path)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def hourly_mae_table(
    timestamps: Any, y_true: ArrayLike, y_pred: ArrayLike
) -> pd.DataFrame:
    """Return hour-of-day MAE and observation counts."""

    actual = _vector(y_true, "y_true")
    predicted = _vector(y_pred, "y_pred")
    if actual.shape != predicted.shape:
        raise ValueError("y_true and y_pred must have the same length")
    time_index = _timestamps(timestamps, len(actual))
    table = pd.DataFrame(
        {"hour": time_index.hour, "absolute_error": np.abs(actual - predicted)}
    )
    return (
        table.groupby("hour", as_index=False)
        .agg(mae=("absolute_error", "mean"), observations=("absolute_error", "size"))
        .set_index("hour")
        .reindex(range(24), fill_value=0)
        .reset_index()
    )


def plot_hourly_mae(
    timestamps: Any,
    y_true: ArrayLike,
    y_pred: ArrayLike,
    path: str | Path,
    *,
    title: str = "MAE by hour of day",
) -> Path:
    """Plot held-out mean absolute error for each hour of day."""

    values = hourly_mae_table(timestamps, y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    ax.bar(values["hour"], values["mae"], color="#4C78A8", width=0.82)
    ax.set(
        title=title,
        xlabel="Hour of day",
        ylabel="Mean absolute error",
        xticks=range(0, 24, 2),
    )
    fig.tight_layout()
    output = _output_path(path)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_feature_importance(
    importance: pd.DataFrame,
    path: str | Path,
    *,
    top_n: int = 20,
    title: str = "Permutation feature importance",
) -> Path:
    """Plot the largest held-out permutation importances by MAE increase."""

    required = {"feature", "importance_mean"}
    missing = required.difference(importance.columns)
    if missing:
        raise ValueError(f"importance table is missing columns: {sorted(missing)}")
    values = (
        importance.loc[:, ["feature", "importance_mean"]]
        .dropna()
        .sort_values("importance_mean", ascending=False)
        .head(top_n)
        .sort_values("importance_mean")
    )
    if values.empty:
        raise ValueError("importance table has no finite rows")
    fig_height = max(4.5, 0.31 * len(values) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    colors = np.where(values["importance_mean"] >= 0, "#4C78A8", "#BAB0AC")
    ax.barh(values["feature"], values["importance_mean"], color=colors)
    ax.axvline(0, color="#444444", linewidth=0.9)
    ax.set(title=title, xlabel="Increase in MAE after permutation", ylabel="")
    fig.tight_layout()
    output = _output_path(path)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


def interval_coverage_by_hour(
    timestamps: Any,
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
) -> pd.DataFrame:
    """Return empirical coverage and interval width grouped by hour of day."""

    actual = _vector(y_true, "y_true")
    low = _vector(lower, "lower")
    high = _vector(upper, "upper")
    if not (actual.shape == low.shape == high.shape):
        raise ValueError("y_true, lower, and upper must have the same length")
    time_index = _timestamps(timestamps, len(actual))
    normalized_low = np.minimum(low, high)
    normalized_high = np.maximum(low, high)
    table = pd.DataFrame(
        {
            "hour": time_index.hour,
            "covered": (actual >= normalized_low) & (actual <= normalized_high),
            "width": normalized_high - normalized_low,
        }
    )
    return (
        table.groupby("hour", as_index=False)
        .agg(
            coverage=("covered", "mean"),
            mean_width=("width", "mean"),
            observations=("covered", "size"),
        )
        .set_index("hour")
        .reindex(range(24))
        .reset_index()
    )


def plot_interval_coverage(
    timestamps: Any,
    y_true: ArrayLike,
    lower: ArrayLike,
    upper: ArrayLike,
    path: str | Path,
    *,
    nominal_coverage: float = 0.90,
    title: str = "Prediction interval diagnostics by hour",
) -> Path:
    """Plot empirical coverage and mean width for each hour of day."""

    values = interval_coverage_by_hour(timestamps, y_true, lower, upper)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(values["hour"], values["coverage"], color="#72B7B2", alpha=0.9)
    ax.axhline(
        nominal_coverage,
        color="#E45756",
        linestyle="--",
        linewidth=1.3,
        label=f"Nominal {nominal_coverage:.0%}",
    )
    ax.set(
        xlabel="Hour of day",
        ylabel="Empirical coverage",
        ylim=(0, 1.05),
        xticks=range(0, 24, 2),
    )
    width_ax = ax.twinx()
    width_ax.plot(
        values["hour"],
        values["mean_width"],
        color="#F58518",
        marker="o",
        markersize=3,
        linewidth=1.2,
        label="Mean width",
    )
    width_ax.set_ylabel("Mean interval width")
    handles, labels = ax.get_legend_handles_labels()
    handles2, labels2 = width_ax.get_legend_handles_labels()
    ax.legend(handles + handles2, labels + labels2, loc="lower right")
    ax.set_title(title)
    fig.tight_layout()
    output = _output_path(path)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output


__all__ = [
    "hourly_mae_table",
    "interval_coverage_by_hour",
    "plot_feature_importance",
    "plot_forecast",
    "plot_hourly_mae",
    "plot_interval_coverage",
    "plot_residuals",
]
