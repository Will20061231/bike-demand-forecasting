"""Post-selection ablation, robustness, and error-slice diagnostics.

The routines in this module deliberately run *after* the deployed model has
been selected and frozen.  Ablation estimators are fresh clones of the point
model stored in the trusted project artifact and are fitted on the development
partition only.  Robustness checks never refit: they perturb the later-window
evaluation features passed to the already-fitted artifact model.  Consequently,
none of the diagnostic results can alter the selected model or its
hyperparameters.  Aggregate results from this window informed project
iteration, so it is not represented as a pristine confirmatory test set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from .data import load_hour_data
from .features import (
    CALENDAR_FEATURE_COLUMNS,
    MODEL_FEATURE_COLUMNS,
    WEATHER_FEATURE_COLUMNS,
    build_feature_table,
)
from .inference import load_artifact
from .metrics import regression_metrics
from .models import predict_nonnegative
from .train import prepare_feature_table, temporal_holdout_split


ARTIFACT_RELATIVE_PATH = Path("artifacts") / "bike_demand_forecast.joblib"
ANALYSIS_TEST_DAYS = 60
METRIC_COLUMNS: tuple[str, ...] = ("mae", "rmse", "rmsle", "r2", "wape")
ERROR_METRIC_COLUMNS: tuple[str, ...] = ("mae", "rmse", "wape", "bias")

ABLATION_DESCRIPTIONS: dict[str, str] = {
    "full": "All frozen artifact features (development-only refit)",
    "no_recent_lags": "Remove cnt lags 1, 2, and 3 hours",
    "no_history": "Remove every cnt_* lag and rolling-history feature",
    "no_weather": "Remove the complete declared weather feature block",
    "calendar_weather_only": "Use only declared calendar and weather features",
}

ROBUSTNESS_DESCRIPTIONS: dict[str, str] = {
    "unperturbed": "Frozen artifact model on the original later-window features",
    "lag1_nan": "Set cnt_lag_1 to NaN at evaluation time",
    "short_lags_nan": (
        "Set cnt_lag_1, cnt_lag_2, and cnt_lag_3 to NaN at evaluation time"
    ),
    "all_history_nan": "Set every cnt_* feature to NaN at evaluation time",
    "weather_nan": "Set every declared weather feature to NaN at evaluation time",
}


def _is_recent_lag(column: str) -> bool:
    """Recognize canonical and compact spellings for 1/2/3-hour count lags."""

    compact = column.replace("_", "").lower()
    return compact in {"cntlag1", "cntlag2", "cntlag3"}


def build_ablation_feature_sets(
    feature_columns: Sequence[str],
) -> dict[str, list[str]]:
    """Return the five pre-declared feature sets used by the ablation study."""

    columns = list(feature_columns)
    if not columns:
        raise ValueError("feature_columns cannot be empty")
    if len(columns) != len(set(columns)):
        raise ValueError("feature_columns contains duplicate names")

    calendar_weather = set(CALENDAR_FEATURE_COLUMNS) | set(WEATHER_FEATURE_COLUMNS)
    feature_sets = {
        "full": columns,
        "no_recent_lags": [column for column in columns if not _is_recent_lag(column)],
        "no_history": [column for column in columns if not column.startswith("cnt_")],
        "no_weather": [
            column for column in columns if column not in WEATHER_FEATURE_COLUMNS
        ],
        "calendar_weather_only": [
            column for column in columns if column in calendar_weather
        ],
    }
    empty = [name for name, values in feature_sets.items() if not values]
    if empty:
        raise ValueError(f"ablation feature set(s) cannot be empty: {empty}")
    return feature_sets


def build_robustness_perturbations(
    feature_columns: Sequence[str],
) -> dict[str, list[str]]:
    """Return columns set to missing in each frozen-model robustness scenario."""

    columns = list(feature_columns)
    lag1 = [column for column in columns if column.replace("_", "").lower() == "cntlag1"]
    short_lags = [column for column in columns if _is_recent_lag(column)]
    all_history = [column for column in columns if column.startswith("cnt_")]
    weather = [column for column in columns if column in WEATHER_FEATURE_COLUMNS]
    perturbations = {
        "unperturbed": [],
        "lag1_nan": lag1,
        "short_lags_nan": short_lags,
        "all_history_nan": all_history,
        "weather_nan": weather,
    }
    missing_designs = [
        name
        for name, values in perturbations.items()
        if name != "unperturbed" and not values
    ]
    if missing_designs:
        raise ValueError(
            "artifact features do not support robustness scenario(s): "
            + ", ".join(missing_designs)
        )
    return perturbations


def _relative_change_percent(value: float, reference: float) -> float:
    if not math.isfinite(value) or not math.isfinite(reference) or reference == 0:
        return float("nan")
    return float(100.0 * (value - reference) / abs(reference))


def add_relative_degradation(
    results: pd.DataFrame,
    *,
    baseline_scenario: str,
) -> pd.DataFrame:
    """Add percent degradation relative to a named row.

    MAE, RMSE, RMSLE, and WAPE degrade when they increase.  R-squared degrades
    when it decreases, so its sign is intentionally reversed.  Negative values
    therefore mean an apparent improvement for every metric.
    """

    required = {"scenario", *METRIC_COLUMNS}
    missing = sorted(required.difference(results.columns))
    if missing:
        raise KeyError(f"results missing required columns: {missing}")
    matches = results.loc[results["scenario"] == baseline_scenario]
    if len(matches) != 1:
        raise ValueError(
            f"baseline scenario {baseline_scenario!r} must occur exactly once"
        )

    output = results.copy()
    baseline = matches.iloc[0]
    for metric in METRIC_COLUMNS:
        column = f"{metric}_degradation_pct_vs_full"
        if metric == "r2":
            reference = float(baseline[metric])
            output[column] = [
                (
                    float(100.0 * (reference - float(value)) / abs(reference))
                    if math.isfinite(float(value))
                    and math.isfinite(reference)
                    and reference != 0
                    else float("nan")
                )
                for value in output[metric]
            ]
        else:
            output[column] = [
                _relative_change_percent(float(value), float(baseline[metric]))
                for value in output[metric]
            ]
        # Make the exact reference row numerically stable and visually clean.
        output.loc[output["scenario"] == baseline_scenario, column] = 0.0
    return output


def evaluate_error_slices(
    test_frame: pd.DataFrame,
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
) -> pd.DataFrame:
    """Calculate MAE/RMSE/WAPE/bias for hour, workday, weather, and month."""

    required = {"timestamp", "workingday", "weathersit"}
    missing = sorted(required.difference(test_frame.columns))
    if missing:
        raise KeyError(f"test_frame missing slice columns: {missing}")
    actual = np.asarray(y_true, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(test_frame) != actual.size or actual.shape != predicted.shape:
        raise ValueError("test_frame, y_true, and y_pred must have the same length")
    if actual.size == 0 or not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("slice inputs must contain finite observations")

    timestamps = pd.to_datetime(test_frame["timestamp"], errors="raise")
    dimensions: dict[str, pd.Series] = {
        "hour": pd.Series(timestamps.dt.hour.to_numpy(), index=test_frame.index),
        "workingday": pd.to_numeric(test_frame["workingday"], errors="raise"),
        "weathersit": pd.to_numeric(test_frame["weathersit"], errors="raise"),
        "month": pd.Series(timestamps.dt.month.to_numpy(), index=test_frame.index),
    }
    rows: list[dict[str, Any]] = []
    positions = np.arange(actual.size)
    for dimension, values in dimensions.items():
        grouping = pd.DataFrame(
            {"position": positions, "slice_value": values.to_numpy()}
        )
        for slice_value, group in grouping.groupby(
            "slice_value", sort=True, dropna=False
        ):
            index = group["position"].to_numpy(dtype=int)
            group_actual = actual[index]
            group_predicted = predicted[index]
            errors = group_predicted - group_actual
            absolute_errors = np.abs(errors)
            denominator = float(np.sum(np.abs(group_actual)))
            if pd.isna(slice_value):
                display_value = "missing"
            elif float(slice_value).is_integer():
                display_value = str(int(slice_value))
            else:
                display_value = str(float(slice_value))
            rows.append(
                {
                    "slice_dimension": dimension,
                    "slice_value": display_value,
                    "mae": float(np.mean(absolute_errors)),
                    "rmse": float(np.sqrt(np.mean(np.square(errors)))),
                    "wape": (
                        float(np.sum(absolute_errors) / denominator)
                        if denominator > 0
                        else float("nan")
                    ),
                    # Positive bias means systematic over-prediction.
                    "bias": float(np.mean(errors)),
                    "count": int(index.size),
                }
            )
    return pd.DataFrame(rows)


def _validate_artifact_split(
    artifact: Mapping[str, Any],
    development: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, Any]:
    metadata = artifact.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise ValueError("artifact metadata must be a mapping")
    configured_days = int(
        metadata.get("config", {}).get("test_days", ANALYSIS_TEST_DAYS)
        if isinstance(metadata.get("config", {}), Mapping)
        else ANALYSIS_TEST_DAYS
    )
    if configured_days != ANALYSIS_TEST_DAYS:
        raise ValueError(
            f"artifact used test_days={configured_days}; expected {ANALYSIS_TEST_DAYS}"
        )

    actual = {
        "test_days": ANALYSIS_TEST_DAYS,
        "development_rows": int(len(development)),
        "test_rows": int(len(test)),
        "development_start": pd.Timestamp(development["timestamp"].iloc[0]).isoformat(),
        "development_end": pd.Timestamp(development["timestamp"].iloc[-1]).isoformat(),
        "test_start": pd.Timestamp(test["timestamp"].iloc[0]).isoformat(),
        "test_end": pd.Timestamp(test["timestamp"].iloc[-1]).isoformat(),
    }
    for key in ("train_start", "train_end", "test_start", "test_end"):
        if key not in metadata:
            continue
        actual_key = {
            "train_start": "development_start",
            "train_end": "development_end",
            "test_start": "test_start",
            "test_end": "test_end",
        }[key]
        if pd.Timestamp(metadata[key]) != pd.Timestamp(actual[actual_key]):
            raise ValueError(
                f"reconstructed split {actual_key}={actual[actual_key]} does not "
                f"match artifact {key}={metadata[key]}"
            )
    for key, actual_key in (("training_rows", "development_rows"), ("test_rows", "test_rows")):
        if key in metadata and int(metadata[key]) != actual[actual_key]:
            raise ValueError(
                f"reconstructed {actual_key}={actual[actual_key]} does not match "
                f"artifact {key}={metadata[key]}"
            )
    actual["matches_artifact_metadata"] = True
    return actual


def _metrics_row(
    *,
    scenario: str,
    description: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_count: int,
    affected_features: Sequence[str],
    affected_field_name: str,
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "description": description,
        "feature_count": int(feature_count),
        "affected_feature_count": int(len(affected_features)),
        affected_field_name: "|".join(affected_features),
        **regression_metrics(y_true, y_pred),
    }


def _run_ablation(
    artifact: Mapping[str, Any],
    development: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    feature_columns = list(artifact["feature_columns"])
    feature_sets = build_ablation_feature_sets(feature_columns)
    y_development = development["cnt"].to_numpy(dtype=float)
    y_test = test["cnt"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    for scenario, selected_features in feature_sets.items():
        estimator = clone(artifact["point_model"])
        estimator.fit(development.loc[:, selected_features], y_development)
        prediction = predict_nonnegative(estimator, test.loc[:, selected_features])
        removed = [column for column in feature_columns if column not in selected_features]
        rows.append(
            _metrics_row(
                scenario=scenario,
                description=ABLATION_DESCRIPTIONS[scenario],
                y_true=y_test,
                y_pred=prediction,
                feature_count=len(selected_features),
                affected_features=removed,
                affected_field_name="removed_features",
            )
        )
    return add_relative_degradation(
        pd.DataFrame(rows), baseline_scenario="full"
    )


def _run_robustness(
    artifact: Mapping[str, Any],
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    feature_columns = list(artifact["feature_columns"])
    perturbations = build_robustness_perturbations(feature_columns)
    X_test = test.loc[:, feature_columns]
    y_test = test["cnt"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    unperturbed_prediction: np.ndarray | None = None
    for scenario, affected in perturbations.items():
        perturbed = X_test.copy()
        if affected:
            perturbed.loc[:, affected] = np.nan
        prediction = predict_nonnegative(artifact["point_model"], perturbed)
        if scenario == "unperturbed":
            unperturbed_prediction = prediction
        rows.append(
            _metrics_row(
                scenario=scenario,
                description=ROBUSTNESS_DESCRIPTIONS[scenario],
                y_true=y_test,
                y_pred=prediction,
                feature_count=len(feature_columns),
                affected_features=affected,
                affected_field_name="columns_set_to_nan",
            )
        )
    if unperturbed_prediction is None:  # pragma: no cover - guarded by constant design
        raise AssertionError("unperturbed robustness scenario was not evaluated")
    return (
        add_relative_degradation(
            pd.DataFrame(rows), baseline_scenario="unperturbed"
        ),
        unperturbed_prediction,
    )


def _plot_degradation(
    ablation: pd.DataFrame,
    robustness: pd.DataFrame,
    output_path: Path,
) -> None:
    """Plot MAE degradation for trained ablations and missing-input stress tests."""

    display_names = {
        "full": "Full",
        "no_recent_lags": "No recent lags",
        "no_history": "No history",
        "no_weather": "No weather",
        "calendar_weather_only": "Calendar + weather only",
        "unperturbed": "Unperturbed",
        "lag1_nan": "Lag 1 missing",
        "short_lags_nan": "Short lags missing",
        "all_history_nan": "All history missing",
        "weather_nan": "Weather missing",
    }
    metric = "mae_degradation_pct_vs_full"
    with plt.style.context("seaborn-v0_8-whitegrid"):
        figure, axes = plt.subplots(1, 2, figsize=(13.0, 5.6), sharex=False)
        for axis, frame, title in (
            (axes[0], ablation, "Development-only feature ablation"),
            (axes[1], robustness, "Frozen-model missing-input stress test"),
        ):
            labels = [display_names.get(value, value) for value in frame["scenario"]]
            values = frame[metric].to_numpy(dtype=float)
            colors = ["#c44e52" if value > 0 else "#4c72b0" if value < 0 else "#8c8c8c" for value in values]
            positions = np.arange(len(frame))
            axis.barh(positions, values, color=colors, alpha=0.9)
            axis.set_yticks(positions, labels=labels)
            axis.invert_yaxis()
            axis.axvline(0.0, color="#333333", linewidth=0.9)
            axis.set_xlabel("Later-window MAE degradation vs reference (%)")
            axis.set_title(title, fontsize=11, weight="bold")
            for position, (value, mae) in enumerate(
                zip(values, frame["mae"].to_numpy(dtype=float), strict=True)
            ):
                axis.annotate(
                    f"{value:+.1f}%  (MAE {mae:.2f})",
                    xy=(value, position),
                    xytext=(3, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left",
                    fontsize=8,
                )
            axis.margins(x=0.25)
        figure.suptitle(
            "Bike-demand diagnostic sensitivity on the 60-day later window",
            fontsize=13,
            weight="bold",
        )
        figure.tight_layout(rect=(0, 0, 1, 0.95))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(figure)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _record_for_scenario(frame: pd.DataFrame, scenario: str) -> dict[str, Any]:
    row = frame.loc[frame["scenario"] == scenario]
    if len(row) != 1:
        raise AssertionError(f"scenario {scenario!r} was not evaluated exactly once")
    return _json_safe(row.iloc[0].to_dict())


def _largest_mae_degradation(frame: pd.DataFrame, reference: str) -> dict[str, Any]:
    candidates = frame.loc[frame["scenario"] != reference]
    row = candidates.sort_values(
        "mae_degradation_pct_vs_full", ascending=False, kind="mergesort"
    ).iloc[0]
    return {
        "scenario": str(row["scenario"]),
        "mae": float(row["mae"]),
        "mae_degradation_pct_vs_full": float(
            row["mae_degradation_pct_vs_full"]
        ),
    }


def _worst_error_slices(error_slices: pd.DataFrame) -> dict[str, Any]:
    worst: dict[str, Any] = {}
    for dimension, group in error_slices.groupby("slice_dimension", sort=False):
        row = group.sort_values("mae", ascending=False, kind="mergesort").iloc[0]
        worst[str(dimension)] = _json_safe(row.to_dict())
    return worst


def run_analysis(project_root: str | Path) -> dict[str, Any]:
    """Run and persist the frozen 60-day diagnostic analysis bundle.

    Parameters
    ----------
    project_root:
        Project directory containing ``artifacts/bike_demand_forecast.joblib``
        and the audited raw UCI ``hour.csv`` below ``data/raw``.

    Returns
    -------
    dict
        JSON-serialisable summary including output paths and key measurements.
    """

    root = Path(project_root).resolve()
    artifact_path = root / ARTIFACT_RELATIVE_PATH
    # The path is the artifact produced inside this project.  As joblib is
    # pickle-backed, callers must not replace it with an untrusted file.
    artifact = load_artifact(artifact_path, emit_security_warning=False)
    artifact_features = list(artifact["feature_columns"])
    if artifact_features != list(MODEL_FEATURE_COLUMNS):
        raise ValueError(
            "artifact feature columns do not match the project's frozen feature contract"
        )

    raw_frame = load_hour_data(root / "data" / "raw")
    feature_table = build_feature_table(raw_frame)
    modeling_frame, feature_audit = prepare_feature_table(
        feature_table, artifact_features
    )
    development, test = temporal_holdout_split(
        modeling_frame, test_days=ANALYSIS_TEST_DAYS
    )
    split = _validate_artifact_split(artifact, development, test)

    ablation = _run_ablation(artifact, development, test)
    robustness, frozen_prediction = _run_robustness(artifact, test)
    error_slices = evaluate_error_slices(
        test,
        test["cnt"].to_numpy(dtype=float),
        frozen_prediction,
    )

    output_dir = root / "outputs"
    figure_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "ablation_results": output_dir / "ablation_results.csv",
        "robustness_results": output_dir / "robustness_results.csv",
        "error_slices": output_dir / "error_slices.csv",
        "analysis_summary": output_dir / "analysis_summary.json",
        "figure": figure_dir / "ablation_robustness.png",
    }
    ablation.to_csv(paths["ablation_results"], index=False)
    robustness.to_csv(paths["robustness_results"], index=False)
    error_slices.to_csv(paths["error_slices"], index=False)
    _plot_degradation(ablation, robustness, paths["figure"])

    artifact_metadata = artifact.get("metadata", {})
    summary: dict[str, Any] = {
        "schema_version": "1.0",
        "status": "success",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_type": "frozen_post_selection_diagnostics",
        "guardrails": {
            "later_window_days": ANALYSIS_TEST_DAYS,
            "model_selection_or_hyperparameter_tuning_performed": False,
            "main_artifact_modified": False,
            "ablation_training_partition": "development only",
            "robustness_retraining_performed": False,
            "later_window_labels_use": "diagnostic metrics and error slices only",
            "aggregate_results_informed_project_iteration": True,
            "interpretation": (
                "time-later iterative evaluation, not a pristine never-observed "
                "confirmatory test set"
            ),
        },
        "artifact": {
            "path": str(artifact_path),
            "schema_version": artifact.get("schema_version"),
            "artifact_version": artifact.get("artifact_version"),
            "selected_point_model": (
                artifact_metadata.get("selected_point_model")
                if isinstance(artifact_metadata, Mapping)
                else None
            ),
            "feature_count": len(artifact_features),
        },
        "split": split,
        "feature_reconstruction_audit": feature_audit,
        "ablation": {
            "scenario_count": int(len(ablation)),
            "full": _record_for_scenario(ablation, "full"),
            "largest_mae_degradation": _largest_mae_degradation(
                ablation, "full"
            ),
            "note": (
                "no_history and calendar_weather_only are intentionally equivalent "
                "under the frozen feature contract and act as a consistency check"
            ),
        },
        "robustness": {
            "scenario_count": int(len(robustness)),
            "unperturbed": _record_for_scenario(robustness, "unperturbed"),
            "largest_mae_degradation": _largest_mae_degradation(
                robustness, "unperturbed"
            ),
        },
        "error_slices": {
            "row_count": int(len(error_slices)),
            "bias_definition": "mean(prediction - actual); positive is over-prediction",
            "worst_mae_slice_by_dimension": _worst_error_slices(error_slices),
        },
        "paths": {
            key: str(value.relative_to(root)).replace("\\", "/")
            for key, value in paths.items()
        },
    }
    with paths["analysis_summary"].open("w", encoding="utf-8") as handle:
        json.dump(
            _json_safe(summary),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    return _json_safe(summary)


__all__ = [
    "ABLATION_DESCRIPTIONS",
    "ANALYSIS_TEST_DAYS",
    "ERROR_METRIC_COLUMNS",
    "METRIC_COLUMNS",
    "ROBUSTNESS_DESCRIPTIONS",
    "add_relative_degradation",
    "build_ablation_feature_sets",
    "build_robustness_perturbations",
    "evaluate_error_slices",
    "run_analysis",
]
