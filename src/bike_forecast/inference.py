"""Model artifact loading and one-hour-ahead inference utilities.

``joblib`` artifacts use Python pickle internally and may execute arbitrary
code while loading.  Only call :func:`load_artifact` for files from a trusted
source.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
import warnings

import joblib
import numpy as np
import pandas as pd


SCHEMA_VERSION = "1.0"
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION, "1", 1})
REQUIRED_ARTIFACT_KEYS = frozenset(
    {
        "schema_version",
        "feature_columns",
        "point_model",
        "lower_model",
        "upper_model",
        "metadata",
    }
)


class ArtifactError(ValueError):
    """Raised when a serialized artifact does not satisfy the public schema."""


class ArtifactLoadError(ArtifactError):
    """Raised when an artifact cannot be read from a local file."""


class InferenceError(RuntimeError):
    """Raised when a feature row cannot be built or predicted safely."""


class UntrustedArtifactWarning(UserWarning):
    """Warn that loading a pickle-backed artifact can execute code."""


@dataclass(frozen=True, slots=True)
class Prediction:
    """A non-negative point forecast and an ordered prediction interval."""

    timestamp: str
    point: float
    lower: float
    upper: float

    def as_dict(self) -> dict[str, str | float]:
        return {
            "timestamp": self.timestamp,
            "point": self.point,
            "lower": self.lower,
            "upper": self.upper,
        }


def _is_supported_schema_version(version: object) -> bool:
    # ``bool`` is an ``int`` subclass; accepting True as schema version 1 would
    # make malformed artifacts surprisingly pass validation.
    if isinstance(version, bool):
        return False
    try:
        return version in SUPPORTED_SCHEMA_VERSIONS
    except TypeError:
        return False


def validate_artifact(artifact: object) -> dict[str, Any]:
    """Validate and return an artifact following schema version 1.0.

    The returned dictionary is a shallow copy.  Estimator objects are kept by
    reference because copying a fitted model can be expensive and unnecessary.
    """

    if not isinstance(artifact, Mapping):
        raise ArtifactError("Model artifact must be a mapping/dictionary.")

    missing = sorted(REQUIRED_ARTIFACT_KEYS.difference(artifact))
    if missing:
        raise ArtifactError(
            "Model artifact is missing required key(s): " + ", ".join(missing)
        )

    version = artifact["schema_version"]
    if not _is_supported_schema_version(version):
        raise ArtifactError(
            f"Unsupported artifact schema_version {version!r}; "
            f"supported version is {SCHEMA_VERSION!r}."
        )

    columns = artifact["feature_columns"]
    if (
        not isinstance(columns, Sequence)
        or isinstance(columns, (str, bytes))
        or not columns
        or not all(isinstance(column, str) and column for column in columns)
    ):
        raise ArtifactError("feature_columns must be a non-empty sequence of names.")
    if len(set(columns)) != len(columns):
        raise ArtifactError("feature_columns must not contain duplicate names.")

    for key in ("point_model", "lower_model", "upper_model"):
        predictor = getattr(artifact[key], "predict", None)
        if not callable(predictor):
            raise ArtifactError(f"{key} must expose a callable predict method.")

    if not isinstance(artifact["metadata"], Mapping):
        raise ArtifactError("metadata must be a mapping/dictionary.")

    from .features import MODEL_FEATURE_COLUMNS

    expected_columns = list(MODEL_FEATURE_COLUMNS)
    if list(columns) != expected_columns:
        raise ArtifactError(
            "artifact feature schema is incompatible with bike_forecast_v1"
        )
    metadata = dict(artifact["metadata"])
    if metadata.get("feature_schema_version") != "bike_forecast_v1":
        raise ArtifactError("metadata feature_schema_version must be bike_forecast_v1")
    if metadata.get("target") != "cnt":
        raise ArtifactError("metadata target must be 'cnt'")
    if metadata.get("forecast_horizon_hours") != 1:
        raise ArtifactError("metadata forecast_horizon_hours must equal 1")

    validated = dict(artifact)
    validated["schema_version"] = str(version)
    validated["feature_columns"] = list(columns)
    validated["metadata"] = metadata
    return validated


def _ensure_local_path(path: str | Path) -> Path:
    raw_path = str(path)
    candidate = Path(path).expanduser()
    # On Windows, ``urlparse('C:/model.joblib')`` reports ``c`` as a scheme.
    # A real pathlib drive therefore takes precedence over URL detection.
    if not candidate.drive:
        parsed = urlparse(raw_path)
        if parsed.scheme and parsed.scheme.lower() not in {"file"}:
            raise ArtifactLoadError("Only local model artifact paths are supported.")
        if parsed.scheme.lower() == "file":
            # URL decoding and UNC authority rules are easy to misapply across
            # platforms, so require an ordinary local filesystem path.
            raise ArtifactLoadError("Use a local filesystem path, not a file:// URL.")
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError) as exc:
        raise ArtifactLoadError(f"Model artifact does not exist: {candidate}") from exc
    if not resolved.is_file():
        raise ArtifactLoadError(f"Model artifact is not a regular file: {resolved}")
    return resolved


def load_artifact(
    path: str | Path,
    *,
    emit_security_warning: bool = True,
) -> dict[str, Any]:
    """Load and validate a trusted, local joblib artifact.

    Warning:
        Joblib is pickle-backed and is not a safe interchange format.  Loading
        an untrusted file can execute arbitrary code with the current user's
        permissions.
    """

    resolved = _ensure_local_path(path)
    if emit_security_warning:
        warnings.warn(
            "joblib artifacts can execute arbitrary code while loading; "
            "only load this file if you trust its source.",
            UntrustedArtifactWarning,
            stacklevel=2,
        )
    try:
        artifact = joblib.load(resolved)
    except Exception as exc:  # joblib may surface several deserialization errors
        raise ArtifactLoadError(f"Could not load model artifact: {resolved}") from exc
    return validate_artifact(artifact)


def _select_feature_columns(
    row: pd.DataFrame, feature_columns: Sequence[str]
) -> pd.DataFrame:
    if not isinstance(row, pd.DataFrame):
        raise InferenceError("build_feature_row must return a pandas DataFrame.")
    if len(row) != 1:
        raise InferenceError(
            f"build_feature_row must return exactly one row; received {len(row)}."
        )
    missing = [column for column in feature_columns if column not in row.columns]
    if missing:
        raise InferenceError(
            "Feature row is missing trained column(s): " + ", ".join(missing)
        )
    # Explicit selection both enforces training order and prevents an accidental
    # target/leakage column from reaching the estimator.
    return row.loc[:, list(feature_columns)]


def _scalar_prediction(model: Any, features: pd.DataFrame, label: str) -> float:
    try:
        values = np.asarray(model.predict(features))
    except Exception as exc:
        raise InferenceError(f"{label} model prediction failed.") from exc
    if values.size != 1:
        raise InferenceError(
            f"{label} model must produce one value for one row; got {values.size}."
        )
    try:
        value = float(values.reshape(-1)[0])
    except (TypeError, ValueError, OverflowError) as exc:
        raise InferenceError(f"{label} model returned a non-numeric prediction.") from exc
    if not np.isfinite(value):
        raise InferenceError(f"{label} model returned a non-finite prediction.")
    return value


def _timestamp_text(value: str | datetime | pd.Timestamp) -> str:
    try:
        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise InferenceError(f"Invalid prediction timestamp: {value!r}.") from exc
    if pd.isna(timestamp):
        raise InferenceError("Prediction timestamp cannot be missing.")
    return timestamp.isoformat()


def predict(
    artifact: Mapping[str, Any],
    timestamp: str | datetime | pd.Timestamp,
    weather_fields: Mapping[str, int | float],
    history: object,
) -> Prediction:
    """Build one feature row and make a safe, ordered interval prediction."""

    validated = validate_artifact(artifact)
    try:
        # Import lazily so loading/inspecting an artifact does not trigger data
        # or feature-pipeline setup, and to keep this module easy to unit test.
        from .features import build_feature_row

        row = build_feature_row(timestamp, weather_fields, history)
    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError("Could not build the inference feature row.") from exc

    features = _select_feature_columns(row, validated["feature_columns"])
    point = max(0.0, _scalar_prediction(validated["point_model"], features, "point"))
    raw_lower = max(
        0.0, _scalar_prediction(validated["lower_model"], features, "lower")
    )
    raw_upper = max(
        0.0, _scalar_prediction(validated["upper_model"], features, "upper")
    )

    # Quantile models are fitted independently and can cross.  Sort their two
    # endpoints, then envelope the point estimate without changing it.
    interval_low, interval_high = sorted((raw_lower, raw_upper))
    lower = min(interval_low, point)
    upper = max(interval_high, point)

    return Prediction(
        timestamp=_timestamp_text(timestamp),
        point=point,
        lower=lower,
        upper=upper,
    )


def predict_demand(
    artifact: Mapping[str, Any],
    timestamp: str | datetime | pd.Timestamp,
    weather_fields: Mapping[str, int | float],
    history: object,
) -> dict[str, str | float]:
    """Dictionary-returning convenience wrapper used by CLI integrations."""

    return predict(artifact, timestamp, weather_fields, history).as_dict()


class BikeDemandPredictor:
    """Small reusable facade around a validated in-memory artifact."""

    def __init__(self, artifact: Mapping[str, Any]) -> None:
        self.artifact = validate_artifact(artifact)

    @classmethod
    def from_path(cls, path: str | Path) -> "BikeDemandPredictor":
        return cls(load_artifact(path))

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.artifact["metadata"])

    def predict(
        self,
        timestamp: str | datetime | pd.Timestamp,
        weather_fields: Mapping[str, int | float],
        history: object,
    ) -> Prediction:
        return predict(self.artifact, timestamp, weather_fields, history)


__all__ = [
    "ArtifactError",
    "ArtifactLoadError",
    "BikeDemandPredictor",
    "InferenceError",
    "Prediction",
    "SCHEMA_VERSION",
    "UntrustedArtifactWarning",
    "load_artifact",
    "predict",
    "predict_demand",
    "validate_artifact",
]
