from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from bike_forecast import features
from bike_forecast.inference import (
    ArtifactError,
    ArtifactLoadError,
    InferenceError,
    UntrustedArtifactWarning,
    load_artifact,
    predict,
)


def _constant_model(value: float) -> DummyRegressor:
    frame = pd.DataFrame(
        np.zeros((2, len(features.MODEL_FEATURE_COLUMNS))),
        columns=features.MODEL_FEATURE_COLUMNS,
    )
    return DummyRegressor(strategy="constant", constant=value).fit(frame, [0.0, 1.0])


def _artifact(*, point: float = 5.0, lower: float = 2.0, upper: float = 8.0):
    return {
        "schema_version": "1.0",
        "feature_columns": list(features.MODEL_FEATURE_COLUMNS),
        "point_model": _constant_model(point),
        "lower_model": _constant_model(lower),
        "upper_model": _constant_model(upper),
        "metadata": {
            "forecast_horizon_hours": 1,
            "target": "cnt",
            "feature_schema_version": "bike_forecast_v1",
        },
    }


def test_load_artifact_warns_and_validates(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    joblib.dump(_artifact(), model_path)

    with pytest.warns(UntrustedArtifactWarning, match="only load"):
        loaded = load_artifact(model_path)

    assert loaded["schema_version"] == "1.0"
    assert loaded["feature_columns"] == list(features.MODEL_FEATURE_COLUMNS)


def test_load_artifact_rejects_non_local_and_missing_paths(tmp_path: Path) -> None:
    with pytest.raises(ArtifactLoadError, match="Only local"):
        load_artifact("https://example.invalid/model.joblib")
    with pytest.raises(ArtifactLoadError, match="does not exist"):
        load_artifact(tmp_path / "missing.joblib")


def test_artifact_schema_is_checked(tmp_path: Path) -> None:
    invalid = _artifact()
    invalid.pop("upper_model")
    model_path = tmp_path / "invalid.joblib"
    joblib.dump(invalid, model_path)

    with pytest.warns(UntrustedArtifactWarning):
        with pytest.raises(ArtifactError, match="upper_model"):
            load_artifact(model_path)


def test_predict_clips_and_repairs_crossing_interval(monkeypatch) -> None:
    def fake_build_feature_row(timestamp, weather_fields, history):
        assert weather_fields == {"temp": 0.5}
        assert history == []
        return pd.DataFrame(
            [{column: 1.0 for column in features.MODEL_FEATURE_COLUMNS}]
        )

    monkeypatch.setattr(features, "build_feature_row", fake_build_feature_row)
    result = predict(
        _artifact(point=5.0, lower=10.0, upper=2.0),
        "2012-01-02T03:00:00",
        {"temp": 0.5},
        [],
    )

    assert result.point == 5.0
    assert result.lower == 2.0
    assert result.upper == 10.0
    assert result.timestamp == "2012-01-02T03:00:00"


def test_predict_envelopes_a_clipped_point(monkeypatch) -> None:
    monkeypatch.setattr(
        features,
        "build_feature_row",
        lambda *_args, **_kwargs: pd.DataFrame(
            [{column: 1.0 for column in features.MODEL_FEATURE_COLUMNS}]
        ),
    )

    result = predict(_artifact(point=-4.0, lower=3.0, upper=7.0), "2012-01-01", {}, [])

    assert (result.lower, result.point, result.upper) == (0.0, 0.0, 7.0)


def test_predict_requires_the_trained_columns(monkeypatch) -> None:
    monkeypatch.setattr(
        features,
        "build_feature_row",
        lambda *_args, **_kwargs: pd.DataFrame(
            [
                {
                    column: 1.0
                    for column in features.MODEL_FEATURE_COLUMNS[:-1]
                }
            ]
        ),
    )

    with pytest.raises(InferenceError, match=features.MODEL_FEATURE_COLUMNS[-1]):
        predict(_artifact(), "2012-01-01", {}, [])


def test_artifact_rejects_incompatible_feature_schema() -> None:
    artifact = _artifact()
    artifact["feature_columns"] = ["unsupported_signal"]
    with pytest.raises(ArtifactError, match="feature schema"):
        from bike_forecast.inference import validate_artifact

        validate_artifact(artifact)
