from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyRegressor

from bike_forecast import features
from bike_forecast.api import create_app
from bike_forecast.data import load_hour_data
from bike_forecast.inference import BikeDemandPredictor


def _model(value: float) -> DummyRegressor:
    frame = pd.DataFrame(
        np.zeros((2, len(features.MODEL_FEATURE_COLUMNS))),
        columns=features.MODEL_FEATURE_COLUMNS,
    )
    return DummyRegressor(strategy="constant", constant=value).fit(frame, [0.0, 1.0])


def _write_artifact(path: Path) -> None:
    joblib.dump(
        {
            "schema_version": "1.0",
            "feature_columns": list(features.MODEL_FEATURE_COLUMNS),
            "point_model": _model(6.0),
            "lower_model": _model(9.0),
            "upper_model": _model(3.0),
            "metadata": {
                "forecast_horizon_hours": 1,
                "target": "cnt",
                "feature_schema_version": "bike_forecast_v1",
            },
        },
        path,
    )


def _payload() -> dict:
    return {
        "timestamp": "2012-01-02T03:00:00",
        "season": 1,
        "holiday": 0,
        "workingday": 1,
        "weathersit": 2,
        "temp": 0.35,
        "atemp": 0.34,
        "hum": 0.62,
        "windspeed": 0.19,
        "history": [
            {"timestamp": "2012-01-02T02:00:00", "count": 12},
        ],
    }


def test_health_and_predict_from_local_artifact(
    tmp_path: Path, monkeypatch
) -> None:
    artifact_path = tmp_path / "model.joblib"
    _write_artifact(artifact_path)
    monkeypatch.setattr(
        features,
        "build_feature_row",
        lambda *_args, **_kwargs: pd.DataFrame(
            [{column: 1.0 for column in features.MODEL_FEATURE_COLUMNS}]
        ),
    )

    with TestClient(create_app(artifact_path)) as client:
        health = client.get("/health")
        response = client.post("/predict", json=_payload())

    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "model_loaded": True,
        "schema_version": "1.0",
    }
    assert response.status_code == 200
    body = response.json()
    assert body["point"] == 6.0
    assert body["lower"] == 3.0
    assert body["upper"] == 9.0


@pytest.mark.parametrize(
    ("field", "invalid_value"),
    [
        ("season", 0),
        ("holiday", 2),
        ("workingday", -1),
        ("weathersit", 5),
        ("temp", -0.01),
        ("atemp", 1.01),
        ("hum", 1.2),
        ("windspeed", -0.1),
    ],
)
def test_request_validation_rejects_invalid_weather_or_category(
    tmp_path: Path, field: str, invalid_value: int | float
) -> None:
    artifact_path = tmp_path / "model.joblib"
    _write_artifact(artifact_path)
    payload = _payload()
    payload[field] = invalid_value

    with TestClient(create_app(artifact_path)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_request_validation_rejects_negative_history_count(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.joblib"
    _write_artifact(artifact_path)
    payload = _payload()
    payload["history"][0]["count"] = -1

    with TestClient(create_app(artifact_path)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_request_validation_rejects_future_history(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.joblib"
    _write_artifact(artifact_path)
    payload = _payload()
    payload["history"][0]["timestamp"] = "2012-01-02T04:00:00"

    with TestClient(create_app(artifact_path)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_request_requires_immediately_previous_hour(tmp_path: Path) -> None:
    artifact_path = tmp_path / "model.joblib"
    _write_artifact(artifact_path)
    payload = _payload()
    payload["history"] = []

    with TestClient(create_app(artifact_path)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "timestamp"),
    [
        ("timestamp", "2012-01-02T03:30:00"),
        ("timestamp", "2012-01-02T03:00:00+08:00"),
        ("history", "2012-01-02T02:30:00"),
        ("history", "2012-01-02T02:00:00Z"),
    ],
)
def test_request_rejects_non_hourly_or_zoned_timestamps(
    tmp_path: Path, field: str, timestamp: str
) -> None:
    artifact_path = tmp_path / "model.joblib"
    _write_artifact(artifact_path)
    payload = _payload()
    if field == "timestamp":
        payload["timestamp"] = timestamp
    else:
        payload["history"][0]["timestamp"] = timestamp

    with TestClient(create_app(artifact_path)) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_health_is_unavailable_without_artifact(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "missing.joblib")) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "model_loaded": False}


def test_real_artifact_matches_direct_prediction_when_available() -> None:
    project_root = Path(__file__).resolve().parents[1]
    artifact_path = project_root / "artifacts" / "bike_demand_forecast.joblib"
    data_path = project_root / "data" / "raw" / "hour.csv"
    if not artifact_path.exists() or not data_path.exists():
        pytest.skip("trained artifact and raw data are optional on a fresh checkout")

    frame = load_hour_data(data_path)
    row = frame.iloc[-1]
    timestamp = pd.Timestamp(row["timestamp"])
    history_frame = frame.loc[
        (frame["timestamp"] < timestamp)
        & (frame["timestamp"] >= timestamp - pd.Timedelta(hours=168)),
        ["timestamp", "cnt"],
    ]
    payload = {
        "timestamp": timestamp.isoformat(),
        "season": int(row["season"]),
        "holiday": int(row["holiday"]),
        "workingday": int(row["workingday"]),
        "weathersit": int(row["weathersit"]),
        "temp": float(row["temp"]),
        "atemp": float(row["atemp"]),
        "hum": float(row["hum"]),
        "windspeed": float(row["windspeed"]),
        "history": [
            {"timestamp": item.timestamp.isoformat(), "count": float(item.cnt)}
            for item in history_frame.itertuples(index=False)
        ],
    }
    predictor = BikeDemandPredictor.from_path(artifact_path)
    direct = predictor.predict(
        timestamp,
        {key: payload[key] for key in features.WEATHER_FEATURE_COLUMNS},
        payload["history"],
    )

    with TestClient(create_app(artifact_path)) as client:
        health = client.get("/health")
        response = client.post("/predict", json=payload)

    assert health.status_code == 200
    assert response.status_code == 200
    assert response.json()["point"] == pytest.approx(direct.point, abs=1e-12)
    assert response.json()["lower"] == pytest.approx(direct.lower, abs=1e-12)
    assert response.json()["upper"] == pytest.approx(direct.upper, abs=1e-12)
