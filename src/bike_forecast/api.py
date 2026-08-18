"""FastAPI service for one-hour-ahead bike demand forecasts."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timedelta
import os
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .inference import (
    ArtifactError,
    ArtifactLoadError,
    BikeDemandPredictor,
    InferenceError,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "artifacts" / "bike_demand_forecast.joblib"

NormalizedWeather = Annotated[float, Field(ge=0.0, le=1.0)]
NonNegativeCount = Annotated[float, Field(ge=0.0)]


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


def _validate_dataset_hour(value: datetime) -> datetime:
    if value.tzinfo is not None and value.utcoffset() is not None:
        raise ValueError(
            "timestamp must be timezone-naive Washington local dataset time."
        )
    if value.minute or value.second or value.microsecond:
        raise ValueError("timestamp must be aligned to an exact hour.")
    return value


class HistoryObservation(_StrictModel):
    """A known demand observation strictly before the forecast timestamp."""

    timestamp: datetime
    count: NonNegativeCount

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        return _validate_dataset_hour(value)


class PredictionRequest(_StrictModel):
    timestamp: datetime
    season: Literal[1, 2, 3, 4]
    holiday: Literal[0, 1]
    workingday: Literal[0, 1]
    weathersit: Literal[1, 2, 3, 4]
    temp: NormalizedWeather
    atemp: NormalizedWeather
    hum: NormalizedWeather
    windspeed: NormalizedWeather
    history: list[HistoryObservation] = Field(min_length=1)

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: datetime) -> datetime:
        return _validate_dataset_hour(value)

    @model_validator(mode="after")
    def validate_history_is_past(self) -> "PredictionRequest":
        forecast_time = self.timestamp
        seen: set[datetime] = set()
        for observation in self.history:
            observation_time = observation.timestamp
            if observation_time >= forecast_time:
                raise ValueError(
                    "Every history timestamp must be earlier than timestamp."
                )
            if observation_time in seen:
                raise ValueError("History timestamps must be unique.")
            seen.add(observation_time)
        required_latest = forecast_time - timedelta(hours=1)
        if required_latest not in seen:
            raise ValueError(
                "history must include the immediately preceding hour (timestamp - 1h)."
            )
        return self

    def weather_fields(self) -> dict[str, int | float]:
        return {
            "season": self.season,
            "holiday": self.holiday,
            "workingday": self.workingday,
            "weathersit": self.weathersit,
            "temp": self.temp,
            "atemp": self.atemp,
            "hum": self.hum,
            "windspeed": self.windspeed,
        }

    def history_records(self) -> list[dict[str, datetime | float]]:
        return [
            {"timestamp": item.timestamp, "count": item.count}
            for item in self.history
        ]


class PredictionResponse(_StrictModel):
    timestamp: datetime
    point: NonNegativeCount
    lower: NonNegativeCount
    upper: NonNegativeCount

    @model_validator(mode="after")
    def validate_order(self) -> "PredictionResponse":
        if not self.lower <= self.point <= self.upper:
            raise ValueError("Prediction interval must satisfy lower <= point <= upper.")
        return self


class HealthResponse(_StrictModel):
    status: Literal["ok"] = "ok"
    model_loaded: Literal[True] = True
    schema_version: str


def _environment_model_path() -> Path:
    configured = os.getenv("BIKE_FORECAST_MODEL_PATH")
    return Path(configured).expanduser() if configured else DEFAULT_MODEL_PATH


def create_app(
    model_path: str | Path | None = None,
    *,
    artifact: Mapping[str, Any] | None = None,
) -> FastAPI:
    """Create an API app backed by a local artifact or an in-memory test artifact.

    Model loading is lazy so importing :mod:`bike_forecast.api` remains safe on
    a fresh checkout where training has not produced an artifact yet.
    """

    configured_path = Path(model_path).expanduser() if model_path else _environment_model_path()
    application = FastAPI(
        title="Bike Demand Forecast API",
        version="1.0.0",
        description="Leakage-safe one-hour-ahead bike rental demand forecasts.",
    )
    application.state.model_path = configured_path
    application.state.predictor = (
        BikeDemandPredictor(artifact) if artifact is not None else None
    )
    application.state.load_error = None
    application.state.model_lock = Lock()

    def get_predictor() -> BikeDemandPredictor:
        predictor = application.state.predictor
        if predictor is not None:
            return predictor

        with application.state.model_lock:
            predictor = application.state.predictor
            if predictor is not None:
                return predictor
            try:
                predictor = BikeDemandPredictor.from_path(application.state.model_path)
            except (ArtifactError, OSError) as exc:
                application.state.load_error = str(exc)
                raise
            application.state.predictor = predictor
            application.state.load_error = None
            return predictor

    @application.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse | JSONResponse:
        try:
            predictor = get_predictor()
        except (ArtifactError, OSError):
            return JSONResponse(
                status_code=503,
                content={"status": "unavailable", "model_loaded": False},
            )
        return HealthResponse(
            schema_version=str(predictor.artifact["schema_version"])
        )

    @application.post(
        "/predict", response_model=PredictionResponse, tags=["forecast"]
    )
    def make_prediction(request: PredictionRequest) -> PredictionResponse:
        try:
            predictor = get_predictor()
        except (ArtifactLoadError, ArtifactError, OSError) as exc:
            raise HTTPException(
                status_code=503,
                detail="The forecast model is not available.",
            ) from exc

        try:
            result = predictor.predict(
                request.timestamp,
                request.weather_fields(),
                request.history_records(),
            )
        except InferenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return PredictionResponse(**result.as_dict())

    return application


app = create_app()


__all__ = [
    "DEFAULT_MODEL_PATH",
    "HealthResponse",
    "HistoryObservation",
    "PredictionRequest",
    "PredictionResponse",
    "app",
    "create_app",
]
