from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from bike_forecast.cli import main
from bike_forecast.features import MODEL_FEATURE_COLUMNS


def _write_semantic_artifact(path: Path) -> None:
    training = pd.DataFrame(
        np.zeros((2, len(MODEL_FEATURE_COLUMNS))), columns=MODEL_FEATURE_COLUMNS
    )

    def fitted_constant(value: float) -> DummyRegressor:
        return DummyRegressor(strategy="constant", constant=value).fit(
            training, [value, value]
        )

    joblib.dump(
        {
            "schema_version": "1.0",
            "feature_columns": list(MODEL_FEATURE_COLUMNS),
            "point_model": fitted_constant(42.0),
            "lower_model": fitted_constant(20.0),
            "upper_model": fitted_constant(60.0),
            "metadata": {
                "forecast_horizon_hours": 1,
                "target": "cnt",
                "feature_schema_version": "bike_forecast_v1",
            },
        },
        path,
    )


def test_cli_predict_runs_with_semantic_artifact(
    tmp_path: Path, capsys
) -> None:
    artifact_path = tmp_path / "model.joblib"
    request_path = tmp_path / "request.json"
    _write_semantic_artifact(artifact_path)
    request_path.write_text(
        json.dumps(
            {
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
                    {"timestamp": "2012-01-02T02:00:00", "count": 12}
                ],
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--project-root",
            str(tmp_path),
            "predict",
            "--model",
            str(artifact_path),
            "--input",
            str(request_path),
        ]
    )

    body = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert body["lower"] == 20.0
    assert body["point"] == 42.0
    assert body["upper"] == 60.0


def test_cli_individual_mode_rejects_missing_history(tmp_path: Path, capsys) -> None:
    exit_code = main(
        [
            "--project-root",
            str(tmp_path),
            "predict",
            "--timestamp",
            "2012-01-02T03:00:00",
            "--season",
            "1",
            "--holiday",
            "0",
            "--workingday",
            "1",
            "--weathersit",
            "1",
            "--temp",
            "0.3",
            "--atemp",
            "0.3",
            "--hum",
            "0.5",
            "--windspeed",
            "0.1",
        ]
    )

    assert exit_code == 1
    assert "requires --history" in capsys.readouterr().err
