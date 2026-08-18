"""Command-line entry points for the bike demand forecasting project."""

from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence


PACKAGE_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_RELATIVE = Path("configs/default.json")
DEFAULT_MODEL_RELATIVE = Path("artifacts/bike_demand_forecast.joblib")
DEFAULT_RAW_DATA_RELATIVE = Path("data/raw")


def _path_from_root(project_root: Path, value: Path | None, default: Path) -> Path:
    path = value if value is not None else default
    if not path.is_absolute():
        path = project_root / path
    return path.resolve()


def _json_default(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return value.model_dump(mode="json")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _print_json(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default))


def _read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError as exc:
        raise ValueError(f"JSON input does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in {path} at line {exc.lineno}, column {exc.colno}."
        ) from exc


def _download(args: argparse.Namespace) -> int:
    from .data import download_dataset, safe_extract_zip

    project_root = args.project_root.resolve()
    raw_dir = _path_from_root(project_root, args.raw_dir, DEFAULT_RAW_DATA_RELATIVE)
    result = download_dataset(raw_dir)
    extracted = safe_extract_zip(result.path, raw_dir)
    _print_json(
        {
            "archive": result,
            "extracted_files": [str(path) for path in extracted],
        }
    )
    return 0


def _audit(args: argparse.Namespace) -> int:
    from .data import prepare_dataset

    project_root = args.project_root.resolve()
    raw_dir = _path_from_root(project_root, args.raw_dir, DEFAULT_RAW_DATA_RELATIVE)
    frame, audit = prepare_dataset(raw_dir)
    output = {
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "audit": audit,
    }
    _print_json(output)
    return 0


def _train(args: argparse.Namespace) -> int:
    from .train import run_training

    project_root = args.project_root.resolve()
    config_path = _path_from_root(
        project_root, args.config, DEFAULT_CONFIG_RELATIVE
    )
    result = run_training(
        project_root=project_root,
        config_path=config_path,
        quick=args.quick,
    )
    _print_json(result)
    return 0


def _prediction_payload(args: argparse.Namespace, project_root: Path) -> dict[str, Any]:
    if args.input is not None:
        input_path = _path_from_root(project_root, args.input, Path())
        payload = _read_json(input_path)
        if not isinstance(payload, dict):
            raise ValueError("Prediction input JSON must contain one object.")
        return payload

    required = (
        "timestamp",
        "season",
        "holiday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
    )
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        options = ", ".join("--" + name.replace("_", "-") for name in missing)
        raise ValueError(
            "predict requires --input or all individual forecast fields; "
            f"missing: {options}"
        )

    if args.history is None:
        raise ValueError(
            "individual-fields mode requires --history with at least the "
            "immediately preceding hour"
        )
    history_path = _path_from_root(project_root, args.history, Path())
    history: Any = _read_json(history_path)
    if not isinstance(history, list):
        raise ValueError("History JSON must contain a list of observations.")

    return {
        "timestamp": args.timestamp,
        "season": args.season,
        "holiday": args.holiday,
        "workingday": args.workingday,
        "weathersit": args.weathersit,
        "temp": args.temp,
        "atemp": args.atemp,
        "hum": args.hum,
        "windspeed": args.windspeed,
        "history": history,
    }


def _predict(args: argparse.Namespace) -> int:
    from .api import PredictionRequest
    from .inference import BikeDemandPredictor

    project_root = args.project_root.resolve()
    model_path = _path_from_root(
        project_root, args.model, DEFAULT_MODEL_RELATIVE
    )
    request = PredictionRequest.model_validate(
        _prediction_payload(args, project_root)
    )
    # BikeDemandPredictor.from_path deliberately emits a security warning:
    # joblib files must only be loaded from a trusted source.
    predictor = BikeDemandPredictor.from_path(model_path)
    result = predictor.predict(
        request.timestamp,
        request.weather_fields(),
        request.history_records(),
    )
    _print_json(result.as_dict())
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import create_app

    project_root = args.project_root.resolve()
    model_path = _path_from_root(
        project_root, args.model, DEFAULT_MODEL_RELATIVE
    )
    application = create_app(model_path=model_path)
    uvicorn.run(
        application,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bike-forecast",
        description="Train and serve a leakage-safe hourly bike-demand model.",
        epilog=(
            "Security: model artifacts are pickle-backed joblib files. "
            "Only load artifacts from trusted sources."
        ),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PACKAGE_PROJECT_ROOT,
        help=f"project directory (default: {PACKAGE_PROJECT_ROOT})",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download = subparsers.add_parser(
        "download", help="download and verify the official UCI dataset archive"
    )
    download.add_argument(
        "--raw-dir",
        type=Path,
        help="raw-data directory, relative to project root by default",
    )
    download.set_defaults(handler=_download)

    audit = subparsers.add_parser(
        "audit", help="validate the source data and print an audit summary"
    )
    audit.add_argument(
        "--raw-dir",
        type=Path,
        help="raw-data directory, relative to project root by default",
    )
    audit.set_defaults(handler=_audit)

    train = subparsers.add_parser(
        "train", help="train point and prediction-interval models"
    )
    train.add_argument(
        "--config",
        type=Path,
        help=f"JSON configuration (default: {DEFAULT_CONFIG_RELATIVE})",
    )
    train.add_argument(
        "--quick",
        action="store_true",
        help="run a reduced, deterministic training pass for smoke testing",
    )
    train.set_defaults(handler=_train)

    predict_parser = subparsers.add_parser(
        "predict", help="make one forecast from JSON or individual fields"
    )
    predict_parser.add_argument(
        "--model",
        type=Path,
        help=f"trusted joblib artifact (default: {DEFAULT_MODEL_RELATIVE})",
    )
    predict_parser.add_argument(
        "--input",
        type=Path,
        help="request JSON; when present, individual forecast flags are ignored",
    )
    predict_parser.add_argument(
        "--history",
        type=Path,
        help=(
            "required JSON list with timestamp/count objects in individual-fields "
            "mode; must include timestamp - 1h"
        ),
    )
    predict_parser.add_argument("--timestamp")
    predict_parser.add_argument("--season", type=int)
    predict_parser.add_argument("--holiday", type=int)
    predict_parser.add_argument("--workingday", type=int)
    predict_parser.add_argument("--weathersit", type=int)
    predict_parser.add_argument("--temp", type=float)
    predict_parser.add_argument("--atemp", type=float)
    predict_parser.add_argument("--hum", type=float)
    predict_parser.add_argument("--windspeed", type=float)
    predict_parser.set_defaults(handler=_predict)

    serve = subparsers.add_parser("serve", help="run the local FastAPI service")
    serve.add_argument(
        "--model",
        type=Path,
        help=f"trusted joblib artifact (default: {DEFAULT_MODEL_RELATIVE})",
    )
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        default="info",
    )
    serve.set_defaults(handler=_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


__all__ = ["build_parser", "main"]
