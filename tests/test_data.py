from __future__ import annotations

import hashlib
from pathlib import Path
import zipfile

import pandas as pd
import pytest

from bike_forecast.data import (
    DataContractError,
    PROHIBITED_FEATURE_COLUMNS,
    RAW_HOUR_COLUMNS,
    audit_hour_data,
    download_dataset,
    load_hour_data,
    safe_extract_zip,
    sha256_file,
)


def _raw_row(date: str, hour: int, count: int, *, instant: int) -> dict[str, object]:
    casual = count // 4
    return {
        "instant": instant,
        "dteday": date,
        "season": 1,
        "yr": 0,
        "mnth": 1,
        "hr": hour,
        "holiday": 0,
        "weekday": 6,
        "workingday": 0,
        "weathersit": 1,
        "temp": 0.24,
        "atemp": 0.29,
        "hum": 0.81,
        "windspeed": 0.0,
        "casual": casual,
        "registered": count - casual,
        "cnt": count,
    }


def test_load_hour_data_constructs_timestamp_and_strictly_sorts(tmp_path: Path) -> None:
    rows = [
        _raw_row("2011-01-01", 2, 30, instant=3),
        _raw_row("2011-01-01", 0, 10, instant=1),
        _raw_row("2011-01-01", 1, 20, instant=2),
    ]
    csv_path = tmp_path / "hour.csv"
    pd.DataFrame(rows, columns=RAW_HOUR_COLUMNS).to_csv(csv_path, index=False)

    loaded = load_hour_data(csv_path)

    assert loaded["timestamp"].tolist() == list(
        pd.date_range("2011-01-01 00:00", periods=3, freq="h")
    )
    assert loaded["cnt"].tolist() == [10, 20, 30]
    assert loaded["timestamp"].is_monotonic_increasing


def test_load_hour_data_enforces_the_raw_schema(tmp_path: Path) -> None:
    row = _raw_row("2011-01-01", 0, 10, instant=1)
    row.pop("registered")
    csv_path = tmp_path / "hour.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    with pytest.raises(DataContractError, match="missing=.*registered"):
        load_hour_data(csv_path)


def test_audit_reports_contract_and_target_identity_violations(tmp_path: Path) -> None:
    rows = [
        _raw_row("2011-01-01", 0, 10, instant=1),
        _raw_row("2011-01-01", 1, 20, instant=2),
    ]
    csv_path = tmp_path / "hour.csv"
    pd.DataFrame(rows, columns=RAW_HOUR_COLUMNS).to_csv(csv_path, index=False)
    loaded = load_hour_data(csv_path)

    clean_audit = audit_hour_data(loaded, expected_row_count=2)
    assert clean_audit["passed"] is True
    assert clean_audit["row_count"] == 2
    assert clean_audit["column_count"] == len(RAW_HOUR_COLUMNS) + 1
    assert clean_audit["timestamp_start"] == "2011-01-01T00:00:00"
    assert clean_audit["timestamp_end"] == "2011-01-01T01:00:00"
    assert clean_audit["target_identity_violations"] == 0
    assert clean_audit["prohibited_feature_columns"] == list(PROHIBITED_FEATURE_COLUMNS)

    broken = loaded.copy()
    broken.loc[1, "cnt"] += 1
    broken.loc[1, "temp"] = None
    broken = pd.concat([broken, broken.iloc[[0]]], ignore_index=True)
    bad_audit = audit_hour_data(broken)
    assert bad_audit["passed"] is False
    assert bad_audit["total_missing_values"] == 1
    assert bad_audit["duplicate_timestamps"] == 2
    assert bad_audit["target_identity_violations"] == 1

    out_of_domain = loaded.copy()
    out_of_domain.loc[0, "weathersit"] = 9
    out_of_domain.loc[0, "hum"] = 1.5
    domain_audit = audit_hour_data(out_of_domain)
    assert domain_audit["passed"] is False
    assert domain_audit["domain_violations_by_column"]["weathersit"] == 1
    assert domain_audit["domain_violations_by_column"]["hum"] == 1


def test_audit_explicitly_reports_missing_clock_hours(tmp_path: Path) -> None:
    rows = [
        _raw_row("2011-01-01", 0, 10, instant=1),
        _raw_row("2011-01-01", 3, 20, instant=2),
    ]
    csv_path = tmp_path / "hour.csv"
    pd.DataFrame(rows, columns=RAW_HOUR_COLUMNS).to_csv(csv_path, index=False)

    audit = audit_hour_data(load_hour_data(csv_path), expected_row_count=2)

    assert audit["passed"] is True
    assert audit["complete_hour_axis_count"] == 4
    assert audit["missing_hour_count"] == 2
    assert audit["max_consecutive_missing_hours"] == 2
    assert audit["missing_hour_examples"] == [
        "2011-01-01T01:00:00",
        "2011-01-01T02:00:00",
    ]


def test_download_verifies_sha256_and_reuses_valid_archive(tmp_path: Path) -> None:
    payload = b"small deterministic archive stand-in"
    source = tmp_path / "source.zip"
    source.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    destination = tmp_path / "raw"

    first = download_dataset(
        destination,
        url=source.as_uri(),
        expected_sha256=expected,
        filename="dataset.zip",
    )
    second = download_dataset(
        destination,
        url=source.as_uri(),
        expected_sha256=expected,
        filename="dataset.zip",
    )

    assert first.downloaded is True
    assert second.downloaded is False
    assert first.sha256 == expected == sha256_file(first.path)
    assert first.size_bytes == len(payload)

    with pytest.raises(DataContractError, match="SHA-256 mismatch"):
        download_dataset(
            destination,
            url=source.as_uri(),
            expected_sha256="0" * 64,
            filename="dataset.zip",
        )


def test_safe_extract_rejects_traversal_before_writing_any_member(tmp_path: Path) -> None:
    archive = tmp_path / "malicious.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("Bike-Sharing-Dataset/hour.csv", "safe")
        bundle.writestr("../escaped.txt", "unsafe")

    destination = tmp_path / "extract"
    with pytest.raises(DataContractError, match="unsafe ZIP member"):
        safe_extract_zip(archive, destination)

    assert not (destination / "Bike-Sharing-Dataset" / "hour.csv").exists()
    assert not (tmp_path / "escaped.txt").exists()


def test_safe_extract_is_idempotent_but_refuses_conflicts(tmp_path: Path) -> None:
    archive = tmp_path / "valid.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("Bike-Sharing-Dataset/hour.csv", "a,b\n1,2\n")

    destination = tmp_path / "extract"
    first = safe_extract_zip(archive, destination)
    second = safe_extract_zip(archive, destination)
    assert first == second
    assert first[0].read_text() == "a,b\n1,2\n"

    first[0].write_text("different")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        safe_extract_zip(archive, destination)
