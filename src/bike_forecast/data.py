"""Download, extract, load, and audit the UCI Bike Sharing data.

The public functions in this module deliberately keep provenance and data
validation close to the data boundary.  In particular, archives are verified
before they are written, ZIP members are validated before extraction, and the
raw target decomposition columns are explicitly marked as forbidden model
inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path, PurePosixPath
import stat
from typing import Any
from urllib.request import Request, urlopen
import zipfile

import pandas as pd


UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/275/"
    "bike%2Bsharing%2Bdataset.zip"
)
"""Official UCI archive URL for dataset 275."""

UCI_ARCHIVE_SHA256 = (
    "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
)
"""SHA-256 of the official archive downloaded on 2026-08-03."""

ARCHIVE_FILENAME = "bike_sharing_dataset.zip"
EXPECTED_HOUR_ROWS = 17_379

RAW_HOUR_COLUMNS: tuple[str, ...] = (
    "instant",
    "dteday",
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed",
    "casual",
    "registered",
    "cnt",
)

# ``casual`` and ``registered`` exactly decompose the target.  ``instant`` and
# ``dteday`` are also intentionally excluded in favour of an explicit timestamp
# and derived calendar features.  ``cnt`` is the label, never an input feature.
PROHIBITED_FEATURE_COLUMNS: tuple[str, ...] = (
    "instant",
    "dteday",
    "casual",
    "registered",
    "cnt",
)
FORBIDDEN_FEATURE_COLUMNS = PROHIBITED_FEATURE_COLUMNS
LEAKAGE_COLUMNS: tuple[str, ...] = ("casual", "registered")


class DataContractError(ValueError):
    """Raised when the hourly CSV does not satisfy its structural contract."""


@dataclass(frozen=True)
class DownloadResult:
    """Provenance returned by :func:`download_dataset`."""

    path: Path
    sha256: str
    size_bytes: int
    downloaded: bool


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the lowercase SHA-256 digest of *path* without loading it all."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_digest(actual: str, expected: str | None) -> None:
    if expected is None:
        return
    normalized = expected.strip().lower()
    if len(normalized) != 64 or any(c not in "0123456789abcdef" for c in normalized):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal digest")
    if actual != normalized:
        raise DataContractError(
            f"archive SHA-256 mismatch: expected {normalized}, got {actual}"
        )


def download_dataset(
    raw_dir: str | Path,
    *,
    url: str = UCI_DATASET_URL,
    expected_sha256: str | None = UCI_ARCHIVE_SHA256,
    filename: str = ARCHIVE_FILENAME,
    timeout: float = 60.0,
) -> DownloadResult:
    """Download the UCI ZIP into *raw_dir* and verify its SHA-256.

    Existing archives are never silently overwritten.  A valid existing file
    is reused; an existing file with a different digest raises an error.  The
    response is first held in memory (the official archive is under 300 KiB),
    checked, and only then written, so an interrupted or corrupt response does
    not leave a file that looks complete.
    """

    if timeout <= 0:
        raise ValueError("timeout must be positive")
    destination_dir = Path(raw_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / filename

    if destination.exists():
        if not destination.is_file():
            raise DataContractError(f"archive path is not a file: {destination}")
        actual = sha256_file(destination)
        _validate_digest(actual, expected_sha256)
        return DownloadResult(destination, actual, destination.stat().st_size, False)

    request = Request(url, headers={"User-Agent": "bike-demand-forecast/1.0"})
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - caller controls URL
        payload = response.read()
    actual = hashlib.sha256(payload).hexdigest()
    _validate_digest(actual, expected_sha256)

    # Exclusive creation avoids overwriting a file concurrently placed here.
    with destination.open("xb") as handle:
        handle.write(payload)
    return DownloadResult(destination, actual, len(payload), True)


def _safe_member_path(root: Path, member_name: str) -> Path:
    # ZIP paths are specified with '/', but malicious archives sometimes use
    # backslashes to target Windows extraction routines.
    normalized_name = member_name.replace("\\", "/")
    member = PurePosixPath(normalized_name)
    if (
        not normalized_name
        or member.is_absolute()
        or any(part in {"", ".", ".."} for part in member.parts)
        or (member.parts and ":" in member.parts[0])
    ):
        raise DataContractError(f"unsafe ZIP member path: {member_name!r}")

    target = (root / Path(*member.parts)).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise DataContractError(f"ZIP member escapes destination: {member_name!r}") from exc
    return target


def safe_extract_zip(
    archive_path: str | Path,
    destination: str | Path,
    *,
    max_members: int = 1_000,
    max_uncompressed_bytes: int = 100 * 1024 * 1024,
) -> tuple[Path, ...]:
    """Safely and idempotently extract *archive_path* into *destination*.

    Path traversal, absolute paths, drive-prefixed paths, symlinks, encrypted
    entries, excessive member counts, and oversized expansions are rejected.
    Existing identical files are reused; conflicting files are not overwritten.
    """

    if max_members <= 0 or max_uncompressed_bytes <= 0:
        raise ValueError("ZIP extraction limits must be positive")
    archive = Path(archive_path)
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)

    extracted: list[Path] = []
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) > max_members:
            raise DataContractError(
                f"archive has {len(members)} members; limit is {max_members}"
            )
        total_size = sum(info.file_size for info in members)
        if total_size > max_uncompressed_bytes:
            raise DataContractError(
                f"archive expands to {total_size} bytes; limit is "
                f"{max_uncompressed_bytes}"
            )

        validated: list[tuple[zipfile.ZipInfo, Path]] = []
        for info in members:
            target = _safe_member_path(root, info.filename)
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise DataContractError(f"ZIP symlink is not allowed: {info.filename!r}")
            if info.flag_bits & 0x1:
                raise DataContractError(f"encrypted ZIP member is not allowed: {info.filename!r}")
            validated.append((info, target))

        # Nothing is written until every member has passed path/type/size checks.
        for info, target in validated:
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            payload = bundle.read(info)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not target.is_file() or sha256_file(target) != hashlib.sha256(payload).hexdigest():
                    raise FileExistsError(
                        f"refusing to overwrite a different extracted file: {target}"
                    )
            else:
                with target.open("xb") as handle:
                    handle.write(payload)
            extracted.append(target)

    return tuple(extracted)


def _resolve_hour_csv(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        matches = sorted(candidate.rglob("hour.csv"))
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise FileNotFoundError(f"hour.csv not found below {candidate}")
        raise DataContractError(f"multiple hour.csv files found below {candidate}: {matches}")
    raise FileNotFoundError(candidate)


def load_hour_data(path: str | Path) -> pd.DataFrame:
    """Load ``hour.csv``, create ``timestamp``, and sort chronologically.

    The raw 17-column schema is strict.  Duplicate timestamps are retained so
    :func:`audit_hour_data` can report them, but sorting is deterministic and
    stable.  Downstream feature construction rejects ambiguous duplicates.
    """

    csv_path = _resolve_hour_csv(path)
    frame = pd.read_csv(csv_path)
    actual_columns = tuple(frame.columns)
    missing = [column for column in RAW_HOUR_COLUMNS if column not in frame.columns]
    unexpected = [column for column in frame.columns if column not in RAW_HOUR_COLUMNS]
    if missing or unexpected or len(actual_columns) != len(RAW_HOUR_COLUMNS):
        raise DataContractError(
            "unexpected hour.csv schema; "
            f"missing={missing}, unexpected={unexpected}, columns={list(actual_columns)}"
        )

    try:
        dates = pd.to_datetime(frame["dteday"], format="%Y-%m-%d", errors="raise")
        hours = pd.to_numeric(frame["hr"], errors="raise")
    except (TypeError, ValueError) as exc:
        raise DataContractError(f"invalid dteday/hr values in {csv_path}") from exc
    if hours.isna().any() or (hours % 1 != 0).any() or not hours.between(0, 23).all():
        raise DataContractError("hr must contain integer values from 0 through 23")

    frame.insert(2, "timestamp", dates + pd.to_timedelta(hours.astype(int), unit="h"))
    frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return frame


def audit_hour_data(
    frame: pd.DataFrame,
    *,
    expected_row_count: int | None = None,
) -> dict[str, Any]:
    """Return a JSON-serialisable audit of hourly data and target integrity."""

    columns = list(frame.columns)
    missing_columns = [
        column for column in (*RAW_HOUR_COLUMNS, "timestamp") if column not in frame.columns
    ]
    unexpected_columns = [
        column
        for column in frame.columns
        if column not in (*RAW_HOUR_COLUMNS, "timestamp")
    ]
    missing_by_column = {column: int(frame[column].isna().sum()) for column in columns}

    if "timestamp" in frame.columns:
        timestamps = pd.to_datetime(frame["timestamp"], errors="coerce")
        duplicate_timestamps = int(timestamps.duplicated(keep=False).sum())
        invalid_timestamps = int(timestamps.isna().sum())
        valid_timestamps = timestamps.dropna()
        timestamp_start = (
            valid_timestamps.min().isoformat() if not valid_timestamps.empty else None
        )
        timestamp_end = (
            valid_timestamps.max().isoformat() if not valid_timestamps.empty else None
        )
        chronological = bool(timestamps.is_monotonic_increasing)
        strictly_increasing = bool(
            invalid_timestamps == 0
            and not timestamps.duplicated().any()
            and timestamps.is_monotonic_increasing
        )
        if not valid_timestamps.empty:
            unique_timestamps = pd.DatetimeIndex(valid_timestamps.unique()).sort_values()
            complete_axis = pd.date_range(
                unique_timestamps.min(), unique_timestamps.max(), freq="h"
            )
            missing_hours = complete_axis.difference(unique_timestamps)
            if len(missing_hours):
                missing_series = pd.Series(missing_hours)
                run_groups = missing_series.diff().ne(pd.Timedelta(hours=1)).cumsum()
                max_consecutive_missing = int(
                    missing_series.groupby(run_groups).size().max()
                )
            else:
                max_consecutive_missing = 0
            complete_hour_count = int(len(complete_axis))
            missing_hour_count = int(len(missing_hours))
            missing_hour_examples = [
                timestamp.isoformat() for timestamp in missing_hours[:20]
            ]
        else:
            complete_hour_count = 0
            missing_hour_count = 0
            missing_hour_examples = []
            max_consecutive_missing = 0
    else:
        duplicate_timestamps = 0
        invalid_timestamps = len(frame)
        timestamp_start = None
        timestamp_end = None
        chronological = False
        strictly_increasing = False
        complete_hour_count = 0
        missing_hour_count = 0
        missing_hour_examples = []
        max_consecutive_missing = 0

    identity_columns_present = all(
        column in frame.columns for column in ("casual", "registered", "cnt")
    )
    if identity_columns_present:
        casual = pd.to_numeric(frame["casual"], errors="coerce")
        registered = pd.to_numeric(frame["registered"], errors="coerce")
        count = pd.to_numeric(frame["cnt"], errors="coerce")
        valid_identity = casual.notna() & registered.notna() & count.notna()
        mismatch = (~valid_identity) | ((casual + registered) != count)
        target_identity_violations = int(mismatch.sum())
    else:
        target_identity_violations = len(frame)

    allowed_values = {
        "season": {1, 2, 3, 4},
        "yr": {0, 1},
        "mnth": set(range(1, 13)),
        "hr": set(range(24)),
        "holiday": {0, 1},
        "weekday": set(range(7)),
        "workingday": {0, 1},
        "weathersit": {1, 2, 3, 4},
    }
    domain_violations: dict[str, int] = {}
    for column, allowed in allowed_values.items():
        if column not in frame:
            domain_violations[column] = int(len(frame))
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        domain_violations[column] = int((~numeric.isin(allowed)).sum())
    for column in ("temp", "atemp", "hum", "windspeed"):
        if column not in frame:
            domain_violations[column] = int(len(frame))
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        domain_violations[column] = int(
            (numeric.isna() | ~numeric.between(0.0, 1.0)).sum()
        )
    for column in ("casual", "registered", "cnt"):
        if column not in frame:
            domain_violations[column] = int(len(frame))
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        domain_violations[column] = int(
            (numeric.isna() | (numeric < 0) | (numeric % 1 != 0)).sum()
        )
    total_domain_violations = int(sum(domain_violations.values()))

    row_count_matches = expected_row_count is None or len(frame) == expected_row_count
    passed = bool(
        not missing_columns
        and not unexpected_columns
        and sum(missing_by_column.values()) == 0
        and int(frame.duplicated().sum()) == 0
        and duplicate_timestamps == 0
        and invalid_timestamps == 0
        and strictly_increasing
        and target_identity_violations == 0
        and total_domain_violations == 0
        and row_count_matches
    )
    return {
        "passed": passed,
        "row_count": int(len(frame)),
        "expected_row_count": expected_row_count,
        "row_count_matches_expected": bool(row_count_matches),
        "column_count": int(len(columns)),
        "columns": columns,
        "missing_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "missing_by_column": missing_by_column,
        "total_missing_values": int(sum(missing_by_column.values())),
        "duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_timestamps": duplicate_timestamps,
        "invalid_timestamps": invalid_timestamps,
        "timestamp_start": timestamp_start,
        "timestamp_end": timestamp_end,
        "complete_hour_axis_count": complete_hour_count,
        "missing_hour_count": missing_hour_count,
        "missing_hour_examples": missing_hour_examples,
        "max_consecutive_missing_hours": max_consecutive_missing,
        "chronologically_sorted": chronological,
        "timestamps_strictly_increasing": strictly_increasing,
        "target_identity": "casual + registered == cnt",
        "target_identity_violations": target_identity_violations,
        "domain_violations_by_column": domain_violations,
        "total_domain_violations": total_domain_violations,
        "prohibited_feature_columns": list(PROHIBITED_FEATURE_COLUMNS),
    }


def prepare_dataset(
    raw_dir: str | Path,
    *,
    url: str = UCI_DATASET_URL,
    expected_sha256: str | None = UCI_ARCHIVE_SHA256,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download, safely extract, load, and audit the official hourly data."""

    raw_path = Path(raw_dir)
    result = download_dataset(
        raw_path,
        url=url,
        expected_sha256=expected_sha256,
    )
    safe_extract_zip(result.path, raw_path)
    frame = load_hour_data(raw_path)
    audit = audit_hour_data(frame, expected_row_count=EXPECTED_HOUR_ROWS)
    audit["archive_path"] = str(result.path)
    audit["archive_sha256"] = result.sha256
    audit["archive_size_bytes"] = result.size_bytes
    audit["downloaded"] = result.downloaded
    if not audit["passed"]:
        raise DataContractError(f"hour.csv failed audit: {audit}")
    return frame, audit


# Readable aliases for callers that use the dataset's hourly terminology.
download_uci_dataset = download_dataset
load_hourly_data = load_hour_data
audit_dataset = audit_hour_data


__all__ = [
    "ARCHIVE_FILENAME",
    "DataContractError",
    "DownloadResult",
    "EXPECTED_HOUR_ROWS",
    "FORBIDDEN_FEATURE_COLUMNS",
    "LEAKAGE_COLUMNS",
    "PROHIBITED_FEATURE_COLUMNS",
    "RAW_HOUR_COLUMNS",
    "UCI_ARCHIVE_SHA256",
    "UCI_DATASET_URL",
    "audit_dataset",
    "audit_hour_data",
    "download_dataset",
    "download_uci_dataset",
    "load_hour_data",
    "load_hourly_data",
    "prepare_dataset",
    "safe_extract_zip",
    "sha256_file",
]
