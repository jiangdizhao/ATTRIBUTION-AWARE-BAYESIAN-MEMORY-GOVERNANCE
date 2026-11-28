"""Shared, side-effect-free helpers for the LP-D6-P3-G1C audit."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "outputs/research_d6/p3_g1c/run_20261128_01"
SNAPSHOT = RUN / "snapshot"


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    if path.exists():
        raise FileExistsError(f"REFUSING_TO_OVERWRITE:{path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="raise", lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: _csv_value(row.get(k)) for k in fields})


def write_json(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(f"REFUSING_TO_OVERWRITE:{path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return format(value, ".17g")
    return value


def require(condition: bool, code: str) -> None:
    if not condition:
        raise RuntimeError(code)


def file_map(paths: Iterable[Path], base: Path | None = None) -> dict[str, str]:
    result = {}
    for path in paths:
        key = str(path.relative_to(base)) if base else str(path)
        result[key] = sha_file(path)
    return result


def verify_manifest_files(manifest: dict[str, Any], base: Path) -> None:
    for rel, expected in manifest["files"].items():
        path = base / rel
        require(path.is_file(), f"SNAPSHOT_FILE_MISSING:{rel}")
        require(sha_file(path) == expected["sha256"], f"SNAPSHOT_FILE_SHA_MISMATCH:{rel}")


def no_overwrite_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

