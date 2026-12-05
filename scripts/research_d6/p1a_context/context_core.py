"""Shared, label-separated primitives for the LP-A-I contextual screen.

This module is deliberately CPU-only. Feature readers accept only registered IDs;
label readers are isolated behind role-specific functions in run_context.py.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "research_d6" / "p1a_context"
E2 = ROOT / "outputs" / "research_d6" / "p2" / "e2a1"
P3A = ROOT / "outputs" / "research_d6" / "p3_g1a" / "run_20261121_01"
P3B = ROOT / "outputs" / "research_d6" / "p3_g1b" / "run_20261121_01"
P1_TAPE = ROOT / "research_pilot" / "LP_W1_D5R_IMAGE_PILOT_V2_2V" / "p1_gate0_draft" / "D6_P1_WX_role_map_feedback_tape.csv"

E2_MANIFEST_SHA = {
    "registered_input_manifest.csv": "820947acd834aad337f1c46587051f3f4f9bdee6b174dcc2c89de0bb43830e63",
    "canonical_manifest.csv": "0fca669b4f69ed2071b4f4c0ce8f60728c6bd0e6efe126be580f23037b748133",
    "dinov2/feature_manifest.csv": "3588bab021a9cd8043d663c1d6ce46f366f89f89802fb1ac928dfae3360efddf",
}
MODEL = "dinov2_vitl14_reg"
CHECKPOINT_SHA = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
SOURCE_TREE_SHA = "7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c"
FEATURE_SCHEMA = "d6.e2.shared_spatial_tokens.v1"
PREPROCESS_SCHEMA = "d6.e2a1.canonical_rgb_letterbox.v1"
STATES = {"present": 1, "absent_assessable": 0,
          "unobservable_or_uncertain": None, "not_applicable": None}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_array(array: np.ndarray) -> str:
    value = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(value.dtype.str.encode("ascii"))
    h.update(repr(value.shape).encode("ascii"))
    h.update(value.tobytes())
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def csv_bytes(rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> bytes:
    from io import StringIO
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _csv_value(row.get(key, "")) for key in fieldnames})
    return buffer.getvalue().encode("utf-8")


def _csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, (float, np.floating)):
        return format(float(value), ".12g")
    return value


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_once(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_bytes()
        if existing == data:
            return sha256_bytes(existing)
        raise FileExistsError(f"refusing to overwrite nonidentical artifact: {path}")
    with path.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    return sha256_file(path)


def write_csv_once(path: Path, rows: Sequence[Mapping[str, object]], fieldnames: Sequence[str]) -> str:
    return write_once(path, csv_bytes(rows, fieldnames))


def write_json_once(path: Path, value: object) -> str:
    return write_once(path, json_bytes(value))


def sealed_reveal_update(path: Path, prediction_payload: bytes, reveal, update):
    """Persist and hash the pre-reveal prediction before invoking either callback."""
    digest = write_once(path, prediction_payload)
    if sha256_file(path) != digest:
        raise RuntimeError("prediction seal changed before feedback reveal")
    state = reveal()
    update(state)
    return state, digest


def normalize(vector: np.ndarray, *, label: str) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"cannot normalize empty/nonfinite vector: {label}")
    return (value / norm).astype(np.float32)


def load_array_verified(path: Path, expected_file_sha: str, expected_shape: tuple[int, ...],
                        expected_dtype: str) -> np.ndarray:
    actual = sha256_file(path)
    if actual.lower() != expected_file_sha.lower():
        raise RuntimeError(f"ARRAY_FILE_SHA_MISMATCH:{path.name}")
    array = np.load(path, allow_pickle=False)
    if array.shape != expected_shape or str(array.dtype) != expected_dtype:
        raise RuntimeError(f"ARRAY_SCHEMA_MISMATCH:{path.name}:{array.shape}:{array.dtype}")
    if array.dtype.kind in "fc" and not np.isfinite(array).all():
        raise RuntimeError(f"ARRAY_NONFINITE:{path.name}")
    return array


def load_record_verified(record_path: Path, expected_record_sha: str, image_id: str,
                         source_sha: str) -> dict:
    if sha256_file(record_path).lower() != expected_record_sha.lower():
        raise RuntimeError(f"RECORD_SHA_MISMATCH:{image_id}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    ident = record.get("identity", {})
    if ident.get("opaque_image_id", ident.get("image_id")) != image_id:
        raise RuntimeError(f"RECORD_ID_MISMATCH:{image_id}")
    if ident.get("source_sha256", "").lower() != source_sha.lower():
        raise RuntimeError(f"RECORD_SOURCE_SHA_MISMATCH:{image_id}")
    return record


def make_projection(input_dim: int, output_dim: int, seed: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    gaussian = rng.standard_normal((input_dim, output_dim), dtype=np.float64)
    q, _ = np.linalg.qr(gaussian, mode="reduced")
    return np.asarray(q, dtype=np.float32)


def novelty_roi(patches: np.ndarray, valid: np.ndarray, grid_size: int = 32,
                window_size: int = 3) -> tuple[int, int, float, int]:
    patches = np.asarray(patches, dtype=np.float32).reshape(grid_size, grid_size, -1)
    valid = np.asarray(valid, dtype=bool).reshape(grid_size, grid_size)
    if not valid.any():
        raise ValueError("no valid patches")
    mean = normalize(patches[valid].mean(axis=0), label="global_patch_mean")
    novelty = 1.0 - np.clip(np.einsum("hwd,d->hw", patches, mean), -1.0, 1.0)
    candidates: list[tuple[float, int, int]] = []
    for row in range(grid_size - window_size + 1):
        for col in range(grid_size - window_size + 1):
            window_valid = valid[row:row + window_size, col:col + window_size]
            if bool(window_valid.all()):
                score = float(novelty[row:row + window_size, col:col + window_size].mean())
                candidates.append((score, row, col))
    if not candidates:
        raise ValueError("no fully valid 3x3 window")
    # max score; exact ties resolve by earliest row-major candidate.
    best_score = max(item[0] for item in candidates)
    best = next(item for item in candidates if item[0] == best_score)
    return int(best[1]), int(best[2]), float(best[0]), len(candidates)


def roi_and_context_masks(valid: np.ndarray, roi_row: int, roi_col: int,
                          grid_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    mask = np.asarray(valid, dtype=bool).reshape(grid_size, grid_size)
    roi = np.zeros((grid_size, grid_size), dtype=bool)
    roi[roi_row:roi_row + 3, roi_col:roi_col + 3] = True
    outer = np.zeros((grid_size, grid_size), dtype=bool)
    r0, r1 = max(0, roi_row - 1), min(grid_size, roi_row + 4)
    c0, c1 = max(0, roi_col - 1), min(grid_size, roi_col + 4)
    outer[r0:r1, c0:c1] = True
    return roi & mask, outer & ~roi & mask


def spatial_representations(cls: np.ndarray, patches: np.ndarray, valid: np.ndarray,
                            roi_row: int, roi_col: int, projection_2048: np.ndarray,
                            projection_3072: np.ndarray) -> dict[str, np.ndarray]:
    cls = np.asarray(cls, dtype=np.float32).reshape(1024)
    patch_grid = np.asarray(patches, dtype=np.float32).reshape(32, 32, 1024)
    mask = np.asarray(valid, dtype=bool).reshape(32, 32)
    selected_roi, ring = roi_and_context_masks(mask, roi_row, roi_col)
    if not selected_roi.any():
        raise ValueError("ROI has no valid tokens")
    z_g = normalize(patch_grid[mask].mean(axis=0), label="global_patch_mean")
    z_r = normalize(patch_grid[selected_roi].mean(axis=0), label="roi_pool")
    if not ring.any():
        raise ValueError("empty context ring; no silent zero fill")
    z_c = normalize(patch_grid[ring].mean(axis=0), label="context_pool")
    concat = np.concatenate([z_r, z_c]).astype(np.float64) @ projection_2048.astype(np.float64)
    joint = np.concatenate([z_g, z_r, z_c]).astype(np.float64) @ projection_3072.astype(np.float64)
    return {
        "Global_CLS": normalize(cls, label="cls"),
        "Global_Patch_Mean": z_g,
        "ROI": z_r,
        "Context": z_c,
        "RC_Concat": normalize(concat, label="projected_concat"),
        "RC_Diff": (z_r - z_c).astype(np.float32),
        # In the frozen contract z_G is interpreted as the pooled global patch vector;
        # CLS remains a separate representation.
        "Joint_Global_ROI_Context": normalize(joint, label="projected_joint"),
    }


def point_to_canonical(x_norm: float, y_norm: float, metadata: Mapping[str, object],
                       valid_mask: np.ndarray, patch_size: int = 14) -> dict:
    x = float(x_norm)
    y = float(y_norm)
    if not np.isfinite([x, y]).all() or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError("point coordinates must be finite and normalized to [0,1]")
    rect = metadata.get("content_rect_xyxy")
    if not isinstance(rect, list) or len(rect) != 4:
        raise ValueError("canonical content rectangle unavailable")
    left, top, right, bottom = [float(v) for v in rect]
    resized_w = float(metadata.get("resized_width", 0))
    resized_h = float(metadata.get("resized_height", 0))
    if resized_w <= 0 or resized_h <= 0:
        raise ValueError("canonical resized geometry unavailable")
    # The annotation tool stores normalized coordinates on the EXIF-transposed display.
    # G1A canonicalization applies the same EXIF transpose before 448 letterboxing.
    xc = left + x * resized_w
    yc = top + y * resized_h
    col = min(31, max(0, int(np.floor(xc / patch_size))))
    row = min(31, max(0, int(np.floor(yc / patch_size))))
    mask = np.asarray(valid_mask, dtype=bool).reshape(32, 32)
    if not mask[row, col]:
        raise ValueError("point maps to invalid/padded patch")
    return {"x_canonical": xc, "y_canonical": yc, "row": row, "col": col}


def patch_center_valid_mask(content_rect_xyxy: Sequence[float], grid_size: int = 32,
                            patch_size: int = 14) -> np.ndarray:
    left, top, right, bottom = [float(v) for v in content_rect_xyxy]
    centers = (np.arange(grid_size, dtype=np.float64) + 0.5) * patch_size
    return ((centers[:, None] >= top) & (centers[:, None] < bottom)
            & (centers[None, :] >= left) & (centers[None, :] < right))


def validate_group_role_isolation(feedback_groups: Iterable[tuple[str, str]],
                                  future_groups: Iterable[tuple[str, str]]) -> None:
    if set(feedback_groups) & set(future_groups):
        raise ValueError("same registered sample group crosses feedback/future roles")


def enumerate_windows(valid_mask: np.ndarray, window_size: int = 3,
                      grid_size: int = 32) -> list[tuple[int, int]]:
    mask = np.asarray(valid_mask, dtype=bool).reshape(grid_size, grid_size)
    return [(r, c) for r in range(grid_size - window_size + 1)
            for c in range(grid_size - window_size + 1)
            if bool(mask[r:r + window_size, c:c + window_size].all())]


def window_hit_probability(point_row: int, point_col: int,
                           windows: Sequence[tuple[int, int]], window_size: int = 3) -> float:
    if not windows:
        raise ValueError("no legal random windows")
    hits = sum(r <= point_row < r + window_size and c <= point_col < c + window_size
               for r, c in windows)
    return hits / len(windows)


def point_window_distance(xc: float, yc: float, row: int, col: int,
                          patch_size: int = 14) -> float:
    center_x = (col + 1) * patch_size + patch_size / 2.0
    center_y = (row + 1) * patch_size + patch_size / 2.0
    return float(np.hypot(xc - center_x, yc - center_y))


def random_window_expected_distance(xc: float, yc: float,
                                    windows: Sequence[tuple[int, int]],
                                    patch_size: int = 14) -> float:
    return float(np.mean([point_window_distance(xc, yc, row, col, patch_size)
                          for row, col in windows]))


def binary_target(state: str) -> int | None:
    if state not in STATES:
        raise ValueError(f"illegal attribute state: {state!r}")
    return STATES[state]


def current_process_working_set_bytes() -> int | None:
    """Windows process working set without third-party dependencies."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
        return int(counters.WorkingSetSize) if ok else None
    except Exception:
        return None
