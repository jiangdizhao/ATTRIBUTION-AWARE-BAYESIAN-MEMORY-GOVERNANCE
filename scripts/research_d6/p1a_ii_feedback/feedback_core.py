from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

DIM = 1024
LAMBDA = 1.0
CUE_ID = "texture_disruption"
VALID_SINGLE_STATES = {"present", "absent_assessable", "unobservable_or_uncertain", "not_applicable"}
POINT_ROLES = {"abrasion_candidate", "confirmed_confusable_region", "other", "unknown"}
VISIBILITY = {"yes", "no", "uncertain"}
COMPARISON_Q = {"left_stronger": 1, "right_stronger": -1, "similar": 0}
EVENT_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def write_once(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256_file(path)


def write_once_json(path: Path, value: Any) -> str:
    return write_once(path, stable_json_bytes(value))


def atomic_json(path: Path, value: Any) -> str:
    payload = stable_json_bytes(value)
    atomic_write(path, payload)
    return sha256_bytes(payload)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def npz_bytes(**arrays: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    # Fixed ZIP timestamps keep hashes stable across fresh processes and reruns.
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, value in arrays.items():
            member = io.BytesIO()
            np.save(member, np.asarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, member.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    return buffer.getvalue()


def round_half_up_ratio(numerator: int, denominator: int) -> int:
    if numerator < 0 or denominator <= 0:
        raise ValueError("round_half_up_ratio requires numerator >= 0 and denominator > 0")
    quotient, remainder = divmod(numerator, denominator)
    return quotient + int(2 * remainder >= denominator)


def canonical_geometry(width: int, height: int, *, input_size: int = 448, patch_size: int = 14) -> dict[str, Any]:
    if width <= 0 or height <= 0:
        raise ValueError("image dimensions must be positive")
    if width >= height:
        resized_w, resized_h = input_size, round_half_up_ratio(height * input_size, width)
    else:
        resized_h, resized_w = input_size, round_half_up_ratio(width * input_size, height)
    left = (input_size - resized_w) // 2
    top = (input_size - resized_h) // 2
    right, bottom = left + resized_w, top + resized_h
    grid = input_size // patch_size
    centers = (np.arange(grid, dtype=np.float64) + 0.5) * patch_size
    valid = ((centers[:, None] >= top) & (centers[:, None] < bottom)
             & (centers[None, :] >= left) & (centers[None, :] < right))
    return {
        "source_width": int(width), "source_height": int(height),
        "input_size": input_size, "patch_size": patch_size, "grid_size": grid,
        "resized_width": resized_w, "resized_height": resized_h,
        "content_rect_xyxy": [left, top, right, bottom],
        "padding_ltrb": [left, top, input_size - right, input_size - bottom],
        "rounding_policy": "nearest positive integer; exact halves round upward",
        "valid_patch_mask": valid,
    }


def point_record(pixel_x: int, pixel_y: int, geometry: Mapping[str, Any]) -> dict[str, Any]:
    width, height = int(geometry["source_width"]), int(geometry["source_height"])
    if not (0 <= pixel_x < width and 0 <= pixel_y < height):
        raise ValueError("point pixel lies outside the EXIF-corrected source image")
    u, v = (pixel_x + 0.5) / width, (pixel_y + 0.5) / height
    left, top, _right, _bottom = [float(x) for x in geometry["content_rect_xyxy"]]
    xc = left + u * int(geometry["resized_width"])
    yc = top + v * int(geometry["resized_height"])
    patch_size = int(geometry["patch_size"])
    grid = int(geometry["grid_size"])
    col = min(grid - 1, max(0, int(np.floor(xc / patch_size))))
    row = min(grid - 1, max(0, int(np.floor(yc / patch_size))))
    mask = np.asarray(geometry["valid_patch_mask"], dtype=bool).reshape(grid, grid)
    return {
        "source_width": width, "source_height": height,
        "point_x_px": int(pixel_x), "point_y_px": int(pixel_y),
        "point_x_norm_center": float(u), "point_y_norm_center": float(v),
        "canonical_x": float(xc), "canonical_y": float(yc),
        "patch_row": row, "patch_col": col, "patch_valid": bool(mask[row, col]),
        "transform_scale_x": float(geometry["resized_width"] / width),
        "transform_scale_y": float(geometry["resized_height"] / height),
        "padding_ltrb": list(geometry["padding_ltrb"]),
    }


def region_masks(point: Mapping[str, Any], valid_patch_mask: np.ndarray,
                 *, grid_size: int = 32) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    valid = np.asarray(valid_patch_mask, dtype=bool).reshape(grid_size, grid_size)
    row, col = int(point["patch_row"]), int(point["patch_col"])
    if not bool(point.get("patch_valid")) or not valid[row, col]:
        return np.zeros_like(valid), np.zeros_like(valid), {"valid": False, "reason": "point_patch_invalid"}
    candidates: list[tuple[float, int, int]] = []
    x, y = float(point["canonical_x"]), float(point["canonical_y"])
    patch = 14
    for r0 in range(grid_size - 2):
        for c0 in range(grid_size - 2):
            if not valid[r0:r0 + 3, c0:c0 + 3].all():
                continue
            if not (r0 <= row < r0 + 3 and c0 <= col < c0 + 3):
                continue
            cx, cy = (c0 + 1.5) * patch, (r0 + 1.5) * patch
            candidates.append(((cx - x) ** 2 + (cy - y) ** 2, r0, c0))
    if not candidates:
        return np.zeros_like(valid), np.zeros_like(valid), {"valid": False, "reason": "no_full_target_window"}
    _distance, r0, c0 = min(candidates, key=lambda item: (item[0], item[1], item[2]))
    target = np.zeros_like(valid)
    target[r0:r0 + 3, c0:c0 + 3] = True
    context = np.zeros_like(valid)
    r1, r2 = max(0, r0 - 1), min(grid_size, r0 + 4)
    c1, c2 = max(0, c0 - 1), min(grid_size, c0 + 4)
    context[r1:r2, c1:c2] = True
    context &= ~target
    context &= valid
    if not context.any():
        return target, context, {"valid": False, "reason": "empty_context", "target_origin": [r0, c0]}
    return target, context, {"valid": True, "reason": "", "target_origin": [r0, c0],
                             "target_patch_count": int(target.sum()), "context_patch_count": int(context.sum())}


def unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(value.astype(np.float64)))
    if not np.isfinite(norm) or norm <= 1e-12:
        raise ValueError("cannot normalize empty/nonfinite/zero feature vector")
    return np.ascontiguousarray(value / np.float32(norm), dtype=np.float32)


def relation_from_tokens(patch_tokens: np.ndarray, point: Mapping[str, Any],
                         valid_patch_mask: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
    tokens = np.asarray(patch_tokens, dtype=np.float32)
    if tokens.shape != (1024, DIM) or not np.isfinite(tokens).all():
        return None, {"valid": False, "reason": "patch_token_shape_or_finiteness"}
    target, context, details = region_masks(point, valid_patch_mask)
    if not details["valid"]:
        return None, details
    try:
        r = unit(tokens[target.reshape(-1)].mean(axis=0))
        c = unit(tokens[context.reshape(-1)].mean(axis=0))
    except ValueError:
        return None, {"valid": False, "reason": "zero_or_nonfinite_pooled_region"}
    z = np.asarray(r.astype(np.float64) - c.astype(np.float64), dtype=np.float64)
    if not np.isfinite(z).all():
        return None, {"valid": False, "reason": "nonfinite_relation_vector"}
    return z, details


class PairwiseRidge:
    """Fixed float64, no-intercept pairwise Ridge. It accepts only (event_id, d, q)."""

    def __init__(self, dimension: int = DIM, regularization: float = LAMBDA):
        self.dimension = int(dimension)
        self.regularization = float(regularization)
        if self.dimension <= 0 or self.regularization != LAMBDA:
            raise ValueError("this contract fixes lambda=1 and a positive feature dimension")
        self.event_ids: list[str] = []
        self.differences: list[np.ndarray] = []
        self.targets: list[int] = []

    @property
    def D(self) -> np.ndarray:
        return np.stack(self.differences).astype(np.float64) if self.differences else np.empty((0, self.dimension), dtype=np.float64)

    @property
    def q(self) -> np.ndarray:
        return np.asarray(self.targets, dtype=np.float64)

    def weights(self) -> np.ndarray:
        if not self.targets:
            return np.zeros(self.dimension, dtype=np.float64)
        d, q = self.D, self.q
        alpha = np.linalg.solve(d @ d.T + self.regularization * np.eye(len(q), dtype=np.float64), q)
        return d.T @ alpha

    def scores(self, z_left: np.ndarray, z_right: np.ndarray) -> tuple[float, float, float]:
        w = self.weights()
        zl = np.asarray(z_left, dtype=np.float64).reshape(-1)
        zr = np.asarray(z_right, dtype=np.float64).reshape(-1)
        if zl.shape != (self.dimension,) or zr.shape != (self.dimension,):
            raise ValueError("relation vector dimension mismatch")
        left, right = float(w @ zl), float(w @ zr)
        return left, right, left - right

    def observe(self, event_id: str, difference: np.ndarray, q_value: int) -> None:
        if not EVENT_ID_RE.fullmatch(event_id):
            raise ValueError("invalid opaque event id")
        if event_id in self.event_ids:
            raise ValueError("feedback event may be consumed only once")
        d = np.asarray(difference, dtype=np.float64).reshape(-1)
        if d.shape != (self.dimension,) or not np.isfinite(d).all() or q_value not in (-1, 0, 1):
            raise ValueError("invalid pairwise training event")
        self.event_ids.append(event_id)
        self.differences.append(d.copy())
        self.targets.append(int(q_value))

    def digest(self) -> str:
        return sha256_bytes(npz_bytes(D=self.D, q=self.q, w=self.weights(),
                                      event_ids=np.asarray(self.event_ids, dtype="U")))


def valid_feedback(comparison: str, left_visibility: str, right_visibility: str,
                   left_region_valid: bool, right_region_valid: bool) -> tuple[bool, int | None, str]:
    if comparison not in {*COMPARISON_Q, "unjudgeable"}:
        raise ValueError("invalid comparison choice")
    if left_visibility not in VISIBILITY or right_visibility not in VISIBILITY:
        raise ValueError("invalid reference-texture visibility")
    if comparison == "unjudgeable":
        return False, None, "unjudgeable"
    if left_visibility != "yes" or right_visibility != "yes":
        return False, None, "reference_texture_not_confirmed_visible"
    if not left_region_valid or not right_region_valid:
        return False, None, "invalid_point_or_region"
    return True, COMPARISON_Q[comparison], ""


def _event_stem(pair_id: str, revision: int) -> str:
    if not EVENT_ID_RE.fullmatch(pair_id) or revision < 0:
        raise ValueError("invalid pair id or revision")
    return f"{pair_id}_r{revision:02d}"


def _state_file(root: Path, filename: str) -> Path:
    base = (root / "model_states").resolve()
    path = (base / filename).resolve()
    if not path.is_relative_to(base):
        raise ValueError("model state path escaped its output directory")
    return path


def save_state(root: Path, model: PairwiseRidge) -> dict[str, Any]:
    arrays = {"D": model.D, "q": model.q, "w": model.weights(),
              "event_ids": np.asarray(model.event_ids, dtype="U"),
              "lambda": np.asarray([model.regularization], dtype=np.float64)}
    payload = npz_bytes(**arrays)
    digest = sha256_bytes(payload)
    filename = f"state_{len(model.targets):04d}_{digest[:16]}.npz"
    path = _state_file(root, filename)
    if path.exists():
        if sha256_file(path) != digest:
            raise FileExistsError("immutable model-state filename collision")
    else:
        write_once(path, payload)
    pointer = {
        "schema": "a_ii_0.model_pointer.v1", "state_file": filename,
        "state_sha256": digest, "state_digest": model.digest(),
        "event_count": len(model.targets), "dimension": model.dimension,
        "lambda": model.regularization,
    }
    atomic_json(root / "model_states" / "current_state.json", pointer)
    return pointer


def load_state_file(root: Path, filename: str, expected_sha256: str | None = None) -> PairwiseRidge:
    path = _state_file(root, filename)
    if not path.is_file():
        raise FileNotFoundError(path)
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError("model-state SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as data:
        d = np.asarray(data["D"], dtype=np.float64)
        q = np.asarray(data["q"], dtype=np.float64)
        w = np.asarray(data["w"], dtype=np.float64)
        ids = [str(x) for x in data["event_ids"].tolist()]
        lam = float(np.asarray(data["lambda"]).reshape(-1)[0])
    if d.shape != (len(q), DIM) or len(ids) != len(q) or lam != LAMBDA:
        raise ValueError("saved model-state schema mismatch")
    model = PairwiseRidge(DIM, lam)
    for event_id, diff, target in zip(ids, d, q):
        model.observe(event_id, diff, int(target))
    if not np.allclose(model.weights(), w, atol=1e-10, rtol=0.0):
        raise ValueError("saved weights disagree with the registered dual solution")
    return model


def load_current_state(root: Path) -> tuple[PairwiseRidge, dict[str, Any]]:
    pointer_path = root / "model_states" / "current_state.json"
    if not pointer_path.exists():
        model = PairwiseRidge()
        pointer = save_state(root, model)
        return model, pointer
    pointer = read_json(pointer_path)
    model = load_state_file(root, pointer["state_file"], pointer["state_sha256"])
    if model.digest() != pointer.get("state_digest") or len(model.targets) != pointer.get("event_count"):
        raise ValueError("current-state pointer does not match immutable model state")
    return model, pointer


def seal_prediction(root: Path, pair_input: Mapping[str, Any], z_left: np.ndarray | None,
                    z_right: np.ndarray | None, left_region_valid: bool, right_region_valid: bool,
                    *, model_override: PairwiseRidge | None = None,
                    state_file_override: str | None = None) -> dict[str, Any]:
    forbidden = {"comparison", "q", "attribute_state", "single_state", "synthetic_truth"} & set(pair_input)
    if forbidden:
        raise ValueError(f"prediction input contains forbidden label fields: {sorted(forbidden)}")
    pair_id, revision = str(pair_input["pair_id"]), int(pair_input.get("revision", 0))
    stem = _event_stem(pair_id, revision)
    root = Path(root)
    input_path = root / "pair_inputs" / f"{stem}.json"
    input_value = dict(pair_input)
    input_sha = sha256_bytes(stable_json_bytes(input_value))
    if input_path.exists():
        old = read_json(input_path)
        if sha256_bytes(stable_json_bytes(old)) != input_sha:
            raise FileExistsError("sealed pair input changed; use an explicit versioned revision")
    else:
        write_once_json(input_path, input_value)
    if state_file_override is not None:
        model = load_state_file(root, state_file_override)
        before_file = state_file_override
    elif model_override is None:
        model, pointer = load_current_state(root)
        before_file = pointer["state_file"]
    else:
        model, pointer = model_override, {}
        before_file = ""
    dim = model.dimension
    zl = np.zeros(dim, dtype=np.float64) if z_left is None else np.asarray(z_left, dtype=np.float64).reshape(-1)
    zr = np.zeros(dim, dtype=np.float64) if z_right is None else np.asarray(z_right, dtype=np.float64).reshape(-1)
    if zl.shape != (dim,) or zr.shape != (dim,):
        raise ValueError("prediction relation vector dimension mismatch")
    diff = zl - zr
    feature_payload = npz_bytes(z_left=zl, z_right=zr, difference=diff)
    feature_sha = sha256_bytes(feature_payload)
    feature_path = root / "pair_features" / f"{stem}.npz"
    if not feature_path.exists():
        write_once(feature_path, feature_payload)
    elif sha256_file(feature_path) != feature_sha:
        raise FileExistsError("sealed pair features changed; use an explicit versioned revision")
    scores_valid = bool(left_region_valid and right_region_valid and z_left is not None and z_right is not None)
    if scores_valid:
        a_left, a_right, delta = model.scores(zl, zr)
    else:
        a_left = a_right = delta = None
    record = {
        "schema": "a_ii_0.prediction_seal.v1", "pair_id": pair_id,
        "revision": revision, "event_index": int(pair_input["presentation_order"]),
        "cue_id": CUE_ID, "pair_input_sha256": input_sha,
        "feature_bundle": f"pair_features/{stem}.npz", "feature_bundle_sha256": feature_sha,
        "state_before_file": before_file, "state_before_digest": model.digest(),
        "left_region_valid": bool(left_region_valid), "right_region_valid": bool(right_region_valid),
        "scores_valid": scores_valid, "a_left": a_left, "a_right": a_right,
        "predicted_delta_left_minus_right": delta,
        "sealed_without_comparison": True,
    }
    seal_path = root / "predictions" / f"{stem}.json"
    if seal_path.exists():
        existing = read_json(seal_path)
        if existing != record:
            raise FileExistsError("prediction is write-once and does not match restored input/state")
        return existing
    write_once_json(seal_path, record)
    return record


def _latest_feedback_rows(root: Path) -> list[dict[str, Any]]:
    paths = sorted((root / "feedback").glob("*.json")) if (root / "feedback").exists() else []
    latest: dict[str, dict[str, Any]] = {}
    for path in paths:
        record = read_json(path)
        pair_id = str(record["pair_id"])
        if pair_id not in latest or int(record["revision"]) > int(latest[pair_id]["revision"]):
            latest[pair_id] = record
    return sorted(latest.values(), key=lambda row: (int(row["event_index"]), str(row["pair_id"])))


def rebuild_state(root: Path) -> dict[str, Any]:
    model = PairwiseRidge()
    rows = _latest_feedback_rows(root)
    for row in rows:
        if not row["accepted"]:
            continue
        if int(row["q"]) not in (-1, 0, 1):
            raise ValueError("accepted feedback receipt has invalid q")
        stem = _event_stem(str(row["pair_id"]), int(row["revision"]))
        feature_path = root / "pair_features" / f"{stem}.npz"
        if sha256_file(feature_path) != row["feature_bundle_sha256"]:
            raise ValueError("feedback feature identity changed")
        with np.load(feature_path, allow_pickle=False) as data:
            diff = np.asarray(data["difference"], dtype=np.float64)
        model.observe(f"{row['pair_id']}_r{int(row['revision']):02d}", diff, int(row["q"]))
        save_state(root, model)
    return save_state(root, model)


def save_feedback(root: Path, pair_input: Mapping[str, Any], comparison: str,
                  confidence: str, explanation_raw: str,
                  revision_reason: str = "") -> tuple[dict[str, Any], dict[str, Any]]:
    if confidence not in {"high", "medium", "low"}:
        raise ValueError("invalid comparison confidence")
    pair_id, revision = str(pair_input["pair_id"]), int(pair_input.get("revision", 0))
    stem = _event_stem(pair_id, revision)
    seal_path = root / "predictions" / f"{stem}.json"
    if not seal_path.is_file():
        raise RuntimeError("comparison cannot be revealed before prediction is sealed")
    seal = read_json(seal_path)
    input_path = root / "pair_inputs" / f"{stem}.json"
    if sha256_bytes(stable_json_bytes(read_json(input_path))) != seal["pair_input_sha256"]:
        raise ValueError("pair input and prediction seal do not match")
    if any(k in seal for k in ("comparison", "q", "attribute_state")):
        raise ValueError("prediction seal leaked comparison/label")
    accepted, q_value, skip_reason = valid_feedback(
        comparison, str(pair_input["left_reference_texture_visible"]),
        str(pair_input["right_reference_texture_visible"]),
        bool(seal["left_region_valid"]), bool(seal["right_region_valid"]),
    )
    path = root / "feedback" / f"{stem}.json"
    if path.exists():
        raise FileExistsError("feedback event has already been consumed; correction requires a versioned revision")
    receipt = {
        "schema": "a_ii_0.feedback_receipt.v1", "pair_id": pair_id,
        "revision": revision, "event_index": int(pair_input["presentation_order"]),
        "prediction_seal_sha256": sha256_file(seal_path),
        "feature_bundle_sha256": seal["feature_bundle_sha256"],
        "comparison": comparison, "q": q_value, "accepted": accepted,
        "skip_reason": skip_reason, "confidence": confidence,
        "explanation_raw": explanation_raw, "weighting": "unit",
        "revision_reason": revision_reason,
    }
    write_once_json(path, receipt)
    pointer = rebuild_state(root)
    return receipt, pointer


def revise_tail_feedback(root: Path, pair_input: Mapping[str, Any], comparison: str,
                         confidence: str, explanation_raw: str,
                         revision_reason: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Append a comparison-only revision for the final consumed event and rebuild its legal prefix."""
    if not revision_reason.strip():
        raise ValueError("a versioned feedback revision requires a reason")
    pair_id = str(pair_input["pair_id"])
    latest_rows = _latest_feedback_rows(root)
    current = next((row for row in latest_rows if row["pair_id"] == pair_id), None)
    if current is None:
        raise ValueError("cannot revise a feedback event that has not been consumed")
    later = [row for row in latest_rows if int(row["event_index"]) > int(current["event_index"])]
    if later:
        raise RuntimeError("only the tail feedback can be revised in place; replay later events from a legal prefix")
    old_stem = _event_stem(pair_id, int(current["revision"]))
    old_seal_path = root / "predictions" / f"{old_stem}.json"
    old_seal = read_json(old_seal_path)
    old_input = read_json(root / "pair_inputs" / f"{old_stem}.json")
    new_input = dict(old_input)
    new_input["revision"] = int(current["revision"]) + 1
    new_input["revision_of"] = int(current["revision"])
    new_input["revision_reason"] = revision_reason
    old_feature_path = root / "pair_features" / f"{old_stem}.npz"
    with np.load(old_feature_path, allow_pickle=False) as data:
        zl = np.asarray(data["z_left"], dtype=np.float64)
        zr = np.asarray(data["z_right"], dtype=np.float64)
    seal = seal_prediction(
        root, new_input, zl, zr, bool(old_seal["left_region_valid"]),
        bool(old_seal["right_region_valid"]),
        state_file_override=str(old_seal["state_before_file"]),
    )
    return save_feedback(root, new_input, comparison, confidence, explanation_raw, revision_reason)


def fresh_score(root: Path, prediction_path: Path) -> dict[str, Any]:
    model, pointer = load_current_state(root)
    record = read_json(prediction_path)
    stem = _event_stem(record["pair_id"], int(record["revision"]))
    with np.load(root / "pair_features" / f"{stem}.npz", allow_pickle=False) as data:
        left = np.asarray(data["z_left"], dtype=np.float64)
        right = np.asarray(data["z_right"], dtype=np.float64)
    if not record["scores_valid"]:
        return {"pair_id": record["pair_id"], "delta": None, "state_digest": model.digest(),
                "current_state_digest": pointer["state_digest"]}
    a_left, a_right, delta = model.scores(left, right)
    return {"pair_id": record["pair_id"], "a_left": a_left, "a_right": a_right,
            "delta": delta, "state_digest": model.digest(),
            "current_state_digest": pointer["state_digest"]}
