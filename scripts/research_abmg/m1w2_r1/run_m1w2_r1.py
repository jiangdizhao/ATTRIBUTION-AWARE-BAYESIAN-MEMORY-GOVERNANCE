"""Reconstruct and run the frozen four-arm M1-W2 matched stream.

Private caches and event receipts are written only to the explicitly supplied
local output directory. The test JSON reader decodes image_path before the
stream, one queried anomaly_class after its group seal, a queried defect's
mask_path only after Binary=1, and all Binary labels only after the global seal.
It never decodes a Type field.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.research_abmg.m1w1 import native_runtime as native
from scripts.research_abmg.m1w1.core import (
    CandidateTemplate, audit_mask_file, canonical_sha256,
)
from scripts.research_abmg.m1w1.native_writer import prepare_native_candidates


PRODUCTS = ("porcelain_doll", "sim_card_set")
ARMS = ("B0", "B1", "B-count-fixed", "B-mask-fixed")
OLD_TRIGGER_FILE_SHA = {
    "porcelain_doll": "5e7bbdfc2211ba980c9955a24dba220cae17a560556b671d4c309dd983b1027c",
    "sim_card_set": "de43d606bfca2f8b9faf1ea3e2de7b36be6caf50cb1917be1b45b90c78db723f",
}
EXPECTED_CHECKPOINT_SHA = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
EXPECTED_HUB_TREE_SHA = "7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c"
MAX_GPU_SECONDS = 4 * 60 * 60
MIN_FREE_BYTES = 130 * 1024**3
FEATURE_SHAPE = (784, 4096)


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_bytes(value) + b"\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(payload).hexdigest()


def append_jsonl(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_bytes(value) + b"\n"
    with path.open("ab") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize_relative(value: str) -> str:
    return str(value).replace("\\", "/").lstrip("/")


def _ws(data: Any, pos: int) -> int:
    while pos < len(data) and data[pos] in b" \t\r\n":
        pos += 1
    return pos


def _string_end(data: Any, pos: int) -> int:
    if data[pos] != 34:
        raise ValueError("expected JSON string")
    pos += 1
    while pos < len(data):
        byte = data[pos]
        if byte == 92:
            pos += 2
        elif byte == 34:
            return pos + 1
        else:
            pos += 1
    raise ValueError("unterminated JSON string")


def _value_end(data: Any, pos: int) -> int:
    pos = _ws(data, pos)
    if pos >= len(data):
        raise ValueError("missing JSON value")
    first = data[pos]
    if first == 34:
        return _string_end(data, pos)
    if first in (123, 91):
        stack = [125 if first == 123 else 93]
        pos += 1
        in_string = False
        while pos < len(data) and stack:
            byte = data[pos]
            if in_string:
                if byte == 92:
                    pos += 2
                    continue
                if byte == 34:
                    in_string = False
                pos += 1
                continue
            if byte == 34:
                in_string = True
            elif byte == 123:
                stack.append(125)
            elif byte == 91:
                stack.append(93)
            elif byte in (125, 93):
                if byte != stack[-1]:
                    raise ValueError("mismatched JSON container")
                stack.pop()
            pos += 1
        if stack:
            raise ValueError("unterminated JSON container")
        return pos
    while pos < len(data) and data[pos] not in b",}] \t\r\n":
        pos += 1
    return pos


def _object_selected(data: Any, start: int, wanted: set[str]) -> dict[str, Any]:
    pos = _ws(data, start)
    if data[pos] != 123:
        raise ValueError("expected JSON object")
    pos += 1
    result: dict[str, Any] = {}
    while True:
        pos = _ws(data, pos)
        if data[pos] == 125:
            return result
        key_end = _string_end(data, pos)
        key = json.loads(bytes(data[pos:key_end]).decode("utf-8"))
        pos = _ws(data, key_end)
        if data[pos] != 58:
            raise ValueError("expected colon in JSON object")
        value_start = _ws(data, pos + 1)
        value_end = _value_end(data, value_start)
        if key in wanted:
            result[str(key)] = json.loads(bytes(data[value_start:value_end]).decode("utf-8"))
        pos = _ws(data, value_end)
        if data[pos] == 44:
            pos += 1
        elif data[pos] == 125:
            return result
        else:
            raise ValueError("malformed JSON object")


def _object_selective_raw(data: Any, wanted: set[str], presence_only: set[str] = frozenset()) -> dict[str, Any]:
    pos = _ws(data, 0)
    if data[pos] != 123:
        raise ValueError("expected JSON object")
    pos += 1
    result: dict[str, Any] = {}
    while True:
        pos = _ws(data, pos)
        if data[pos] == 125:
            return result
        key_end = _string_end(data, pos)
        key = json.loads(bytes(data[pos:key_end]).decode("utf-8"))
        pos = _ws(data, key_end)
        if data[pos] != 58:
            raise ValueError("expected colon in JSON object")
        start = _ws(data, pos + 1)
        end = _value_end(data, start)
        if key in wanted:
            result[str(key)] = json.loads(bytes(data[start:end]).decode("utf-8"))
        elif key in presence_only:
            result[str(key)] = not bytes(data[start:end]).strip().startswith(b"null")
        pos = _ws(data, end)
        if data[pos] == 44:
            pos += 1
        elif data[pos] == 125:
            return result
        else:
            raise ValueError("malformed JSON object")


class SelectiveTestJSON:
    """Indexes test rows by image_path without decoding any row labels or Mask/Type."""

    def __init__(self, path: Path, expected_sha256: str):
        self.path = Path(path)
        self.actual_sha256 = sha256_file(self.path)
        if self.actual_sha256 != expected_sha256:
            raise RuntimeError(f"Source JSON hash mismatch: {self.path.name}")
        self._file = self.path.open("rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.rows: dict[str, tuple[int, int]] = {}
        self.meta = {"normal_class": "OK", "prefix": ""}
        self._index()

    def _index(self) -> None:
        data = self._map
        pos = 3 if data[:3] == b"\xef\xbb\xbf" else 0
        pos = _ws(data, pos)
        if data[pos] != 123:
            raise ValueError("Real-IAD source root must be a JSON object")
        pos += 1
        saw_test = False
        while True:
            pos = _ws(data, pos)
            if data[pos] == 125:
                break
            key_end = _string_end(data, pos)
            key = json.loads(bytes(data[pos:key_end]).decode("utf-8"))
            pos = _ws(data, key_end)
            if data[pos] != 58:
                raise ValueError("malformed Real-IAD root object")
            value_start = _ws(data, pos + 1)
            value_end = _value_end(data, value_start)
            if key == "meta":
                meta = _object_selected(data, value_start, {"normal_class", "prefix"})
                self.meta["normal_class"] = str(meta.get("normal_class") or "OK")
                self.meta["prefix"] = str(meta.get("prefix") or "").strip("/\\")
            elif key == "test":
                self._index_test_array(value_start, value_end)
                saw_test = True
            pos = _ws(data, value_end)
            if data[pos] == 44:
                pos += 1
            elif data[pos] == 125:
                break
            else:
                raise ValueError("malformed Real-IAD root delimiter")
        if not saw_test:
            raise RuntimeError("Real-IAD source does not contain a test array")

    def _index_test_array(self, start: int, end: int) -> None:
        data = self._map
        pos = _ws(data, start)
        if data[pos] != 91:
            raise ValueError("Real-IAD test split must be an array")
        pos += 1
        while True:
            pos = _ws(data, pos)
            if pos >= end or data[pos] == 93:
                break
            row_start = pos
            row_end = _value_end(data, row_start)
            if data[_ws(data, row_start)] != 123:
                raise ValueError("Real-IAD test row must be an object")
            row = _object_selected(data, row_start, {"image_path"})
            relative = normalize_relative(str(row.get("image_path") or ""))
            if not relative or relative in self.rows:
                raise RuntimeError("Missing or duplicated Real-IAD test image_path")
            self.rows[relative] = (row_start, row_end)
            pos = _ws(data, row_end)
            if data[pos] == 44:
                pos += 1
            elif data[pos] == 93:
                break
            else:
                raise ValueError("malformed Real-IAD test array delimiter")

    def field(self, relative_path: str, name: str) -> Any:
        relative = normalize_relative(relative_path)
        if relative not in self.rows:
            raise KeyError("registered identity is absent from the test source")
        start, _ = self.rows[relative]
        value = _object_selected(self._map, start, {name})
        return value.get(name)

    def close(self) -> None:
        self._map.close()
        self._file.close()


def scan_legacy_feedback(path: Path) -> tuple[list[dict[str, Any]], list[int], str]:
    """Decode only state hashes, identities, group indices, and trigger presence."""
    actual_sha = sha256_file(path)
    rows: list[dict[str, Any]] = []
    triggers: list[int] = []
    wanted = {"event_id", "group_index", "normal_memory_sha_before", "normal_memory_sha_after",
              "native_state_sha_before", "native_state_sha_after"}
    with Path(path).open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = _object_selective_raw(line, wanted, {"b3_recalibration"})
            if "group_index" not in row or "event_id" not in row:
                raise RuntimeError("R1 feedback receipt lacks identity/time fields")
            if row.get("b3_recalibration"):
                triggers.append(int(row["group_index"]))
            row.pop("b3_recalibration", None)
            rows.append(row)
    return rows, triggers, actual_sha


class GPUProfiler:
    def __init__(self, torch: Any, ceiling: float = MAX_GPU_SECONDS):
        self.torch = torch
        self.ceiling = float(ceiling)
        self.seconds = 0.0
        self.calls: dict[str, float] = {}

    def _sync(self) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def run(self, name: str, function, *args, **kwargs):
        if self.seconds >= self.ceiling:
            raise RuntimeError("Authorized four-hour GPU ceiling reached")
        self._sync()
        started = time.perf_counter()
        result = function(*args, **kwargs)
        self._sync()
        elapsed = time.perf_counter() - started
        self.seconds += elapsed
        self.calls[name] = self.calls.get(name, 0.0) + elapsed
        if self.seconds > self.ceiling:
            raise RuntimeError("Authorized four-hour GPU ceiling exceeded")
        return result


def numeric_native_digest(codebook: Any) -> str:
    digest = hashlib.sha256()
    digest.update(str(codebook.size()).encode("ascii"))
    for name in ("protos", "beta", "radius", "kappa", "count", "last_step"):
        value = getattr(codebook, name)[:codebook.size()].detach().to("cpu").contiguous()
        digest.update(name.encode("ascii") + b"\0")
        digest.update(str(tuple(value.shape)).encode("ascii") + b"\0")
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def candidate_templates(c0: Mapping[str, Any]) -> tuple[CandidateTemplate, ...]:
    return tuple(CandidateTemplate(
        patch_id=int(patch_id), feature=tuple(map(float, feature)),
        native_gate_passed=True, beta_abs=0.0, radius=0.10, kappa=1.0,
        d_n=float(d_n)) for patch_id, feature, d_n in
        zip(c0["top_ids"], c0["top_features"], c0["top_d_n"]))


def outcome_name(label: int, score: float, theta0: float) -> str:
    pred = int(float(score) >= float(theta0))
    return {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}[(int(label), pred)]


def apply_fixed_subset(prepared: Sequence[CandidateTemplate], selected_ids: set[int]):
    return tuple(replace(candidate,
                         native_gate_passed=bool(candidate.native_gate_passed and
                                                 candidate.patch_id in selected_ids),
                         beta_abs=(candidate.beta_abs if candidate.patch_id in selected_ids else 0.0))
                 for candidate in prepared)


def safe_free_bytes(path: Path) -> int:
    return int(shutil.disk_usage(Path(path)).free)


def assert_space(path: Path) -> int:
    free = safe_free_bytes(path)
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"Cache volume has less than the frozen 130 GiB free-space reserve: {free}")
    return free


def save_snapshot(path: Path, *, torch: Any, product: str, group_index: int,
                  query_count: int, bank: Any, writer: Any, c1: Mapping[str, Any],
                  thresholds: Mapping[str, float], theta0: float, sigma0: float,
                  normal_sha: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"schema": "abmg.m1w2_r1.checkpoint.v1", "product": product,
                "group_index": int(group_index), "query_count": int(query_count),
                "bank": bank, "writer": writer, "c1_codebooks": dict(c1),
                "thresholds": dict(thresholds), "theta0": float(theta0),
                "sigma0": float(sigma0), "normal_state_sha256": normal_sha,
                "c1_state_sha256": {key: numeric_native_digest(value)
                                    for key, value in c1.items()}}, tmp)
    os.replace(tmp, path)


def restore_snapshot(path: Path, *, torch: Any, device: Any):
    """Load a checkpoint and move its tensor graph to the requested device."""
    payload = torch.load(Path(path), map_location="cpu")
    seen: set[int] = set()

    def move(value: Any):
        ident = id(value)
        if ident in seen:
            return value
        seen.add(ident)
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, dict):
            for key in list(value):
                value[key] = move(value[key])
            return value
        if isinstance(value, list):
            for index, item in enumerate(value):
                value[index] = move(item)
            return value
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        if hasattr(value, "__dict__"):
            for key, item in list(vars(value).items()):
                setattr(value, key, move(item))
        return value

    payload = move(payload)
    if payload["writer"].bank is not payload["bank"]:
        raise RuntimeError("C0 writer/bank object identity was not preserved in checkpoint")
    return payload


def encode_product_cache(*, product: str, role: Mapping[str, Any], impl: Any,
                         backbone: Any, torch: Any, cfg: Any, gpu: GPUProfiler,
                         product_dir: Path, output_root: Path):
    cache_dir = product_dir / "feature_cache"
    cache_dir.mkdir(parents=True, exist_ok=False)
    support_cache = gpu.run("support_augmentation_encode", native.encode_support_cache,
                            impl, backbone, role["support"], cfg, torch)
    support_path = cache_dir / "support_augmentations.pt"
    torch.save(support_cache, support_path)
    support_rows = {str(row["image_path"]): {"image_sha256": native.sha256_file(Path(row["image_path"])),
                                               "relative_path": row["relative_path"]}
                    for row in role["support"]}

    c64_items = list(role["c64"])
    test_items = [view for group in role["stream_group_order"] for view in group["views"]]
    counts = {"support": len(role["support"]), "c64": len(c64_items), "test_views": len(test_items),
              "test_groups": len(role["stream_group_order"])}
    expected_views = 3790 if product == "porcelain_doll" else 3785
    expected_groups = 758 if product == "porcelain_doll" else 757
    if counts != {"support": 4, "c64": 64, "test_views": expected_views,
                  "test_groups": expected_groups}:
        raise RuntimeError(f"Frozen role count mismatch for {product}: {counts}")
    if counts["test_views"] != 5 * counts["test_groups"]:
        raise RuntimeError("Frozen test roles do not form five-view groups")
    assert_space(output_root)
    test_path = cache_dir / "test_features.npy"
    c64_path = cache_dir / "c64_features.npy"
    test_features = np.lib.format.open_memmap(test_path, mode="w+", dtype=np.float32,
                                               shape=(len(test_items), *FEATURE_SHAPE))
    c64_features = np.lib.format.open_memmap(c64_path, mode="w+", dtype=np.float32,
                                              shape=(len(c64_items), *FEATURE_SHAPE))
    view_identity: list[dict[str, Any]] = []
    c64_identity: list[dict[str, Any]] = []

    for index, item in enumerate(c64_items):
        image_path = Path(str(item["image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError("Registered C64 image is unavailable")
        encoded = gpu.run("c64_encode", native.encode_path, impl, backbone,
                          str(image_path), torch)
        feature = encoded["features"][0].numpy()
        if feature.shape != FEATURE_SHAPE or feature.dtype != np.float32:
            raise RuntimeError("C64 feature array differs from the verified R1 FP32 contract")
        c64_features[index] = feature
        c64_identity.append({"index": index, "event_id": item["event_id"],
                             "group_id": item["group_id"], "relative_path": item["relative_path"],
                             "image_sha256": encoded["image_sha256"],
                             "feature_sha256": encoded["feature_sha256"],
                             "width": int(encoded["image"].size[0]),
                             "height": int(encoded["image"].size[1])})
        if (index + 1) % 16 == 0:
            c64_features.flush()
            assert_space(output_root)
    c64_features.flush()

    for index, item in enumerate(test_items):
        image_path = Path(str(item["image_path"]))
        if not image_path.is_file():
            raise FileNotFoundError("Registered test image is unavailable")
        encoded = gpu.run("test_encode", native.encode_path, impl, backbone,
                          str(image_path), torch)
        feature = encoded["features"][0].numpy()
        if feature.shape != FEATURE_SHAPE or feature.dtype != np.float32:
            raise RuntimeError("Test feature array differs from the verified R1 FP32 contract")
        test_features[index] = feature
        view_identity.append({"index": index, "event_id": item["event_id"],
                              "group_id": item["group_id"], "camera_id": int(item["camera_id"]),
                              "relative_path": item["relative_path"],
                              "image_sha256": encoded["image_sha256"],
                              "feature_sha256": encoded["feature_sha256"],
                              "width": int(encoded["image"].size[0]),
                              "height": int(encoded["image"].size[1])})
        if (index + 1) % 32 == 0:
            test_features.flush()
            assert_space(output_root)
    test_features.flush()
    del test_features, c64_features
    cache_manifest = {
        "schema": "abmg.m1w2_r1.feature_cache.v1", "product": product,
        "storage": "local-only", "feature_shape": list(FEATURE_SHAPE),
        "feature_dtype": "float32", "backbone_output_dtype": "float32",
        "view_count": len(view_identity), "c64_count": len(c64_identity),
        "support_count": len(support_rows), "support_augmentation_count": 4,
        "support_image_hashes": support_rows,
        "test_identity": view_identity, "c64_identity": c64_identity,
        "files": {name: {"bytes": (cache_dir / name).stat().st_size,
                         "sha256": sha256_file(cache_dir / name)}
                  for name in ("support_augmentations.pt", "test_features.npy", "c64_features.npy")},
    }
    write_json(cache_dir / "cache_manifest.local-only.json", cache_manifest)
    assert_space(output_root)
    return cache_manifest


def _source_paths(args: argparse.Namespace, product: str):
    return args.source_json_root / f"{product}.json"


def load_frozen_inputs(args: argparse.Namespace, product: str):
    old_dir = args.r1_run_root / product
    role_path, tape_path = old_dir / "role_manifest.json", old_dir / "query_tape.json"
    role, tape = read_json(role_path), read_json(tape_path)
    receipt = read_json(args.r1_run_root / "input_freeze_receipt.json")
    row = next(x for x in receipt["products"] if x["product"] == product)
    if (sha256_file(role_path) != row["role_manifest_sha256"] or
            sha256_file(tape_path) != row["query_tape_sha256"]):
        raise RuntimeError("Frozen role manifest or query tape digest differs from the original freeze")
    if role.get("product") != product or tape.get("product") != product:
        raise RuntimeError("Frozen inputs are bound to the wrong product")
    groups = role["stream_group_order"]
    views = [view for group in groups for view in group["views"]]
    if any(len(group["views"]) != 5 or
           [int(x["camera_id"]) for x in group["views"]] != [1, 2, 3, 4, 5]
           for group in groups):
        raise RuntimeError("Frozen groups do not have ordered cameras C1-C5")
    by_event = {str(view["event_id"]): view for view in views}
    if len(by_event) != len(views):
        raise RuntimeError("Frozen test event identities are duplicated")
    queries = tape["queries"]
    query_events = [str(x["event_id"]) for x in queries]
    query_groups = [str(x["group_id"]) for x in queries]
    if len(query_events) != len(set(query_events)) or len(query_groups) != len(set(query_groups)):
        raise RuntimeError("Frozen query tape duplicates event or object group")
    for query in queries:
        view = by_event.get(str(query["event_id"]))
        if (view is None or view["group_id"] != query["group_id"] or
                int(view["camera_id"]) != int(query["camera_id"])):
            raise RuntimeError("Frozen query event does not join to the registered role manifest")
    ordered_group_index = {str(group["group_id"]): i for i, group in enumerate(groups)}
    if [ordered_group_index[x] for x in query_groups] != sorted(ordered_group_index[x] for x in query_groups):
        raise RuntimeError("Frozen query tape feedback order is not the registered stream order")
    if len(role["support"]) != 4 or len(role["c64"]) != 64:
        raise RuntimeError("Frozen Support/C64 roles differ from the authorized P0 contract")
    source_path = _source_paths(args, product)
    if not source_path.is_file():
        raise FileNotFoundError("Authorized Real-IAD source JSON is unavailable")
    for split in ("train", "test"):
        expected = role["json_sha256"][split]
        if sha256_file(source_path) != expected:
            raise RuntimeError(f"Real-IAD {split} source hash differs from the frozen role manifest")
    old_final_path = old_dir / "final_seal.json"
    old_final = read_json(old_final_path)
    if old_final.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("Legacy R1 product is not completely sealed")
    for name, key in (("sealed_predictions.jsonl", "prediction_file_sha256"),
                      ("group_seals.jsonl", "group_seal_file_sha256"),
                      ("private_feedback_receipts.jsonl", "feedback_file_sha256")):
        if sha256_file(old_dir / name) != old_final.get(key):
            raise RuntimeError(f"Legacy R1 sealed receipt hash mismatch: {product}/{name}")
    old_feedback, triggers, feedback_sha = scan_legacy_feedback(
        old_dir / "private_feedback_receipts.jsonl")
    if feedback_sha != OLD_TRIGGER_FILE_SHA[product]:
        raise RuntimeError("Legacy feedback source differs from the pre-frozen trigger calendar")
    if len(triggers) != (113 if product == "porcelain_doll" else 111):
        raise RuntimeError("Legacy C64 recalibration trigger count changed")
    old_initial = read_json(old_dir / "initial_state.json")
    old_preds = read_jsonl(old_dir / "sealed_predictions.jsonl")
    old_pred_map = {(str(x["branch"]), str(x["event_id"])): x for x in old_preds}
    if len(old_pred_map) != len(old_preds):
        raise RuntimeError("Legacy sealed prediction identities are duplicated")
    old_feature_map = {}
    for entry in read_jsonl(old_dir / "feature_manifest.jsonl"):
        if entry.get("role") in {"TEST", "C64"}:
            old_feature_map[str(entry["event_id"])] = entry
    return {"role": role, "tape": tape, "groups": groups, "views": views,
            "by_event": by_event, "query_by_group": {str(q["group_id"]): q for q in queries},
            "query_by_event": {str(q["event_id"]): q for q in queries},
            "group_index": ordered_group_index, "old_initial": old_initial,
            "old_feedback": {str(x["event_id"]): x for x in old_feedback},
            "trigger_groups": set(triggers), "old_preds": old_pred_map,
            "old_features": old_feature_map, "source_json": source_path,
            "role_sha256": sha256_file(role_path), "tape_sha256": sha256_file(tape_path),
            "source_train_sha256": role["json_sha256"]["train"],
            "source_test_sha256": role["json_sha256"]["test"],
            "old_final_sha256": sha256_file(old_final_path),
            "old_feedback_sha256": feedback_sha}


def _model_tensor(feature: np.ndarray, torch: Any, device: Any):
    return torch.from_numpy(np.ascontiguousarray(feature, dtype=np.float32)).to(device)


def _score_corrected(c0: Mapping[str, Any], delta: np.ndarray) -> tuple[float, int]:
    values = np.asarray(c0["base_map"], dtype=np.float32).copy()
    ids = np.asarray(c0["top_ids"], dtype=np.int64)
    values[ids] += np.asarray(delta, dtype=np.float32)
    winner = int(np.argmax(values))
    score = float(values[winner])
    if not math.isfinite(score):
        raise RuntimeError("Nonfinite full-map C1 corrected score")
    return score, winner


def _recalibrate(*, product: str, group_index: int, c64_features: np.ndarray,
                 c1: Mapping[str, Any], bank: Any, impl: Any, cfg: Any,
                 torch: Any, gpu: GPUProfiler, thresholds: dict[str, float]):
    scores = {arm: [] for arm in ARMS}
    for row in range(len(c64_features)):
        feature = _model_tensor(c64_features[row], torch, bank.device)
        c0 = gpu.run("c64_recalibration_score", native.score_c0,
                     impl, bank, [feature], cfg, torch)
        for arm in ARMS:
            delta = gpu.run("c64_recalibration_c1", native.native_c1_delta,
                            c1[arm], c0["top_features"], torch, bank.device)
            scores[arm].append(_score_corrected(c0, delta)[0])
    receipt = {"product": product, "group_index": int(group_index), "c64_count": len(c64_features),
               "quantile": 0.90, "method": "higher", "max_step": 0.01,
               "targets": {}, "thresholds_before": dict(thresholds), "thresholds_after": {},
               "c64_scores": {arm: values for arm, values in scores.items()}}
    for arm in ARMS:
        target = float(np.quantile(np.asarray(scores[arm], dtype=np.float64), .90, method="higher"))
        thresholds[arm] = float(np.clip(target, thresholds[arm] - 0.01, thresholds[arm] + 0.01))
        receipt["targets"][arm] = target
        receipt["thresholds_after"][arm] = thresholds[arm]
    return receipt


def _check_r1_initial(old: Mapping[str, Any], fixed_profile: Mapping[str, Any],
                      normal_sha: str, c1: Mapping[str, Any], initial_c64: Sequence[float],
                      theta0: float, sigma0: float) -> dict[str, Any]:
    old_codebook = old.get("native_c1_empty_state_sha256", {})
    old_scores = np.asarray(old.get("initial_c64_scores", []), dtype=np.float64)
    new_scores = np.asarray(initial_c64, dtype=np.float64)
    errors = {
        "fixed_support_bank_sha_equal": fixed_profile["sha256"] == old.get("fixed_support_bank_sha256"),
        "normal_initial_sha_equal": normal_sha == old.get("normal_state_sha256"),
        "c1_empty_sha_equal_B0": numeric_native_digest(c1["B0"]) == old_codebook.get("B0"),
        "c1_empty_sha_equal_B1": numeric_native_digest(c1["B1"]) == old_codebook.get("B1"),
        "initial_c64_count_equal": len(old_scores) == len(new_scores),
        "theta0_abs_error": abs(float(theta0) - float(old.get("theta0", float("nan")))),
        "sigma0_abs_error": abs(float(sigma0) - float(old.get("sigma0", float("nan")))),
        "initial_c64_max_abs_error": (float(np.max(np.abs(old_scores - new_scores)))
                                      if len(old_scores) == len(new_scores) and len(old_scores) else float("inf")),
    }
    errors["pass"] = bool(
        errors["fixed_support_bank_sha_equal"] and errors["normal_initial_sha_equal"] and
        errors["c1_empty_sha_equal_B0"] and errors["c1_empty_sha_equal_B1"] and
        errors["initial_c64_count_equal"] and errors["theta0_abs_error"] <= 1e-4 and
        errors["sigma0_abs_error"] <= 1e-4 and errors["initial_c64_max_abs_error"] <= 1e-4)
    return errors


def _log_feature_row(identity: Mapping[str, Any], product: str, role: str):
    return {"product": product, "role": role, **dict(identity)}


def run_product(*, product: str, inputs: Mapping[str, Any], args: argparse.Namespace,
                impl: Any, tmra: Any, v02_memory: Any, backbone: Any,
                torch: Any, model_receipt: Mapping[str, Any], gpu: GPUProfiler,
                run_dir: Path) -> dict[str, Any]:
    product_dir = run_dir / product
    product_dir.mkdir(parents=True, exist_ok=False)
    role, groups = inputs["role"], inputs["groups"]
    cfg = native.native_p0_config()
    feature_manifest = encode_product_cache(
        product=product, role=role, impl=impl, backbone=backbone, torch=torch,
        cfg=cfg, gpu=gpu, product_dir=product_dir, output_root=run_dir)
    cdir = product_dir / "feature_cache"
    support_cache = torch.load(cdir / "support_augmentations.pt", map_location="cpu")
    bank, writer, fixed_profile = gpu.run(
        "support_bank_build", native.build_native_bank, impl, v02_memory,
        role["support"], support_cache, cfg, torch)
    c1, c1cfg = {}, {}
    for arm in ARMS:
        c1[arm], c1cfg[arm] = native.make_native_codebook(impl, bank, torch)
    if bank.corr_cfg.enabled or bank.use_defect_bank:
        raise RuntimeError("C0 normal bank must remain separate from signed C1 correction banks")
    normal_initial_sha = native.normal_state_digest(bank, tmra)

    test_features = np.load(cdir / "test_features.npy", mmap_mode="r")
    c64_features = np.load(cdir / "c64_features.npy", mmap_mode="r")
    test_identity = feature_manifest["test_identity"]
    c64_identity = feature_manifest["c64_identity"]
    test_row = {str(x["event_id"]): i for i, x in enumerate(test_identity)}
    c64_row = {str(x["event_id"]): i for i, x in enumerate(c64_identity)}
    if len(test_row) != len(test_identity) or len(c64_row) != len(c64_identity):
        raise RuntimeError("Feature cache identity map contains duplicates")

    c64_initial = []
    c64_initial_records = []
    for index in range(len(c64_features)):
        feature = _model_tensor(c64_features[index], torch, bank.device)
        c0 = gpu.run("c64_initial_score", native.score_c0, impl, bank, [feature], cfg, torch)
        c64_initial.append(float(c0["score"]))
        c64_initial_records.append({"index": index, "event_id": c64_identity[index]["event_id"],
                                    "score": float(c0["score"]),
                                    "top32_ids_sha256": hashlib.sha256(
                                        np.asarray(c0["top_ids"], dtype=np.int64).tobytes()).hexdigest()})
    c64_feature_hash_matches = sum(
        int(bool(inputs["old_features"].get(str(row["event_id"])) and
                 inputs["old_features"][str(row["event_id"])].get("feature_sha256") == row["feature_sha256"]))
        for row in c64_identity)
    theta0 = float(np.quantile(np.asarray(c64_initial, dtype=np.float64), .90, method="higher"))
    sigma0 = max(float(np.std(np.asarray(c64_initial, dtype=np.float64), ddof=1)), .02)
    thresholds = {arm: theta0 for arm in ARMS}
    initial_checks = _check_r1_initial(inputs["old_initial"], fixed_profile,
                                       normal_initial_sha, c1, c64_initial, theta0, sigma0)
    write_json(product_dir / "initial_state.local-only.json", {
        "product": product, "fixed_support_bank": fixed_profile,
        "normal_initial_sha256": normal_initial_sha,
        "c1_empty_state_sha256": {arm: numeric_native_digest(c1[arm]) for arm in ARMS},
        "initial_c64_scores": c64_initial, "initial_c64_records": c64_initial_records,
        "theta0": theta0, "sigma0": sigma0, "thresholds": thresholds,
        "historical_initial_checks": initial_checks,
    })

    n_views = len(test_identity)
    base_maps = np.lib.format.open_memmap(cdir / "base_maps.npy", mode="w+",
                                          dtype=np.float32, shape=(n_views, 784))
    top_features = np.lib.format.open_memmap(cdir / "top32_features.npy", mode="w+",
                                             dtype=np.float32, shape=(n_views, 32, 4096))
    top_ids = np.lib.format.open_memmap(cdir / "top32_patch_ids.npy", mode="w+",
                                        dtype=np.uint16, shape=(n_views, 32))
    top_d_n = np.lib.format.open_memmap(cdir / "top32_d_n.npy", mode="w+",
                                        dtype=np.float32, shape=(n_views, 32))
    c1_delta_cache = np.lib.format.open_memmap(cdir / "c1_deltas.npy", mode="w+",
                                               dtype=np.float32, shape=(n_views, len(ARMS), 32))
    outside_max = np.lib.format.open_memmap(cdir / "base_outside_top32_max.npy", mode="w+",
                                            dtype=np.float32, shape=(n_views,))
    outside_id = np.lib.format.open_memmap(cdir / "base_outside_top32_patch.npy", mode="w+",
                                           dtype=np.uint16, shape=(n_views,))
    c0_scores: dict[int, float] = {}
    # Histories are captured before prediction records are sealed. No label field is opened here.
    prediction_path = product_dir / "sealed_predictions.jsonl"
    group_seal_path = product_dir / "group_seals.jsonl"
    query_path = product_dir / "query_disclosures.local-only.jsonl"
    mask_path = product_dir / "queried_masks.local-only.jsonl"
    feedback_path = product_dir / "feedback_updates.local-only.jsonl"
    recal_path = product_dir / "c64_recalibration.local-only.jsonl"
    snapshots: list[dict[str, Any]] = []
    initial_normal_digest = normal_initial_sha
    save_start = time.perf_counter()
    save_snapshot(product_dir / "checkpoints" / "checkpoint_q000_initial.pt",
                  torch=torch, product=product, group_index=-1, query_count=0,
                  bank=bank, writer=writer, c1=c1, thresholds=thresholds,
                  theta0=theta0, sigma0=sigma0, normal_sha=initial_normal_digest)
    snapshots.append({"group_index": -1, "query_count": 0,
                      "path": "checkpoints/checkpoint_q000_initial.pt",
                      "sha256": sha256_file(product_dir / "checkpoints" / "checkpoint_q000_initial.pt"),
                      "normal_state_sha256": normal_initial_sha,
                      "c1_state_sha256": {arm: numeric_native_digest(c1[arm]) for arm in ARMS}})
    gpu.calls["checkpoint_io_synchronized_wall"] = gpu.calls.get("checkpoint_io_synchronized_wall", 0.0) + (time.perf_counter() - save_start)

    # The scanner exposes only image_path and approved metadata before the stream.
    source_index = SelectiveTestJSON(inputs["source_json"], inputs["source_test_sha256"])
    if len(source_index.rows) != len(test_identity):
        source_index.close()
        raise RuntimeError("Label-blind source identity index count differs from frozen test roles")
    expected_paths = {normalize_relative(str(x["relative_path"])) for x in inputs["views"]}
    if set(source_index.rows) != expected_paths:
        source_index.close()
        raise RuntimeError("Test source image_path identities differ from the frozen role manifest")

    feedback_old = inputs["old_feedback"]
    old_state_checks = {"normal_before": 0, "normal_after": 0,
                        "B0_before": 0, "B0_after": 0, "B1_before": 0, "B1_after": 0,
                        "mismatch_count": 0, "mismatches": []}
    feature_match_count = 0
    prediction_compare = {arm: {"n": 0, "max_score_abs_error": 0.0,
                                "max_threshold_abs_error": 0.0,
                                "top32_order_sha_matches": 0,
                                "feature_hash_matches": 0}
                          for arm in ("B0", "B1")}
    query_by_group = inputs["query_by_group"]
    masks_stats = {"queried_positive": 0, "mask_valid": 0, "mask_missing": 0,
                   "mask_invalid": 0, "fallback_events": 0}
    trigger_rows = []
    mechanism_rows = []
    group_state_signatures: dict[str, str] = {}
    state_signature = canonical_sha256({"normal": normal_initial_sha,
                                        "c1": {arm: numeric_native_digest(c1[arm]) for arm in ARMS}})
    query_count = 0
    first_candidate_divergence = None
    first_state_divergence = None
    capacity_first = {arm: None for arm in ARMS}
    timings_start = gpu.seconds

    try:
        for group_index, group in enumerate(groups):
            group_id = str(group["group_id"])
            group_state_signatures[group_id] = state_signature
            views = group["views"]
            group_prediction_rows: list[dict[str, Any]] = []
            c0_by_event: dict[str, dict[str, Any]] = {}
            for item in views:
                event_id = str(item["event_id"])
                row_index = test_row[event_id]
                feature = _model_tensor(test_features[row_index], torch, bank.device)
                c0 = gpu.run("test_c0_score", native.score_c0, impl, bank, [feature], cfg, torch)
                c0_by_event[event_id] = c0
                base_maps[row_index] = c0["base_map"]
                top_features[row_index] = c0["top_features"]
                top_ids[row_index] = np.asarray(c0["top_ids"], dtype=np.uint16)
                top_d_n[row_index] = c0["top_d_n"]
                c0_scores[row_index] = float(c0["score"])
                outside = np.ones(784, dtype=bool)
                outside[np.asarray(c0["top_ids"], dtype=np.int64)] = False
                if outside.any():
                    out_scores = np.asarray(c0["base_map"], dtype=np.float32)[outside]
                    out_positions = np.flatnonzero(outside)
                    local = int(np.argmax(out_scores))
                    outside_max[row_index] = float(out_scores[local])
                    outside_id[row_index] = int(out_positions[local])
                else:
                    outside_max[row_index], outside_id[row_index] = -np.inf, 0

                for arm_index, arm in enumerate(ARMS):
                    delta = gpu.run("test_c1_score", native.native_c1_delta,
                                    c1[arm], c0["top_features"], torch, bank.device)
                    c1_delta_cache[row_index, arm_index] = delta
                    score, winner = _score_corrected(c0, delta)
                    common_threshold = float(thresholds["B0"])
                    row = {"product": product, "arm": arm, "event_id": event_id,
                           "group_id": group_id, "group_index": int(group_index),
                           "camera_id": int(item["camera_id"]), "cache_row": int(row_index),
                           "position": int(group_index * 5 + int(item["camera_id"]) - 1),
                           "c0_score": float(c0["score"]), "score": score,
                           "threshold": float(thresholds[arm]),
                           "common_b0_threshold": common_threshold,
                           "prediction": int(score >= float(thresholds[arm])),
                           "common_prediction": int(score >= common_threshold),
                           "winner_patch_id": int(winner),
                           "top32_ids_sha256": hashlib.sha256(
                               np.asarray(c0["top_ids"], dtype=np.int64).tobytes()).hexdigest(),
                           "feature_sha256": test_identity[row_index]["feature_sha256"],
                           "state_signature": state_signature}
                    group_prediction_rows.append(row)

                    if arm in prediction_compare:
                        old = inputs["old_preds"].get((arm, event_id))
                        if old is None:
                            prediction_compare[arm]["n"] += 0
                            prediction_compare[arm]["missing"] = prediction_compare[arm].get("missing", 0) + 1
                        else:
                            stats = prediction_compare[arm]
                            stats["n"] += 1
                            stats["max_score_abs_error"] = max(
                                stats["max_score_abs_error"], abs(float(old["score"]) - score))
                            stats["max_threshold_abs_error"] = max(
                                stats["max_threshold_abs_error"], abs(float(old["threshold"]) - float(thresholds[arm])))
                            stats["top32_order_sha_matches"] += int(
                                str(old.get("top32_patch_ids_sha256")) == row["top32_ids_sha256"])
                            previous_feature = inputs["old_features"].get(event_id)
                            match = bool(previous_feature and previous_feature.get("feature_sha256") == row["feature_sha256"])
                            stats["feature_hash_matches"] += int(match)
                            feature_match_count += int(match)

            # Durable all-arm prediction rows and group seal precede any feedback read.
            for row in group_prediction_rows:
                append_jsonl(prediction_path, row)
            group_payload_sha = hashlib.sha256(canonical_bytes(group_prediction_rows)).hexdigest()
            group_seal = {"product": product, "group_id": group_id,
                          "group_index": int(group_index), "view_count": len(views),
                          "arm_count": len(ARMS), "prediction_rows_sha256": group_payload_sha,
                          "status": "SEALED_BEFORE_FEEDBACK"}
            group_seal["group_seal_sha256"] = canonical_sha256(group_seal)
            append_jsonl(group_seal_path, group_seal)
            base_maps.flush(); top_features.flush(); top_ids.flush(); top_d_n.flush()
            c1_delta_cache.flush(); outside_max.flush(); outside_id.flush()

            query = query_by_group.get(group_id)
            if query is not None:
                event_id = str(query["event_id"])
                identity = inputs["by_event"][event_id]
                if identity["group_id"] != group_seal["group_id"]:
                    raise RuntimeError("Query event is outside the just-sealed object group")
                relative = normalize_relative(str(identity["relative_path"]))
                label_value = source_index.field(relative, "anomaly_class")
                if not isinstance(label_value, str) or not label_value:
                    raise RuntimeError("Authorized queried Binary source is missing anomaly_class")
                label = 0 if label_value == source_index.meta["normal_class"] else 1
                del label_value
                mask_coverage: dict[int, float] = {}
                audit = None
                mask_sha = None
                if label == 1:
                    masks_stats["queried_positive"] += 1
                    mask_relative = source_index.field(relative, "mask_path")
                    if mask_relative:
                        mask_relative = normalize_relative(str(mask_relative))
                        mask_file = args.image_root / source_index.meta["prefix"] / Path(mask_relative)
                    else:
                        mask_file = None
                    c0_query = c0_by_event[event_id]
                    idx = test_row[event_id]
                    dims = (int(test_identity[idx]["width"]), int(test_identity[idx]["height"]))
                    audit = audit_mask_file(mask_file, image_size=dims)
                    if mask_file is not None and mask_file.is_file():
                        mask_sha = sha256_file(mask_file)
                    if audit.valid:
                        mask_coverage = {i: float(v) for i, v in enumerate(audit.grid_coverage)}
                        masks_stats["mask_valid"] += 1
                    elif audit.status == "MISSING":
                        masks_stats["mask_missing"] += 1
                    else:
                        masks_stats["mask_invalid"] += 1
                valid_mask = bool(label == 1 and audit is not None and audit.valid)
                if label == 1 and not valid_mask:
                    masks_stats["fallback_events"] += 1
                disclosure = {"product": product, "event_id": event_id,
                              "group_id": group_id, "group_index": int(group_index),
                              "camera_id": int(identity["camera_id"]), "binary_label": int(label),
                              "group_seal_sha256": group_seal["group_seal_sha256"],
                              "feedback_revealed_after_seal": True,
                              "mask_read": bool(label == 1),
                              "mask_status": audit.status if audit else "NOT_REQUESTED",
                              "mask_sha256": mask_sha,
                              "mask_positive_grid_patches": sum(v > 0 for v in mask_coverage.values()),
                              "mask_grid_coverage_sum": float(sum(mask_coverage.values()))}
                append_jsonl(query_path, disclosure)
                append_jsonl(mask_path, {"product": product, "event_id": event_id,
                                         "group_id": group_id,
                                         "status": audit.status if audit else "NOT_REQUESTED",
                                         "coverage": ([float(mask_coverage.get(i, 0.0)) for i in range(784)]
                                                      if valid_mask else None)})

                c0 = c0_by_event[event_id]
                templates = candidate_templates(c0)
                outcome = outcome_name(label, float(c0["score"]), theta0)
                if valid_mask:
                    mask_grid_ids = {int(pid) for pid, coverage in mask_coverage.items() if coverage > 0.0}
                else:
                    mask_grid_ids = set()
                full_prepared = prepare_native_candidates(
                    candidates=templates, label=label, outcome=outcome,
                    c0_score=float(c0["score"]), threshold=theta0, allowed_patch_ids=None)
                admitted = [candidate for candidate in full_prepared if candidate.native_gate_passed]
                e_ids = [int(candidate.patch_id) for candidate in admitted]
                if label == 1 and valid_mask:
                    m_ids = [patch_id for patch_id in e_ids if patch_id in mask_grid_ids]
                    m_count = len(m_ids)
                    h_ids = e_ids[:m_count]
                    bmask_prepared = apply_fixed_subset(full_prepared, set(m_ids))
                    bcount_prepared = apply_fixed_subset(full_prepared, set(h_ids))
                    b1_prepared = prepare_native_candidates(
                        candidates=templates, label=label, outcome=outcome,
                        c0_score=float(c0["score"]), threshold=theta0,
                        allowed_patch_ids=mask_grid_ids)
                    b1_ids = [int(x.patch_id) for x in b1_prepared if x.native_gate_passed]
                elif label == 1:
                    # Inherited R1 fallback: no valid Mask positions, so all arms use Binary-only E.
                    m_ids, h_ids, b1_ids = list(e_ids), list(e_ids), list(e_ids)
                    m_count = len(e_ids)
                    bmask_prepared = full_prepared
                    bcount_prepared = full_prepared
                    b1_prepared = full_prepared
                else:
                    m_ids, h_ids, b1_ids = [], [], []
                    m_count = 0
                    bmask_prepared = bcount_prepared = b1_prepared = full_prepared

                write_inputs = {"B0": full_prepared, "B1": b1_prepared,
                                "B-count-fixed": bcount_prepared,
                                "B-mask-fixed": bmask_prepared}
                set_jaccard = (len(set(m_ids) & set(h_ids)) / len(set(m_ids) | set(h_ids))
                               if set(m_ids) | set(h_ids) else 1.0)
                beta_sums = {}
                for arm in ARMS:
                    prepared = write_inputs[arm]
                    selected = [x for x in prepared if x.native_gate_passed]
                    beta_sums[arm] = {"before_minimum_gate_count": len(selected),
                                      "beta_abs_sum_before_minimum_gate": float(sum(x.beta_abs for x in selected)),
                                      "beta_abs_min": min((float(x.beta_abs) for x in selected), default=None),
                                      "beta_abs_max": max((float(x.beta_abs) for x in selected), default=None),
                                      "minimum_gate_pass_count": sum(
                                          abs(float(x.beta_abs)) >= float(c1cfg[arm].beta_min - 1e-5)
                                          for x in selected)}
                state_before = {"normal": native.normal_state_digest(bank, tmra),
                                "c1": {arm: numeric_native_digest(c1[arm]) for arm in ARMS}}
                updates = {}
                position = int(group_index * 5 + int(identity["camera_id"]) - 1)
                for arm in ARMS:
                    updates[arm] = gpu.run(
                        f"{arm}_c1_update", native.native_c1_update, c1[arm], write_inputs[arm],
                        label=label, outcome=outcome, position=position, torch=torch, device=bank.device)
                normal_write = {"action": "verified_defect_no_normal_write"} if label == 1 else None
                if label == 0:
                    qrow = test_row[event_id]
                    normal_features = [torch.from_numpy(np.array(test_features[qrow],
                                                                  dtype=np.float32, copy=True))]
                    normal_write = gpu.run(
                        "shared_c0_normal_update", native.greedy_normal_update,
                        impl, writer, normal_features, c0, position=position,
                        theta=theta0, sigma=sigma0, torch=torch)
                state_after = {"normal": native.normal_state_digest(bank, tmra),
                               "c1": {arm: numeric_native_digest(c1[arm]) for arm in ARMS}}
                if label == 1 and state_before["normal"] != state_after["normal"]:
                    raise RuntimeError("Queried defect changed the shared C0 normal memory")
                if state_before["normal"] == feedback_old.get(event_id, {}).get("normal_memory_sha_before"):
                    old_state_checks["normal_before"] += 1
                else:
                    old_state_checks["mismatch_count"] += 1
                    old_state_checks["mismatches"].append({"event_id": event_id, "field": "normal_before"})
                if state_after["normal"] == feedback_old.get(event_id, {}).get("normal_memory_sha_after"):
                    old_state_checks["normal_after"] += 1
                else:
                    old_state_checks["mismatch_count"] += 1
                    old_state_checks["mismatches"].append({"event_id": event_id, "field": "normal_after"})
                old_states_before = feedback_old.get(event_id, {}).get("native_state_sha_before", {})
                old_states_after = feedback_old.get(event_id, {}).get("native_state_sha_after", {})
                for arm in ("B0", "B1"):
                    key = f"{arm}_before"
                    if state_before["c1"][arm] == old_states_before.get(arm):
                        old_state_checks[key] += 1
                    else:
                        old_state_checks["mismatch_count"] += 1
                        old_state_checks["mismatches"].append({"event_id": event_id, "field": key})
                    key = f"{arm}_after"
                    if state_after["c1"][arm] == old_states_after.get(arm):
                        old_state_checks[key] += 1
                    else:
                        old_state_checks["mismatch_count"] += 1
                        old_state_checks["mismatches"].append({"event_id": event_id, "field": key})
                candidate_diverged = bool(label == 1 and valid_mask and set(m_ids) != set(h_ids))
                if candidate_diverged and first_candidate_divergence is None:
                    first_candidate_divergence = {"group_index": group_index,
                                                  "future_start_group_index": group_index + 1,
                                                  "mask_candidate_count": len(m_ids),
                                                  "count_candidate_count": len(h_ids)}
                if state_after["c1"]["B-mask-fixed"] != state_after["c1"]["B-count-fixed"] and first_state_divergence is None:
                    first_state_divergence = {"group_index": group_index,
                                              "future_start_group_index": group_index + 1}
                mech = {"group_index": int(group_index), "event_id": event_id,
                        "binary_label": int(label), "mask_status": audit.status if audit else "NOT_REQUESTED",
                        "mask_available": valid_mask,
                        "E_count": len(e_ids), "M_count": len(m_ids) if valid_mask else None,
                        "H_count": len(h_ids) if valid_mask else None,
                        "applied_positive_count": m_count if label == 1 else 0,
                        "mask_and_count_ids_differ": candidate_diverged,
                        "mask_count_intersection": len(set(m_ids) & set(h_ids)),
                        "mask_count_jaccard": float(set_jaccard) if valid_mask else None,
                        "E_ids": e_ids, "M_ids": m_ids if valid_mask else None,
                        "H_ids": h_ids if valid_mask else None,
                        "beta_summary": beta_sums, "native_update_stats": updates,
                        "normal_write": normal_write, "state_before": state_before,
                        "state_after": state_after, "position": position,
                        "outcome": outcome, "feature_cache_row": int(test_row[event_id]),
                        "candidate_features_cache": "../feature_cache/top32_features.npy",
                        "candidate_coefficients": {
                            arm: [{"patch_id": int(x.patch_id), "selected": bool(x.native_gate_passed),
                                   "beta_abs": float(x.beta_abs), "sign": (1 if label else -1)}
                                  for x in write_inputs[arm]] for arm in ARMS}}
                mechanism_rows.append(mech)
                append_jsonl(feedback_path, mech)
                query_count += 1
                if group_index in inputs["trigger_groups"]:
                    recal = _recalibrate(product=product, group_index=group_index,
                                         c64_features=c64_features, c1=c1, bank=bank,
                                         impl=impl, cfg=cfg, torch=torch, gpu=gpu,
                                         thresholds=thresholds)
                    trigger_rows.append(recal)
                    append_jsonl(recal_path, recal)
                for arm in ARMS:
                    if c1[arm].size() == native.CORRECTION_CAPACITY and capacity_first[arm] is None:
                        capacity_first[arm] = {"group_index": group_index, "event_id": event_id}
                normal_after = native.normal_state_digest(bank, tmra)
                state_signature = canonical_sha256({"normal": normal_after,
                                                    "c1": {arm: numeric_native_digest(c1[arm]) for arm in ARMS}})
                if query_count % 16 == 0:
                    snapshot_path = product_dir / "checkpoints" / f"checkpoint_q{query_count:03d}_g{group_index:04d}.pt"
                    started = time.perf_counter()
                    save_snapshot(snapshot_path, torch=torch, product=product,
                                  group_index=group_index, query_count=query_count,
                                  bank=bank, writer=writer, c1=c1, thresholds=thresholds,
                                  theta0=theta0, sigma0=sigma0, normal_sha=normal_after)
                    gpu._sync()
                    gpu.calls["checkpoint_io_synchronized_wall"] = gpu.calls.get("checkpoint_io_synchronized_wall", 0.0) + time.perf_counter() - started
                    snapshots.append({"group_index": group_index, "query_count": query_count,
                                      "path": str(snapshot_path.relative_to(product_dir)),
                                      "sha256": sha256_file(snapshot_path),
                                      "normal_state_sha256": normal_after,
                                      "c1_state_sha256": {arm: numeric_native_digest(c1[arm]) for arm in ARMS}})
                if group_index % 50 == 49 or group_index + 1 == len(groups):
                    write_json(product_dir / "progress.local-only.json", {
                        "product": product, "groups_sealed": group_index + 1,
                        "queries_disclosed": query_count, "gpu_seconds_upper_bound": gpu.seconds,
                        "free_bytes": safe_free_bytes(run_dir), "status": "RUNNING"})

        if query_count != len(inputs["query_by_event"]):
            raise RuntimeError("Online stream did not consume each frozen query exactly once")
        if len(trigger_rows) != len(inputs["trigger_groups"]):
            raise RuntimeError("Not every frozen R1 C64 trigger position was executed")
        if not snapshots or snapshots[-1]["query_count"] != query_count:
            group_index = len(groups) - 1
            snapshot_path = product_dir / "checkpoints" / f"checkpoint_q{query_count:03d}_final.pt"
            started = time.perf_counter()
            normal_after = native.normal_state_digest(bank, tmra)
            save_snapshot(snapshot_path, torch=torch, product=product,
                          group_index=group_index, query_count=query_count,
                          bank=bank, writer=writer, c1=c1, thresholds=thresholds,
                          theta0=theta0, sigma0=sigma0, normal_sha=normal_after)
            gpu._sync()
            gpu.calls["checkpoint_io_synchronized_wall"] = gpu.calls.get("checkpoint_io_synchronized_wall", 0.0) + time.perf_counter() - started
            snapshots.append({"group_index": group_index, "query_count": query_count,
                              "path": str(snapshot_path.relative_to(product_dir)),
                              "sha256": sha256_file(snapshot_path),
                              "normal_state_sha256": normal_after,
                              "c1_state_sha256": {arm: numeric_native_digest(c1[arm]) for arm in ARMS}})
        # Exact cache receipts are flushed before the complete product seal.
        base_maps.flush(); top_features.flush(); top_ids.flush(); top_d_n.flush()
        c1_delta_cache.flush(); outside_max.flush(); outside_id.flush()
        derived_names = ("base_maps.npy", "top32_features.npy", "top32_patch_ids.npy",
                         "top32_d_n.npy", "c1_deltas.npy", "base_outside_top32_max.npy",
                         "base_outside_top32_patch.npy")
        derived_manifest = {"schema": "abmg.m1w2_r1.derived_cache.v1", "product": product,
                            "storage": "local-only", "files": {
                                name: {"bytes": (cdir / name).stat().st_size,
                                       "sha256": sha256_file(cdir / name)}
                                for name in derived_names}}
        write_json(cdir / "derived_cache_manifest.local-only.json", derived_manifest)
        product_final = {"schema": "abmg.m1w2_r1.product_seal.v1", "product": product,
                         "status": "SEALED_COMPLETE", "group_count": len(groups),
                         "view_count": len(test_identity), "query_count": query_count,
                         "prediction_sha256": sha256_file(prediction_path),
                         "group_seal_sha256": sha256_file(group_seal_path),
                         "feedback_sha256": sha256_file(feedback_path),
                         "feature_cache_manifest_sha256": sha256_file(cdir / "cache_manifest.local-only.json"),
                         "derived_cache_manifest_sha256": sha256_file(cdir / "derived_cache_manifest.local-only.json"),
                         "normal_final_sha256": native.normal_state_digest(bank, tmra),
                         "c1_final_sha256": {arm: numeric_native_digest(c1[arm]) for arm in ARMS},
                         "query_disclosure_sha256": sha256_file(query_path),
                         "queried_mask_cache_sha256": sha256_file(mask_path),
                         "group_prediction_rows_contain_no_labels": True,
                         "type_fields_read": 0}
        product_final["seal_sha256"] = canonical_sha256(product_final)
        write_json(product_dir / "final_seal.local-only.json", product_final)
    except Exception as exc:
        try:
            write_json(product_dir / "failure.local-only.json", {
                "product": product, "status": "INTERRUPTED", "exception_type": type(exc).__name__,
                "exception": str(exc), "groups_prediction_rows": sum(1 for _ in prediction_path.open("rb")) if prediction_path.exists() else 0,
                "queries_disclosed": query_count, "gpu_seconds_upper_bound": gpu.seconds,
                "cache_preserved": True})
        finally:
            source_index.close()
        raise
    source_index.close()
    del base_maps, top_features, top_ids, top_d_n, c1_delta_cache, outside_max, outside_id
    del test_features, c64_features

    new_predictions = read_jsonl(prediction_path)
    old_ref_ok = True
    for arm in ("B0", "B1"):
        stat = prediction_compare[arm]
        expected = len(test_identity)
        stat["expected"] = expected
        stat["pass"] = bool(stat.get("n", 0) == expected and
                             stat.get("top32_order_sha_matches", 0) == expected and
                             stat.get("feature_hash_matches", 0) == expected and
                             stat.get("max_score_abs_error", float("inf")) <= 1e-4 and
                             stat.get("max_threshold_abs_error", float("inf")) <= 1e-4)
        old_ref_ok = old_ref_ok and stat["pass"]
    checks_complete = (old_state_checks["mismatch_count"] == 0 and old_ref_ok and
                       initial_checks["pass"] and
                       c64_feature_hash_matches == len(c64_identity) and
                       len(trigger_rows) == len(inputs["trigger_groups"]) and
                       query_count == len(inputs["old_feedback"]))
    classification = "R1 — VERIFIED_MATCHED_RECONSTRUCTION" if checks_complete else "R2 — NEW_MATCHED_DEVELOPMENT_RUN"
    r1_receipt = {
        "product": product, "classification": classification,
        "initial_state_checks": initial_checks,
        "historical_reference_prediction_checks": prediction_compare,
        "historical_feedback_state_checks": old_state_checks,
        "historical_feature_hash_match_count": feature_match_count,
        "historical_c64_feature_hash_matches": c64_feature_hash_matches,
        "historical_c64_feature_hash_expected": len(c64_identity),
        "frozen_trigger_count": len(inputs["trigger_groups"]),
        "executed_trigger_count": len(trigger_rows),
        "frozen_trigger_positions_sha256": hashlib.sha256(
            canonical_bytes(sorted(inputs["trigger_groups"]))).hexdigest(),
        "source_role_sha256": inputs["role_sha256"], "source_query_tape_sha256": inputs["tape_sha256"],
        "historical_final_seal_sha256": inputs["old_final_sha256"],
        "current_final_seal_sha256": sha256_file(product_dir / "final_seal.local-only.json"),
        "mask_access_stats": masks_stats,
        "candidate_divergence_first": first_candidate_divergence,
        "state_divergence_first": first_state_divergence,
        "capacity_first": capacity_first,
        "checkpoint_manifest": snapshots,
        "checkpoint_roundtrip_validation": "PENDING",
        "final_normal_state_sha256": product_final["normal_final_sha256"],
        "final_c1_state_sha256": product_final["c1_final_sha256"],
        "gpu_seconds_upper_bound_product": gpu.seconds - timings_start,
        "registered_feature_dtypes": {"backbone": "float16", "persisted_feature_maps": "float32",
                                      "support_bank": "float16"},
        "model": dict(model_receipt),
    }
    write_json(product_dir / "reconstruction_validation.local-only.json", r1_receipt)
    write_json(product_dir / "mechanism_receipts.local-only.json", {
        "product": product, "event_count": len(mechanism_rows), "events": mechanism_rows,
        "c64_recalibrations": trigger_rows, "checkpoint_manifest": snapshots,
        "writer_audit": writer.audit(), "c1_anchor_count": {arm: c1[arm].size() for arm in ARMS},
        "c1_positive_anchor_count": {arm: int((c1[arm].beta[:c1[arm].size()] > 0).sum().item()) for arm in ARMS},
        "c1_negative_anchor_count": {arm: int((c1[arm].beta[:c1[arm].size()] < 0).sum().item()) for arm in ARMS},
        "c1_update_counters": {arm: dict(c1[arm].counters) for arm in ARMS},
    })
    return {"product": product, "product_dir": str(product_dir),
            "classification": classification, "r1_validation": r1_receipt,
            "mechanism_rows": mechanism_rows,
            "prediction_path": str(prediction_path),
            "final_seal_path": str(product_dir / "final_seal.local-only.json"),
            "feature_manifest": feature_manifest,
            "final_thresholds": dict(thresholds),
            "trigger_count": len(trigger_rows), "query_count": query_count,
            "group_count": len(groups), "view_count": len(test_identity),
            "mask_stats": masks_stats,
            "first_candidate_divergence": first_candidate_divergence,
            "first_state_divergence": first_state_divergence,
            "capacity_first": capacity_first,
            "cache_dir": str(cdir)}


def _confusion(labels: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    tp = int(np.sum((labels == 1) & predicted))
    tn = int(np.sum((labels == 0) & ~predicted))
    fp = int(np.sum((labels == 0) & predicted))
    fn = int(np.sum((labels == 1) & ~predicted))
    positives, negatives = tp + fn, tn + fp
    fpr = fp / negatives if negatives else None
    fnr = fn / positives if positives else None
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "FPR": fpr, "FNR": fnr,
            "BER": (fpr + fnr) / 2 if fpr is not None and fnr is not None else None}


def _metric_row(labels: np.ndarray, scores: np.ndarray, thresholds: np.ndarray,
                view_scores: np.ndarray | None = None) -> dict[str, Any]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    pred = scores >= thresholds
    confusion = _confusion(labels, pred)
    positive_count = int(np.sum(labels == 1))
    negative_count = int(np.sum(labels == 0))
    result = {"object_groups": int(len(labels)), "positive_groups": positive_count,
              "negative_groups": negative_count,
              "AUROC": float(roc_auc_score(labels, scores)) if len(set(labels.tolist())) == 2 else None,
              "AP": float(average_precision_score(labels, scores)) if positive_count else None,
              **confusion}
    if view_scores is not None:
        neg_idx = labels == 0
        over = view_scores[neg_idx] >= thresholds[neg_idx, None]
        counts = over.sum(axis=1).astype(int) if len(over) else np.asarray([], dtype=int)
        total_views = int(np.sum(neg_idx) * 5)
        view_fp = int(over.sum()) if len(over) else 0
        result["negative_group_views_over_threshold_0_to_5"] = {
            str(i): int(np.sum(counts == i)) for i in range(6)}
        result["negative_view_FPR"] = view_fp / total_views if total_views else None
        result["negative_group_FPR"] = result["FPR"]
    return result


def _paired_change(labels: np.ndarray, base_pred: np.ndarray, new_pred: np.ndarray) -> dict[str, int]:
    base_correct, new_correct = base_pred == labels, new_pred == labels
    return {
        "repairs": int(np.sum(~base_correct & new_correct)),
        "harms": int(np.sum(base_correct & ~new_correct)),
        "net_correct_change": int(np.sum(new_correct) - np.sum(base_correct)),
        "FN_repaired": int(np.sum((labels == 1) & ~base_pred & new_pred)),
        "new_FN": int(np.sum((labels == 1) & base_pred & ~new_pred)),
        "FP_repaired": int(np.sum((labels == 0) & base_pred & ~new_pred)),
        "new_FP": int(np.sum((labels == 0) & ~base_pred & new_pred)),
        "negative_to_positive_flips": int(np.sum(~base_pred & new_pred)),
        "positive_to_negative_flips": int(np.sum(base_pred & ~new_pred)),
    }


def _block_bootstrap_delta(labels: np.ndarray, mask_scores: np.ndarray,
                           count_scores: np.ndarray, *, seed: int,
                           block_length: int = 25, replicates: int = 2000):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    n = len(labels)
    values = []
    for _ in range(replicates):
        indices = []
        while len(indices) < n:
            start = int(rng.integers(0, n))
            indices.extend((start + j) % n for j in range(block_length))
        ix = np.asarray(indices[:n], dtype=np.int64)
        y = labels[ix]
        if len(np.unique(y)) < 2:
            continue
        values.append(float(roc_auc_score(y, mask_scores[ix]) -
                            roc_auc_score(y, count_scores[ix])))
    if not values:
        return {"method": "paired circular moving-block bootstrap",
                "block_length_object_groups": block_length, "replicates_requested": replicates,
                "replicates_valid": 0, "ci95": None}
    return {"method": "paired circular moving-block bootstrap",
            "block_length_object_groups": block_length, "replicates_requested": replicates,
            "replicates_valid": len(values),
            "ci95": [float(np.quantile(values, .025)), float(np.quantile(values, .975))],
            "bootstrap_median": float(np.quantile(values, .5))}


def _macro_block_bootstrap_delta(inputs: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
                                 *, seed: int, block_length: int = 25,
                                 replicates: int = 2000):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    values = []
    products = tuple(inputs)
    for _ in range(replicates):
        product_deltas = []
        for product in products:
            labels, mask_scores, count_scores = inputs[product]
            n = len(labels)
            indices = []
            while len(indices) < n:
                start = int(rng.integers(0, n))
                indices.extend((start + j) % n for j in range(block_length))
            ix = np.asarray(indices[:n], dtype=np.int64)
            y = labels[ix]
            if len(np.unique(y)) < 2:
                break
            product_deltas.append(float(roc_auc_score(y, mask_scores[ix]) -
                                        roc_auc_score(y, count_scores[ix])))
        if len(product_deltas) == len(products):
            values.append(float(np.mean(product_deltas)))
    if not values:
        return {"method": "paired circular moving-block bootstrap; equal product macro",
                "block_length_object_groups": block_length, "replicates_requested": replicates,
                "replicates_valid": 0, "ci95": None}
    return {"method": "paired circular moving-block bootstrap; equal product macro",
            "block_length_object_groups": block_length, "replicates_requested": replicates,
            "replicates_valid": len(values),
            "ci95": [float(np.quantile(values, .025)), float(np.quantile(values, .975))],
            "bootstrap_median": float(np.quantile(values, .5))}


def _metrics_by_arm(rows: list[dict[str, Any]], labels_by_event: Mapping[str, int],
                    threshold_key: str):
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {arm: {} for arm in ARMS}
    for row in rows:
        grouped[row["arm"]].setdefault(str(row["group_id"]), []).append(row)
    groups_order: list[tuple[str, int, int, str]] = []
    group_rows: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        for group_id, views in grouped[arm].items():
            views.sort(key=lambda x: int(x["camera_id"]))
            event_labels = [int(labels_by_event[x["event_id"]]) for x in views]
            group_rows.setdefault(group_id, {})[arm] = {
                "score": max(float(x["score"]) for x in views),
                "threshold": float(views[0][threshold_key]),
                "view_scores": [float(x["score"]) for x in views],
                "label": int(max(event_labels)),
                "view_label_disagreement": int(len(set(event_labels)) > 1),
                "group_index": int(views[0]["group_index"]),
            }
    for group_id, by_arm in group_rows.items():
        first = by_arm[ARMS[0]]
        groups_order.append((group_id, first["group_index"], first["label"], ""))
        for arm in ARMS[1:]:
            if by_arm[arm]["label"] != first["label"]:
                raise RuntimeError("Arm group label projection differs")
    groups_order.sort(key=lambda x: x[1])
    output = {}
    arrays = {}
    for arm in ARMS:
        y = np.asarray([group_rows[group_id][arm]["label"] for group_id, *_ in groups_order], dtype=np.int64)
        scores = np.asarray([group_rows[group_id][arm]["score"] for group_id, *_ in groups_order], dtype=np.float64)
        thresholds = np.asarray([group_rows[group_id][arm]["threshold"] for group_id, *_ in groups_order], dtype=np.float64)
        views = np.asarray([group_rows[group_id][arm]["view_scores"] for group_id, *_ in groups_order], dtype=np.float64)
        arrays[arm] = {"labels": y, "scores": scores, "thresholds": thresholds,
                       "view_scores": views,
                       "pred": scores >= thresholds,
                       "group_ids": [group_id for group_id, *_ in groups_order],
                       "group_indices": np.asarray([index for _, index, *_ in groups_order], dtype=np.int64)}
        output[arm] = _metric_row(y, scores, thresholds, views)
    # Arm rows have same group labels/index, so retain object-order arrays once.
    return output, arrays, group_rows, groups_order


def evaluate_after_global_seal(*, product_runs: Sequence[Mapping[str, Any]],
                               args: argparse.Namespace, run_dir: Path):
    global_seal = read_json(run_dir / "global_seal.local-only.json")
    if global_seal.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("Evaluation labels are still sealed until every product has a final seal")
    product_results = {}
    private_group_cache = {}
    primary_bootstrap_inputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for result in product_runs:
        product = result["product"]
        run_product_dir = Path(result["product_dir"])
        inputs = result["_inputs"]
        source = SelectiveTestJSON(inputs["source_json"], inputs["source_test_sha256"])
        labels_by_event = {}
        for view in inputs["views"]:
            # This is the first point where unqueried Binary labels are decoded.
            value = source.field(view["relative_path"], "anomaly_class")
            if not isinstance(value, str) or not value:
                raise RuntimeError("Post-seal Binary evaluator projection is incomplete")
            labels_by_event[str(view["event_id"])] = int(value != source.meta["normal_class"])
            del value
        source.close()
        rows = read_jsonl(run_product_dir / "sealed_predictions.jsonl")
        if len(rows) != 4 * len(inputs["views"]):
            raise RuntimeError("Product sealed prediction count is incomplete")
        common, common_arrays, common_groups, order = _metrics_by_arm(
            rows, labels_by_event, "common_b0_threshold")
        independent, independent_arrays, independent_groups, _ = _metrics_by_arm(
            rows, labels_by_event, "threshold")
        paired = {"common_threshold": {}, "independent_calibration": {}}
        for regime, arrays in (("common_threshold", common_arrays),
                               ("independent_calibration", independent_arrays)):
            for arm in ARMS:
                if arm == "B0":
                    continue
                paired[regime][f"{arm}_vs_B0"] = _paired_change(
                    arrays[arm]["labels"], arrays["B0"]["pred"], arrays[arm]["pred"])
            paired[regime]["B-mask-fixed_vs_B-count-fixed"] = _paired_change(
                arrays["B-mask-fixed"]["labels"], arrays["B-count-fixed"]["pred"],
                arrays["B-mask-fixed"]["pred"])
        mask_auc = common["B-mask-fixed"]["AUROC"]
        count_auc = common["B-count-fixed"]["AUROC"]
        endpoint_delta = float(mask_auc - count_auc)
        primary_bootstrap_inputs[product] = (
            common_arrays["B-mask-fixed"]["labels"],
            common_arrays["B-mask-fixed"]["scores"],
            common_arrays["B-count-fixed"]["scores"])
        ci = _block_bootstrap_delta(common_arrays["B-mask-fixed"]["labels"],
                                    common_arrays["B-mask-fixed"]["scores"],
                                    common_arrays["B-count-fixed"]["scores"],
                                    seed=20261216 + (0 if product == PRODUCTS[0] else 1))
        # Stable joint-state intervals: the full-stream endpoint stays primary.
        state_signature_by_group = {str(row["group_id"]): str(row["state_signature"])
                                    for row in rows if row["arm"] == "B0"}
        state_intervals: list[dict[str, Any]] = []
        for group_id, g_index, _, _ in order:
            signature = state_signature_by_group[group_id]
            if not state_intervals or state_intervals[-1]["signature"] != signature:
                state_intervals.append({"signature": signature, "indices": []})
            state_intervals[-1]["indices"].append(int(g_index))
        interval_values = []
        idx_by_group = {group_id: i for i, (group_id, *_rest) in enumerate(order)}
        from sklearn.metrics import roc_auc_score
        for interval_number, interval in enumerate(state_intervals, 1):
            indices = interval["indices"]
            wanted_indices = set(indices)
            group_ids = [group_id for group_id, gidx, *_ in order if gidx in wanted_indices]
            ix = np.asarray([idx_by_group[group_id] for group_id in group_ids], dtype=np.int64)
            y = common_arrays["B0"]["labels"][ix]
            if len(ix) >= 2 and len(np.unique(y)) == 2:
                d = float(roc_auc_score(y, common_arrays["B-mask-fixed"]["scores"][ix]) -
                          roc_auc_score(y, common_arrays["B-count-fixed"]["scores"][ix]))
                interval_values.append({"group_count": len(ix), "positive_groups": int(y.sum()),
                                        "negative_groups": int(len(y) - y.sum()),
                                        "interval_number": interval_number,
                                        "start_group_index": int(indices[0]),
                                        "end_group_index": int(indices[-1]),
                                        "AUROC_delta": d})
        # Ten fixed contiguous blocks check the direction over stream time.
        time_blocks = []
        n = len(order)
        bounds = np.array_split(np.arange(n), 10)
        for number, ix in enumerate(bounds, 1):
            if len(ix) == 0:
                continue
            y = common_arrays["B0"]["labels"][ix]
            d = (float(roc_auc_score(y, common_arrays["B-mask-fixed"]["scores"][ix]) -
                      roc_auc_score(y, common_arrays["B-count-fixed"]["scores"][ix]))
                 if len(np.unique(y)) == 2 else None)
            time_blocks.append({"block": number, "group_start_index": int(ix[0]),
                                "group_end_index": int(ix[-1]),
                                "positive_groups": int(y.sum()), "negative_groups": int(len(y)-y.sum()),
                                "AUROC_delta": d})
        first = result.get("first_candidate_divergence")
        if first:
            start = int(first["future_start_group_index"])
            tail_ix = np.flatnonzero(common_arrays["B0"]["group_indices"] >= start)
            tail_y = common_arrays["B0"]["labels"][tail_ix]
            tail_delta = (float(roc_auc_score(tail_y, common_arrays["B-mask-fixed"]["scores"][tail_ix]) -
                                roc_auc_score(tail_y, common_arrays["B-count-fixed"]["scores"][tail_ix]))
                          if len(tail_ix) and len(np.unique(tail_y)) == 2 else None)
            future = {"start_group_index": start, "object_groups": int(len(tail_ix)),
                      "positive_groups": int(tail_y.sum()), "negative_groups": int(len(tail_y)-tail_y.sum()),
                      "AUROC_delta": tail_delta}
        else:
            future = {"start_group_index": None, "object_groups": 0,
                      "positive_groups": 0, "negative_groups": 0, "AUROC_delta": None}
        auxiliary_auc = {}
        for regime_name, table in (("common_threshold", common),
                                   ("independent_calibration", independent)):
            auxiliary_auc[regime_name] = {
                "B0_vs_B-count-fixed_count_minus_B0": float(
                    table["B-count-fixed"]["AUROC"] - table["B0"]["AUROC"]),
                "B-mask-fixed_vs_B1_mask_fixed_minus_B1": float(
                    table["B-mask-fixed"]["AUROC"] - table["B1"]["AUROC"]),
                "B0_vs_B1_B1_minus_B0": float(
                    table["B1"]["AUROC"] - table["B0"]["AUROC"]),
            }
        product_results[product] = {
            "common_threshold": common,
            "independent_calibration": independent,
            "paired_error_changes": paired,
            "auxiliary_AUROC_differences": auxiliary_auc,
            "primary_endpoint_common_threshold": {
                "mask_minus_count_AUROC": endpoint_delta,
                "paired_time_block_bootstrap_95ci": ci,
                "first_candidate_divergence_future_tail": future,
                "fixed_10_time_blocks": time_blocks,
                "joint_state_interval_ranking_diagnostic": {
                    "valid_intervals": len(interval_values),
                    "total_intervals": len(state_intervals),
                    "covered_groups": int(sum(x["group_count"] for x in interval_values)),
                    "intervals": interval_values,
                },
            },
            "group_label_disagreement_count": int(sum(
                value["B0"]["view_label_disagreement"] for value in common_groups.values())),
        }
        # Per-group labels/scores stay only in the private, ignored output.
        private_group_cache[product] = {
            "group_ids": [x[0] for x in order],
            "labels": common_arrays["B0"]["labels"].tolist(),
            "group_indices": common_arrays["B0"]["group_indices"].tolist(),
            "arms": {arm: {"scores": common_arrays[arm]["scores"].tolist(),
                           "common_thresholds": common_arrays[arm]["thresholds"].tolist(),
                           "independent_thresholds": independent_arrays[arm]["thresholds"].tolist()}
                     for arm in ARMS},
        }
        write_json(run_product_dir / "evaluation.local-only.json", product_results[product])
        write_json(run_product_dir / "per_group_evaluation.local-only.json", private_group_cache[product])
    macro = {}
    for regime in ("common_threshold", "independent_calibration"):
        macro[regime] = {}
        for arm in ARMS:
            macro[regime][arm] = {
                metric: float(np.mean([product_results[p][regime][arm][metric] for p in PRODUCTS]))
                for metric in ("AUROC", "AP", "BER", "FPR", "FNR")
                if all(product_results[p][regime][arm][metric] is not None for p in PRODUCTS)}
            for metric in ("TP", "TN", "FP", "FN"):
                macro[regime][arm][metric] = int(sum(product_results[p][regime][arm][metric] for p in PRODUCTS))
        deltas = [product_results[p]["primary_endpoint_common_threshold"]["mask_minus_count_AUROC"] for p in PRODUCTS]
        macro[regime]["B-mask-fixed_minus_B-count-fixed_AUROC_equal_product_macro"] = float(np.mean(deltas))
    macro["common_threshold"]["primary_endpoint_paired_time_block_bootstrap_95ci"] = \
        _macro_block_bootstrap_delta(primary_bootstrap_inputs, seed=20261216)
    results = {"schema": "abmg.m1w2_r1.evaluation.v1", "primary_endpoint":
               "equal-product macro of full-stream group AUROC(B-mask-fixed)-AUROC(B-count-fixed)",
               "products": product_results, "equal_product_macro": macro,
               "global_seal_sha256": sha256_file(run_dir / "global_seal.local-only.json"),
               "all_test_labels_used_after_global_seal": True, "type_fields_read": 0}
    write_json(run_dir / "evaluation_results.local-only.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r1-run-root", type=Path, required=True)
    parser.add_argument("--source-json-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True,
                        help="New local-only output directory; must not already exist")
    parser.add_argument("--run-id", default="20261216_01")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    expected_python = Path(r"D:\anaconda3\envs\torch\python.exe").resolve()
    if Path(sys.executable).resolve() != expected_python:
        raise RuntimeError(f"Experiment must use the authorized torch environment: {sys.executable}")
    args.r1_run_root = args.r1_run_root.resolve()
    args.source_json_root = args.source_json_root.resolve()
    args.image_root = args.image_root.resolve()
    args.vendor_root = args.vendor_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.output_root.exists():
        raise FileExistsError("Refusing to overwrite a prior local-only M1-W2-R1 run")
    args.output_root.parent.mkdir(parents=True, exist_ok=True)
    free_before = assert_space(args.output_root.parent)
    frozen = {product: load_frozen_inputs(args, product) for product in PRODUCTS}
    output_hash = hashlib.sha256(str(args.output_root).encode("utf-8")).hexdigest()
    args.output_root.mkdir(parents=True, exist_ok=False)
    write_json(args.output_root / "LOCAL_ONLY.txt.json", {
        "status": "LOCAL_ONLY_DO_NOT_UPLOAD", "output_route_sha256": output_hash,
        "run_id": args.run_id, "private_features_and_labels": True})

    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Authorized single-GPU CUDA device is unavailable")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090 Ti":
        raise RuntimeError("Unexpected CUDA device for this reconstruction")
    gpu = GPUProfiler(torch)
    # Read and verify the authorized pinned local source before loading DINOv2.
    native.VENDOR = args.vendor_root
    vendor_receipt = native.verify_pinned_vendor()
    model_artifacts = native.verify_model_artifacts()
    if model_artifacts["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA or model_artifacts["hub_source_tree_sha256"] != EXPECTED_HUB_TREE_SHA:
        raise RuntimeError("Frozen DINOv2 checkpoint/Hub identity changed")
    input_identity = {product: {
        "role_sha256": frozen[product]["role_sha256"],
        "query_tape_sha256": frozen[product]["tape_sha256"],
        "train_json_sha256": frozen[product]["source_train_sha256"],
        "test_json_sha256": frozen[product]["source_test_sha256"],
        "legacy_feedback_sha256": frozen[product]["old_feedback_sha256"],
        "trigger_positions": sorted(frozen[product]["trigger_groups"]),
        "trigger_count": len(frozen[product]["trigger_groups"]),
    } for product in PRODUCTS}
    write_json(args.output_root / "frozen_inputs.local-only.json", input_identity)
    run_manifest = {"schema": "abmg.m1w2_r1.run.v1", "run_id": args.run_id,
                    "status": "RUNNING", "products": list(PRODUCTS), "arms": list(ARMS),
                    "branch": "stage3-eg-famar-execution",
                    "feature_dtype": "float32", "native_support_bank_dtype": "float16",
                    "pre_model_free_bytes": free_before,
                    "resource_ceiling_gpu_seconds": MAX_GPU_SECONDS,
                    "prior_r1_gpu_seconds": 1253.26,
                    "project_family_cap_gpu_hours": 30,
                    "known_prior_plus_current_cap_hours": 0.3481 + 4.0,
                    "portfolio_600h_ledger_balance": "not recorded; not reset",
                    "vendor_receipt": vendor_receipt, "model_artifacts": model_artifacts,
                    "frozen_inputs_sha256": sha256_file(args.output_root / "frozen_inputs.local-only.json"),
                    "type_fields_read": 0}
    write_json(args.output_root / "run_manifest.local-only.json", run_manifest)
    model_start = time.perf_counter()
    torch.cuda.synchronize()
    impl, tmra, v02_memory, backbone = gpu.run("model_load", native.load_legacy_modules, torch)
    model_runtime = time.perf_counter() - model_start
    model_receipt = {**model_artifacts, "python": sys.executable,
                     "torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0),
                     "model_load_wall_seconds": model_runtime,
                     "precision": str(next(backbone.model.parameters()).dtype),
                     "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(0))}
    write_json(args.output_root / "model_runtime.local-only.json", model_receipt)

    product_runs = []
    try:
        for product in PRODUCTS:
            result = run_product(product=product, inputs=frozen[product], args=args,
                                 impl=impl, tmra=tmra, v02_memory=v02_memory,
                                 backbone=backbone, torch=torch,
                                 model_receipt=model_receipt, gpu=gpu,
                                 run_dir=args.output_root)
            result["_inputs"] = frozen[product]
            product_runs.append(result)
        # Seal both full prediction streams before opening any unqueried Binary label.
        global_payload = {"schema": "abmg.m1w2_r1.global_seal.v1", "status": "SEALED_COMPLETE",
                          "products": {row["product"]: {
                              "seal_sha256": sha256_file(Path(row["final_seal_path"])),
                              "prediction_sha256": sha256_file(Path(row["prediction_path"]))}
                              for row in product_runs},
                          "all_products_and_arms_sealed_before_evaluation_labels": True}
        global_payload["global_seal_sha256"] = canonical_sha256(global_payload)
        write_json(args.output_root / "global_seal.local-only.json", global_payload)
        evaluation = evaluate_after_global_seal(product_runs=product_runs, args=args,
                                                run_dir=args.output_root)
        classifications = {row["product"]: row["classification"] for row in product_runs}
        overall_classification = ("R1 — VERIFIED_MATCHED_RECONSTRUCTION"
                                  if all(x.startswith("R1") for x in classifications.values())
                                  else "R2 — NEW_MATCHED_DEVELOPMENT_RUN")
        identity_validation = {"overall_classification": overall_classification,
                               "products": {row["product"]: row["r1_validation"] for row in product_runs},
                               "test_label_access_started_after_global_seal": True,
                               "type_fields_read": 0}
        write_json(args.output_root / "reconstruction_validation.local-only.json", identity_validation)
        run_manifest.update({"status": "SEALED_COMPLETE", "experiment_identity": overall_classification,
                             "gpu_seconds_upper_bound": gpu.seconds,
                             "gpu_hours_upper_bound": gpu.seconds / 3600.0,
                             "gpu_timing_by_operation": gpu.calls,
                             "post_run_free_bytes": safe_free_bytes(args.output_root),
                             "product_count": len(product_runs), "view_count": sum(x["view_count"] for x in product_runs),
                             "group_count": sum(x["group_count"] for x in product_runs),
                             "query_count": sum(x["query_count"] for x in product_runs),
                             "mask_positive_count": sum(x["mask_stats"]["queried_positive"] for x in product_runs),
                             "evaluation_sha256": sha256_file(args.output_root / "evaluation_results.local-only.json"),
                             "global_seal_sha256": sha256_file(args.output_root / "global_seal.local-only.json"),
                             "type_fields_read": 0})
        write_json(args.output_root / "run_manifest.local-only.json", run_manifest)
        write_json(args.output_root / "progress.local-only.json", {
            "status": "SEALED_COMPLETE", "experiment_identity": overall_classification,
            "gpu_seconds_upper_bound": gpu.seconds, "queries": run_manifest["query_count"],
            "free_bytes": safe_free_bytes(args.output_root)})
        print(json.dumps({"status": "SEALED_COMPLETE", "classification": overall_classification,
                          "gpu_seconds_upper_bound": gpu.seconds,
                          "result_path": str(args.output_root / "evaluation_results.local-only.json"),
                          "free_bytes": safe_free_bytes(args.output_root)}, indent=2))
    except Exception as exc:
        run_manifest.update({"status": "INTERRUPTED", "exception_type": type(exc).__name__,
                             "exception": str(exc), "gpu_seconds_upper_bound": gpu.seconds,
                             "cache_preserved": True, "no_cleanup_performed": True})
        write_json(args.output_root / "run_manifest.local-only.json", run_manifest)
        raise


if __name__ == "__main__":
    main()
