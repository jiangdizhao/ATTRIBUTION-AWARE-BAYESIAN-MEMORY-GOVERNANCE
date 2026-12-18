"""One matched B-cap replay from existing R2 caches; no DINO or images loaded."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.research_abmg.m1w1 import native_runtime as native
from scripts.research_abmg.m1w2_r1 import run_m1w2_r1 as r2
from scripts.research_abmg.m1w3.bcap_engine import (
    BinaryFeedback, C0View, update_c1, score_view,
)
from scripts.research_abmg.m1w3.binary_projection import project_binary_feedback


PRODUCTS = ("porcelain_doll", "sim_card_set")
ARMS = ("B0", "B1", "B-count-fixed", "B-mask-fixed")
EXPECTED_LOCK_SHA256 = "5ce2c88a291f0bfac548f69e2f9e147392d67a4cb8a449f5e7e8fbb2da380688"
MAX_GPU_SECONDS = 4 * 60 * 60
MAX_STEPS = 32 * 5 * 758 + 226


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def write_json(path: Path, value: Any) -> str:
    payload = canonical_bytes(value) + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    return hashlib.sha256(payload).hexdigest()


def append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("ab") as stream:
        for row in rows:
            stream.write(canonical_bytes(row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def append_one(path: Path, row: dict[str, Any]) -> None:
    append_rows(path, [row])


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def iter_jsonl(path: Path):
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                yield line


def read_group_seals(path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in iter_jsonl(path)]
    return rows


def read_query_schedule(path: Path, product: str) -> dict[int, dict[str, Any]]:
    # The mixed receipt is scanned with an explicit identity-only projection.
    wanted = {"event_id", "group_index", "position"}
    schedule: dict[int, dict[str, Any]] = {}
    seen_events: set[str] = set()
    for line in iter_jsonl(path):
        row = r2._object_selective_raw(line, wanted)
        index = int(row["group_index"])
        event_id = str(row["event_id"])
        if index in schedule or event_id in seen_events:
            raise RuntimeError("R2 feedback schedule contains duplicate query identities")
        schedule[index] = {"event_id": event_id, "position": int(row["position"])}
        seen_events.add(event_id)
    if list(schedule) != sorted(schedule):
        raise RuntimeError("R2 query schedule is not in chronological group order")
    return schedule


def read_binary_after_seal(path: Path, *, event_id: str, product: str,
                           group_id: str, group_index: int,
                           r2_group_seal_sha256: str,
                           bcap_group_seal_sha256: str,
                           position: int) -> tuple[BinaryFeedback, dict[str, Any]]:
    """Read only event IDs until the just-sealed query is found, then Binary fields."""
    match = None
    for line in iter_jsonl(path):
        identity = r2._object_selective_raw(line, {"event_id"})
        if str(identity.get("event_id")) == event_id:
            if match is not None:
                raise RuntimeError("R2 Binary tape duplicates the current query event")
            match = line
    if match is None:
        raise RuntimeError("R2 Binary tape does not contain the frozen query identity")
    # This second selective pass decodes only identity, timing, the seal reference, and Binary.
    row = r2._object_selective_raw(match, {
        "product", "event_id", "group_id", "group_index", "camera_id",
        "binary_label", "group_seal_sha256", "feedback_revealed_after_seal",
    })
    if (row.get("product") != product or str(row.get("event_id")) != event_id or
            str(row.get("group_id")) != group_id or int(row.get("group_index", -1)) != group_index or
            str(row.get("group_seal_sha256")) != r2_group_seal_sha256 or
            row.get("feedback_revealed_after_seal") is not True):
        raise RuntimeError("R2 Binary identity, disclosure order, or group seal reference mismatch")
    # No mask status/path/coverage, m, Type, or other arm field is passed onward.
    feedback = project_binary_feedback(row, position=position)
    audit = {"product": product, "event_id": event_id, "group_id": group_id,
             "group_index": int(group_index), "camera_id": int(row["camera_id"]),
             "binary_label": int(feedback.label), "position": int(position),
             "r2_group_seal_sha256": r2_group_seal_sha256,
             "bcap_group_seal_sha256": bcap_group_seal_sha256,
             "binary_revealed_after_bcap_seal": True,
             "binary_projection_fields": ["binary_label"],
             "rich_feedback_fields_decoded": False}
    return feedback, audit


def c0_row(arrays: dict[str, np.ndarray], row: int) -> C0View:
    return C0View(
        base_map=np.asarray(arrays["base_maps"][row], dtype=np.float32),
        top_ids=np.asarray(arrays["top32_patch_ids"][row], dtype=np.uint16),
        top_features=np.asarray(arrays["top32_features"][row], dtype=np.float32),
        top_d_n=np.asarray(arrays["top32_d_n"][row], dtype=np.float32),
    )


def _top_json_value(raw: bytes, name: str) -> Any:
    pos = r2._ws(raw, 0)
    if raw[pos] != 123:
        raise ValueError("R2 initial state must be a JSON object")
    pos += 1
    while True:
        pos = r2._ws(raw, pos)
        if raw[pos] == 125:
            raise KeyError(name)
        key_end = r2._string_end(raw, pos)
        key = json.loads(raw[pos:key_end].decode("utf-8"))
        colon = r2._ws(raw, key_end)
        start = r2._ws(raw, colon + 1)
        end = r2._value_end(raw, start)
        if key == name:
            return json.loads(raw[start:end].decode("utf-8"))
        pos = r2._ws(raw, end)
        if raw[pos] == 44:
            pos += 1


def read_theta_and_empty_digest(initial_state_path: Path) -> tuple[float, str]:
    raw = initial_state_path.read_bytes()
    theta0 = float(_top_json_value(raw, "theta0"))
    # Select only the common B0 empty-state digest; do not decode any other arm state.
    top_start = r2._ws(raw, 0) + 1
    empty_digest = None
    while True:
        top_start = r2._ws(raw, top_start)
        if raw[top_start] == 125:
            break
        key_end = r2._string_end(raw, top_start)
        key = json.loads(raw[top_start:key_end].decode("utf-8"))
        colon = r2._ws(raw, key_end)
        value_start = r2._ws(raw, colon + 1)
        value_end = r2._value_end(raw, value_start)
        if key == "c1_empty_state_sha256":
            projected = r2._object_selective_raw(raw[value_start:value_end], {"B0"})
            empty_digest = str(projected["B0"])
            break
        top_start = r2._ws(raw, value_end)
        if raw[top_start] == 44:
            top_start += 1
    if not empty_digest:
        raise RuntimeError("R2 shared empty C1 digest reference is absent")
    return theta0, empty_digest


def load_bcap_c1(*, impl: Any, product: str, expected_digest: str,
                 torch: Any, device: Any):
    # Instantiate a fresh codebook with the same frozen factory; do not load any
    # B0/B1/Count/Mask trajectory checkpoint into the B-cap process.
    empty_normal_cfg = impl.CorrectionConfig(enabled=False)
    empty_normal_bank_view = SimpleNamespace(corr_cfg=empty_normal_cfg, device=device)
    codebook, _ = native.make_native_codebook(impl, empty_normal_bank_view, torch)
    digest = r2.numeric_native_digest(codebook)
    if digest != expected_digest:
        raise RuntimeError(f"{product} independently initialized B-cap C1 differs from the shared R2 empty C1")
    return codebook, digest


def checkpoint_c1(path: Path, *, torch: Any, product: str, group_index: int,
                   query_count: int, codebook: Any, state_sha256: str) -> str:
    temp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema": "abmg.m1w3.bcap_c1_checkpoint.v1",
                "storage": "local-only", "product": product,
                "group_index": int(group_index), "query_count": int(query_count),
                "c1_codebook": codebook, "c1_state_sha256": state_sha256}, temp)
    os.replace(temp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_events(events: list[dict[str, Any]], *, c1: Any, torch: Any,
                     capacity_first: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {"positive": {}, "negative": {}}
    for label, key in ((1, "positive"), (0, "negative")):
        subset = [row for row in events if int(row["binary_label"]) == label]
        stats_keys = sorted({name for row in subset for name in row["native_update_stats"]})
        out[key] = {
            "feedback_events": len(subset),
            "distance_admitted_candidates": int(sum(row["distance_admitted_count"] for row in subset)),
            "selected_before_strength_gate": int(sum(row["selected_count"] for row in subset)),
            "beta_abs_sum_before_strength_gate": float(sum(row["beta_abs_sum_before_strength_gate"] for row in subset)),
            "minimum_strength_gate_passed": int(sum(row["minimum_strength_gate_count"] for row in subset)),
            "zero_effective_write_events": int(sum(
                not any(int(row["native_update_stats"].get(name, 0)) > 0
                        for name in ("inserted", "merged", "replaced", "updated"))
                for row in subset)),
            "native_update_totals": {
                name: int(sum(int(row["native_update_stats"].get(name, 0)) for row in subset))
                for name in stats_keys},
        }
    size = int(c1.size())
    beta = c1.beta[:size].detach().to("cpu").contiguous()
    out["final_c1"] = {
        "capacity": int(c1.K), "occupied_anchors": size,
        "positive_anchors": int((beta > 0).sum().item()),
        "negative_anchors": int((beta < 0).sum().item()),
        "state_sha256": r2.numeric_native_digest(c1),
        "native_counters": {str(k): int(v) for k, v in getattr(c1, "counters", {}).items()},
        "first_capacity_group_index": (capacity_first or {}).get("group_index"),
    }
    return out


def run_product(*, product: str, r2_root: Path, run_root: Path,
                torch: Any, device: Any, native_runtime: Any,
                native_impl: Any) -> dict[str, Any]:
    source_dir = r2_root / product
    target_dir = run_root / product
    target_dir.mkdir(parents=True, exist_ok=False)
    final = read_json(source_dir / "final_seal.local-only.json")
    validation = read_json(source_dir / "reconstruction_validation.local-only.json")
    theta0, expected_empty_c1_sha = read_theta_and_empty_digest(
        source_dir / "initial_state.local-only.json")
    cache_manifest = read_json(source_dir / "feature_cache" / "cache_manifest.local-only.json")
    cache_dir = source_dir / "feature_cache"
    if final.get("status") != "SEALED_COMPLETE" or final.get("type_fields_read") != 0:
        raise RuntimeError(f"R2 {product} final seal is not eligible")
    if validation.get("checkpoint_roundtrip_validation", {}).get("status") != "PASS":
        raise RuntimeError(f"R2 {product} checkpoint validation did not PASS")
    groups = read_group_seals(source_dir / "group_seals.jsonl")
    identities = cache_manifest["test_identity"]
    if len(groups) != int(final["group_count"]) or len(identities) != int(final["view_count"]):
        raise RuntimeError(f"R2 {product} group/view identity count mismatch")

    views_by_group: list[list[dict[str, Any]]] = []
    for index, seal in enumerate(groups):
        if (str(seal["product"]) != product or int(seal["group_index"]) != index or
                int(seal["view_count"]) != 5 or seal["status"] != "SEALED_BEFORE_FEEDBACK"):
            raise RuntimeError(f"R2 {product} group seal/order contract mismatch")
        seal_payload = {key: value for key, value in seal.items() if key != "group_seal_sha256"}
        if canonical_sha256(seal_payload) != str(seal.get("group_seal_sha256")):
            raise RuntimeError(f"R2 {product} group seal digest mismatch at group {index}")
        chunk = identities[index * 5:(index + 1) * 5]
        if (len(chunk) != 5 or any(str(row["group_id"]) != str(seal["group_id"]) for row in chunk) or
                [int(row["camera_id"]) for row in chunk] != [1, 2, 3, 4, 5] or
                [int(row["index"]) for row in chunk] != list(range(index * 5, index * 5 + 5))):
            raise RuntimeError(f"R2 {product} five-view C0 identity order mismatch")
        views_by_group.append(chunk)

    query_schedule = read_query_schedule(source_dir / "feedback_updates.local-only.jsonl", product)
    if len(query_schedule) != int(final["query_count"]):
        raise RuntimeError("R2 query schedule count differs from final seal")
    id_to_group = {str(row["event_id"]): (str(row["group_id"]),
                  int(row["index"] // 5), int(row["camera_id"])) for row in identities}
    for index, event in query_schedule.items():
        joined = id_to_group.get(event["event_id"])
        if (joined is None or joined[1] != index or
                event["position"] != index * 5 + joined[2] - 1):
            raise RuntimeError("R2 frozen query event does not join to its original view index")
        event["group_id"] = joined[0]
        event["camera_id"] = joined[2]

    arrays: dict[str, np.ndarray] = {
        "base_maps": np.load(cache_dir / "base_maps.npy", mmap_mode="r"),
        "top32_features": np.load(cache_dir / "top32_features.npy", mmap_mode="r"),
        "top32_patch_ids": np.load(cache_dir / "top32_patch_ids.npy", mmap_mode="r"),
        "top32_d_n": np.load(cache_dir / "top32_d_n.npy", mmap_mode="r"),
    }
    expected_shapes = {"base_maps": (len(identities), 784),
                       "top32_features": (len(identities), 32, 4096),
                       "top32_patch_ids": (len(identities), 32),
                       "top32_d_n": (len(identities), 32)}
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape:
            raise RuntimeError(f"R2 cached C0 input shape mismatch: {product}/{name}")

    torch.cuda.synchronize()
    codebook, initial_sha = load_bcap_c1(
        impl=native_impl, product=product,
        expected_digest=expected_empty_c1_sha, torch=torch, device=device)
    del initial_sha
    torch.cuda.empty_cache()
    if int(codebook.K) != 1024:
        raise RuntimeError("B-cap C1 capacity differs from R2's fixed 1024")
    prediction_path = target_dir / "sealed_predictions.local-only.jsonl"
    group_seal_path = target_dir / "group_seals.local-only.jsonl"
    feedback_path = target_dir / "feedback_updates.local-only.jsonl"
    snapshots = []
    initial_c1_sha = r2.numeric_native_digest(codebook)
    snapshots.append({"group_index": -1, "query_count": 0,
                      "path": "checkpoints/checkpoint_q000_initial.pt",
                      "sha256": checkpoint_c1(target_dir / "checkpoints" / "checkpoint_q000_initial.pt",
                          torch=torch, product=product, group_index=-1, query_count=0,
                          codebook=codebook, state_sha256=initial_c1_sha),
                      "c1_state_sha256": initial_c1_sha})

    event_rows: list[dict[str, Any]] = []
    timing = {"gpu_synchronized_score_wall_seconds": 0.0,
              "gpu_synchronized_update_wall_seconds": 0.0,
              "cpu_process_seconds": 0.0}
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    query_count = 0
    capacity_first = None
    binary_path = source_dir / "query_disclosures.local-only.jsonl"
    for group_index, (r2_group_seal, group_views) in enumerate(zip(groups, views_by_group)):
        pre_state_sha = r2.numeric_native_digest(codebook)
        predictions = []
        for view in group_views:
            row_index = int(view["index"])
            c0 = c0_row(arrays, row_index)
            started = time.perf_counter()
            score, _ = score_view(c0, codebook, torch=torch, device=device,
                                  native_runtime=native_runtime)
            torch.cuda.synchronize()
            timing["gpu_synchronized_score_wall_seconds"] += time.perf_counter() - started
            predictions.append({
                "product": product, "event_id": str(view["event_id"]),
                "group_id": str(view["group_id"]), "group_index": int(group_index),
                "camera_id": int(view["camera_id"]), "cache_row": row_index,
                "c0_score": float(np.max(c0.base_map)), "score": float(score),
                "state_signature": pre_state_sha,
            })
        # All five score rows are durable before the group's seal is written.
        append_rows(prediction_path, predictions)
        seal = {"product": product, "group_id": str(r2_group_seal["group_id"]),
                "group_index": int(group_index), "view_count": 5,
                "prediction_rows_sha256": hashlib.sha256(canonical_bytes(predictions)).hexdigest(),
                "state_signature": pre_state_sha,
                "status": "SEALED_BEFORE_FEEDBACK",
                "prediction_rows_contain_no_labels": True}
        seal["group_seal_sha256"] = canonical_sha256(seal)
        append_one(group_seal_path, seal)

        query = query_schedule.get(group_index)
        if query is not None:
            feedback, audit = read_binary_after_seal(
                binary_path, event_id=query["event_id"], product=product,
                group_id=query["group_id"], group_index=group_index,
                r2_group_seal_sha256=str(r2_group_seal["group_seal_sha256"]),
                bcap_group_seal_sha256=seal["group_seal_sha256"],
                position=int(query["position"]))
            view_row = int(id_to_group[query["event_id"]][1] * 5 + query["camera_id"] - 1)
            c0 = c0_row(arrays, view_row)
            before_sha = r2.numeric_native_digest(codebook)
            started = time.perf_counter()
            prepared, native_stats = update_c1(
                codebook, c0, feedback, theta0=theta0, torch=torch, device=device,
                native_runtime=native)
            torch.cuda.synchronize()
            timing["gpu_synchronized_update_wall_seconds"] += time.perf_counter() - started
            after_sha = r2.numeric_native_digest(codebook)
            if codebook.size() == 1024 and capacity_first is None:
                capacity_first = {"group_index": int(group_index), "query_count": int(query_count + 1)}
            event = {**audit,
                     "c1_state_sha256_before": before_sha,
                     "c1_state_sha256_after": after_sha,
                     "distance_admitted_count": int(prepared.distance_admitted_count),
                     "selected_count": int(prepared.selected_count),
                     "beta_abs_sum_before_strength_gate": float(prepared.beta_abs_sum_before_strength_gate),
                     "beta_abs_min": prepared.beta_abs_min,
                     "beta_abs_max": prepared.beta_abs_max,
                     "minimum_strength_gate_count": int(prepared.minimum_strength_gate_count),
                     "outcome": prepared.outcome,
                     "native_update_stats": native_stats,
                     "effective_write": bool(any(int(native_stats.get(k, 0)) > 0
                                                  for k in ("inserted", "merged", "replaced", "updated")))}
            append_one(feedback_path, event)
            event_rows.append(event)
            query_count += 1
            if query_count % 16 == 0:
                qpath = target_dir / "checkpoints" / f"checkpoint_q{query_count:03d}_g{group_index:04d}.pt"
                digest = r2.numeric_native_digest(codebook)
                snapshots.append({"group_index": int(group_index), "query_count": int(query_count),
                                  "path": str(qpath.relative_to(target_dir)),
                                  "sha256": checkpoint_c1(qpath, torch=torch, product=product,
                                      group_index=group_index, query_count=query_count,
                                      codebook=codebook, state_sha256=digest),
                                  "c1_state_sha256": digest})

    if query_count != int(final["query_count"]):
        raise RuntimeError("B-cap did not consume exactly the frozen R2 Binary tape")
    if not snapshots or snapshots[-1]["query_count"] != query_count:
        qpath = target_dir / "checkpoints" / "checkpoint_qfinal.pt"
        digest = r2.numeric_native_digest(codebook)
        snapshots.append({"group_index": len(groups) - 1, "query_count": query_count,
                          "path": str(qpath.relative_to(target_dir)),
                          "sha256": checkpoint_c1(qpath, torch=torch, product=product,
                              group_index=len(groups) - 1, query_count=query_count,
                              codebook=codebook, state_sha256=digest),
                          "c1_state_sha256": digest})
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - wall_start
    timing["cpu_process_seconds"] = time.process_time() - cpu_start
    group_count = len(groups)
    result = {
        "schema": "abmg.m1w3.bcap_product_seal.v1", "storage": "local-only",
        "product": product, "status": "SEALED_COMPLETE",
        "group_count": group_count, "view_count": len(identities),
        "query_count": query_count,
        "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        "group_seal_sha256": hashlib.sha256(group_seal_path.read_bytes()).hexdigest(),
        "feedback_sha256": hashlib.sha256(feedback_path.read_bytes()).hexdigest(),
        "r2_final_seal_sha256": hashlib.sha256((source_dir / "final_seal.local-only.json").read_bytes()).hexdigest(),
        "r2_cache_manifest_sha256": hashlib.sha256((cache_dir / "derived_cache_manifest.local-only.json").read_bytes()).hexdigest(),
        "initial_c1_state_sha256": initial_c1_sha,
        "final_c1_state_sha256": r2.numeric_native_digest(codebook),
        "c1_capacity": int(codebook.K), "c1_occupied_anchors": int(codebook.size()),
        "query_schedule_identity_only_projection": True,
        "binary_read_only_after_current_group_seal": True,
        "mask_fields_decoded": 0, "type_fields_decoded": 0,
        "future_binary_labels_decoded": 0,
        "other_arm_predictions_or_states_read_during_replay": 0,
        "elapsed_wall_seconds": float(elapsed),
        "timing": timing,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "snapshot_manifest": snapshots,
        "write_summary": summarize_events(event_rows, c1=codebook, torch=torch,
                                          capacity_first=capacity_first),
    }
    result["seal_sha256"] = canonical_sha256(result)
    write_json(target_dir / "final_seal.local-only.json", result)
    write_json(target_dir / "checkpoint_manifest.local-only.json", {
        "schema": "abmg.m1w3.bcap_checkpoint_manifest.v1", "storage": "local-only",
        "product": product, "snapshots": snapshots})
    timing.update({"elapsed_wall_seconds": float(elapsed),
                   "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device))})
    del arrays
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    args = parser.parse_args()
    if Path(sys.prefix).name.lower() != "torch":
        raise RuntimeError("B-cap replay must use the authorized torch environment")
    args.r2_root = args.r2_root.resolve()
    args.run_root = args.run_root.resolve()
    args.vendor_root = args.vendor_root.resolve()
    if not args.run_root.is_dir():
        raise FileNotFoundError("The pre-created local-only M1-W3 output directory is missing")
    existing_names = {path.name for path in args.run_root.iterdir()}
    permitted_inputs = {"LOCAL_ONLY.txt", "analysis_lock_sha256.txt",
                        "r2_validation_view", "r2_validation_view_retry1",
                        "r2_cache_validation_summary.local-only.json",
                        "replay_preflight.local-only.json"}
    if not existing_names.issubset(permitted_inputs) or {
            "porcelain_doll", "sim_card_set", "run_manifest.local-only.json",
            "global_seal.local-only.json"}.intersection(existing_names):
        raise RuntimeError("Refusing to mix this replay with an existing M1-W3 run")
    lock_path = REPO_ROOT / "docs/research_preparation/abmg_m1w3_archive/M1W3_ANALYSIS_LOCK.md"
    lock_sha = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    if lock_sha != EXPECTED_LOCK_SHA256:
        raise RuntimeError("Pre-analysis lock differs from the frozen M1-W3 hash")
    recorded_lock = (args.run_root / "analysis_lock_sha256.txt").read_text(encoding="utf-8").strip().lower()
    if recorded_lock != EXPECTED_LOCK_SHA256:
        raise RuntimeError("Local run does not carry the frozen analysis lock hash")
    validation = read_json(args.run_root / "r2_validation_view_retry1" / "cache_validation.local-only.json")
    if validation.get("status") != "PASS" or validation.get("checkpoint_snapshots_restored") != 18:
        raise RuntimeError("R2 cache validation must PASS before replay")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Authorized single CUDA device is unavailable")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090 Ti":
        raise RuntimeError("Unexpected GPU for the authorized R2 replay environment")
    torch.cuda.reset_peak_memory_stats(0)
    device = torch.device("cuda:0")
    native.VENDOR = args.vendor_root
    vendor_receipt = native.verify_pinned_vendor()
    if vendor_receipt["status"] != "PINNED_SNAPSHOT_VERIFIED":
        raise RuntimeError("Pinned native vendor identity failed")
    sys.path.insert(0, str(args.vendor_root))
    sys.path.insert(0, str(args.vendor_root / "experiments"))
    # Import native class definitions for checkpoint decoding; no DINO backbone is instantiated.
    import test_phase3_AIF_simplified_v22 as native_impl  # noqa: F401
    import tmra_compact_memory  # noqa: F401

    started = time.perf_counter()
    run_manifest = {"schema": "abmg.m1w3.bcap_run.v1", "status": "RUNNING",
                    "run_id": args.run_root.name, "products": list(PRODUCTS),
                    "new_arms": ["B-cap"], "K_positive": 8,
                    "r2_validation_status": "PASS",
                    "r2_validation_summary_sha256": hashlib.sha256(
                        (args.run_root / "r2_cache_validation_summary.local-only.json").read_bytes()).hexdigest(),
                    "analysis_lock_sha256": lock_sha,
                    "vendor_commit": native.COMMIT,
                    "vendor_status": vendor_receipt["status"],
                    "python": sys.executable, "torch_version": torch.__version__,
                    "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                    "thread_limit": torch.get_num_threads(),
                    "gpu_time_ceiling_seconds": MAX_GPU_SECONDS,
                    "backbone_loaded": False, "images_read": 0,
                    "feature_reencoding": 0, "new_annotations": 0,
                    "mask_fields_decoded": 0, "type_fields_decoded": 0,
                    "other_arm_predictions_or_states_read_during_replay": 0}
    write_json(args.run_root / "run_manifest.local-only.json", run_manifest)
    products = []
    total_gpu_seconds = 0.0
    for product in PRODUCTS:
        result = run_product(product=product, r2_root=args.r2_root,
                             run_root=args.run_root, torch=torch, device=device,
                             native_runtime=native, native_impl=native_impl)
        products.append(result)
        total_gpu_seconds += sum(result["timing"][k] for k in (
            "gpu_synchronized_score_wall_seconds", "gpu_synchronized_update_wall_seconds"))
        if total_gpu_seconds > MAX_GPU_SECONDS:
            raise RuntimeError("Authorized four-hour GPU-synchronized wall ceiling exceeded")
    global_payload = {"schema": "abmg.m1w3.bcap_global_seal.v1",
                      "status": "SEALED_COMPLETE",
                      "products": {row["product"]: {
                          "seal_sha256": row["seal_sha256"],
                          "prediction_sha256": row["prediction_sha256"],
                          "group_seal_sha256": row["group_seal_sha256"],
                          "query_count": row["query_count"]} for row in products},
                      "all_product_predictions_sealed_before_evaluation_labels": True,
                      "mask_fields_decoded": 0, "type_fields_decoded": 0,
                      "future_binary_labels_decoded": 0}
    global_payload["seal_sha256"] = canonical_sha256(global_payload)
    write_json(args.run_root / "global_seal.local-only.json", global_payload)
    run_manifest.update({"status": "SEALED_COMPLETE",
                         "elapsed_wall_seconds": time.perf_counter() - started,
                         "gpu_synchronized_wall_seconds": float(total_gpu_seconds),
                         "products": {row["product"]: {
                             "groups": row["group_count"], "views": row["view_count"],
                             "queries": row["query_count"],
                             "elapsed_wall_seconds": row["elapsed_wall_seconds"],
                             "write_summary": row["write_summary"],
                             "c1_final_state_sha256": row["final_c1_state_sha256"]}
                             for row in products},
                         "global_seal_sha256": hashlib.sha256(
                             (args.run_root / "global_seal.local-only.json").read_bytes()).hexdigest()})
    write_json(args.run_root / "run_manifest.local-only.json", run_manifest)
    print(json.dumps({"status": "SEALED_COMPLETE",
                      "elapsed_wall_seconds": run_manifest["elapsed_wall_seconds"],
                      "gpu_synchronized_wall_seconds": total_gpu_seconds,
                          "products": {row["product"]: {
                          "groups": row["group_count"], "views": row["view_count"],
                              "queries": row["query_count"],
                              "final_c1_anchors": row["write_summary"]["final_c1"]["occupied_anchors"]}
                          for row in products}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
