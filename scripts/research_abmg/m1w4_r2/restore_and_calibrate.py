"""Restore the registered C0/C1 trajectories and calibrate frozen objects.

Audit phase uses identity/state projections from the already disclosed R2 and
M1-W3 feedback receipts. It does not read test predictions, test evaluation
labels, Mask/Type fields, or source JSON. Calibration phase scores only the
final private white-list and seals the threshold trajectory plus hard test
predictions before any test truth is read by the independent evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PRODUCTS = ("porcelain_doll", "sim_card_set")
ARMS = ("B-cap", "B-mask-fixed")
FEATURE_SHAPE = (784, 4096)
EXPECTED_CHECKPOINT = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
EXPECTED_HUB_TREE = "7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                         allow_nan=False).encode("utf-8") + b"\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(payload).hexdigest()


def append_jsonl(path: Path, value: Any) -> None:
    with path.open("ab") as stream:
        stream.write(canonical_bytes(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def process_threads() -> int | None:
    try:
        import psutil
        return int(psutil.Process().num_threads())
    except Exception:
        return None


def cpu_identity() -> dict[str, Any]:
    return {"processor": platform.processor() or platform.machine(),
            "architecture": platform.machine(), "logical_cpu_count": os.cpu_count(),
            "process_thread_count": process_threads()}


def top_raw_value(raw: bytes, name: str, r2: Any) -> bytes:
    """Return one raw top-level JSON value without decoding sibling fields."""
    pos = r2._ws(raw, 0)
    if raw[pos] != 123:
        raise ValueError("expected JSON object")
    pos += 1
    while True:
        pos = r2._ws(raw, pos)
        if raw[pos] == 125:
            raise KeyError(name)
        key_end = r2._string_end(raw, pos)
        key = json.loads(raw[pos:key_end].decode("utf-8"))
        colon = r2._ws(raw, key_end)
        if raw[colon] != 58:
            raise ValueError("malformed JSON member")
        start = r2._ws(raw, colon + 1)
        end = r2._value_end(raw, start)
        if key == name:
            return raw[start:end]
        pos = r2._ws(raw, end)
        if raw[pos] == 44:
            pos += 1
        elif raw[pos] == 125:
            raise KeyError(name)


def select_json_object(raw: bytes, names: set[str], r2: Any) -> dict[str, Any]:
    return r2._object_selective_raw(raw, names)


def select_c1_digest(event_line: bytes, field_name: str, arm: str, r2: Any) -> str:
    state_raw = top_raw_value(event_line, field_name, r2)
    c1_raw = top_raw_value(state_raw, "c1", r2)
    return str(select_json_object(c1_raw, {arm}, r2)[arm])


def read_r2_events(path: Path, r2: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    wanted = {"event_id", "group_index", "position", "binary_label", "outcome",
              "feature_cache_row", "normal_write"}
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            head = select_json_object(line, wanted, r2)
            head["state_before_normal"] = str(
                select_json_object(top_raw_value(line, "state_before", r2), {"normal"}, r2)["normal"])
            head["state_after_normal"] = str(
                select_json_object(top_raw_value(line, "state_after", r2), {"normal"}, r2)["normal"])
            head["state_before_mask"] = select_c1_digest(line, "state_before", "B-mask-fixed", r2)
            head["state_after_mask"] = select_c1_digest(line, "state_after", "B-mask-fixed", r2)
            coeff_raw = top_raw_value(line, "candidate_coefficients", r2)
            head["mask_coefficients"] = select_json_object(coeff_raw, {"B-mask-fixed"}, r2)["B-mask-fixed"]
            update_raw = top_raw_value(line, "native_update_stats", r2)
            head["mask_update_stats"] = select_json_object(update_raw, {"B-mask-fixed"}, r2)["B-mask-fixed"]
            rows.append(head)
    rows.sort(key=lambda x: (int(x["group_index"]), int(x["position"])))
    if len({str(row["event_id"]) for row in rows}) != len(rows):
        raise RuntimeError("R2 feedback receipt contains duplicate event identities")
    if len({int(row["group_index"]) for row in rows}) != len(rows):
        raise RuntimeError("R2 feedback receipt contains multiple queries at one object time")
    return rows


def read_bcap_events(path: Path, r2: Any) -> list[dict[str, Any]]:
    wanted = {"product", "event_id", "group_id", "group_index", "camera_id", "position", "binary_label", "outcome",
              "c1_state_sha256_before", "c1_state_sha256_after", "distance_admitted_count",
              "selected_count", "beta_abs_sum_before_strength_gate", "beta_abs_min",
              "beta_abs_max", "minimum_strength_gate_count", "native_update_stats",
              "effective_write", "binary_revealed_after_bcap_seal",
              "rich_feedback_fields_decoded", "r2_group_seal_sha256", "bcap_group_seal_sha256"}
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                rows.append(select_json_object(line, wanted, r2))
    rows.sort(key=lambda x: (int(x["group_index"]), int(x["position"])))
    if len({str(row["event_id"]) for row in rows}) != len(rows):
        raise RuntimeError("B-cap feedback receipt contains duplicate event identities")
    return rows


def read_group_seals(path: Path, r2: Any) -> dict[int, dict[str, Any]]:
    wanted = {"product", "group_id", "group_index", "group_seal_sha256", "status",
              "view_count", "arm_count", "prediction_rows_contain_no_labels", "state_signature"}
    result: dict[int, dict[str, Any]] = {}
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = select_json_object(line, wanted, r2)
            group_index = int(row["group_index"])
            if group_index in result:
                raise RuntimeError("Sealed prediction group indices are duplicated")
            # These files contain group-seal metadata only (no predictions or labels).
            # Hash their full stored payload while retaining a projection for decisions.
            full_row = json.loads(line.decode("utf-8"))
            payload = {k: v for k, v in full_row.items() if k != "group_seal_sha256"}
            if canonical_sha256(payload) != str(row["group_seal_sha256"]):
                raise RuntimeError("Group-seal checksum does not match its payload")
            result[group_index] = row
    if sorted(result) != list(range(len(result))):
        raise RuntimeError("Group seals are not a contiguous frozen stream")
    return result


def read_feedback_disclosures(path: Path, r2: Any) -> list[dict[str, Any]]:
    wanted = {"product", "event_id", "group_id", "group_index", "camera_id", "group_seal_sha256",
              "feedback_revealed_after_seal"}
    rows = []
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                rows.append(select_json_object(line, wanted, r2))
    rows.sort(key=lambda row: int(row["group_index"]))
    if len({str(row["event_id"]) for row in rows}) != len(rows):
        raise RuntimeError("R2 feedback disclosure event identities are duplicated")
    return rows


def verify_feedback_timing(*, product: str, r2_dir: Path, w3_dir: Path,
                           events: list[dict[str, Any]], bcap_events: list[dict[str, Any]],
                           r2: Any) -> int:
    r2_seals = read_group_seals(r2_dir / "group_seals.jsonl", r2)
    cap_seals = read_group_seals(w3_dir / "group_seals.local-only.jsonl", r2)
    disclosures = read_feedback_disclosures(r2_dir / "query_disclosures.local-only.jsonl", r2)
    if len(r2_seals) != (758 if product == "porcelain_doll" else 757):
        raise RuntimeError("R2 group seal count differs from the frozen stream")
    if len(cap_seals) != len(r2_seals) or len(disclosures) != len(events):
        raise RuntimeError("Feedback disclosure/group seal counts differ from the frozen stream")
    by_group = {int(row["group_index"]): row for row in disclosures}
    event_by_group = {int(row["group_index"]): row for row in events}
    cap_by_group = {int(row["group_index"]): row for row in bcap_events}
    if set(event_by_group) != set(by_group) or set(cap_by_group) != set(by_group):
        raise RuntimeError("R2, B-cap, and feedback-disclosure group indices differ")
    for group_index, event in event_by_group.items():
        disclosure = by_group[group_index]
        cap_event = cap_by_group[group_index]
        r2_seal, cap_seal = r2_seals[group_index], cap_seals[group_index]
        if disclosure.get("feedback_revealed_after_seal") is not True:
            raise RuntimeError(f"R2 feedback was not recorded after its group seal at index {group_index}")
        if (disclosure.get("product") != product or cap_event.get("product") != product
                or str(disclosure["event_id"]) != str(event["event_id"])
                or int(disclosure["camera_id"]) - 1 != int(event["position"]) % 5
                or int(disclosure["group_index"]) != group_index
                or str(disclosure["group_id"]) != str(r2_seal["group_id"])
                or str(disclosure["group_seal_sha256"]) != str(r2_seal["group_seal_sha256"])
                or r2_seal.get("product") != product
                or int(r2_seal.get("view_count", -1)) != 5
                or int(r2_seal.get("arm_count", -1)) != 4
                or r2_seal.get("status") != "SEALED_BEFORE_FEEDBACK"):
            raise RuntimeError(f"R2 feedback disclosure does not bind to the sealed group at index {group_index}")
        if (str(cap_event["group_id"]) != str(disclosure["group_id"])
                or int(cap_event["camera_id"]) != int(disclosure["camera_id"])
                or str(cap_event["r2_group_seal_sha256"]) != str(r2_seal["group_seal_sha256"])
                or str(cap_event["bcap_group_seal_sha256"]) != str(cap_seal["group_seal_sha256"])
                or cap_seal.get("product") != product
                or int(cap_seal.get("view_count", -1)) != 5
                or cap_seal.get("prediction_rows_contain_no_labels") is not True
                or not cap_seal.get("state_signature")
                or cap_seal.get("status") != "SEALED_BEFORE_FEEDBACK"):
            raise RuntimeError(f"B-cap feedback disclosure does not bind to the sealed group at index {group_index}")
    return len(disclosures)


def read_trigger_positions(path: Path, product: str, r2: Any) -> tuple[list[int], int]:
    product_raw = top_raw_value(path.read_bytes(), product, r2)
    projected = select_json_object(product_raw, {"trigger_positions", "trigger_count"}, r2)
    positions = [int(x) for x in projected["trigger_positions"]]
    if positions != sorted(set(positions)) or len(positions) != int(projected["trigger_count"]):
        raise RuntimeError("Frozen trigger positions are not unique chronological indices")
    return positions, int(projected["trigger_count"])


def read_recalibration_positions(path: Path, r2: Any) -> list[int]:
    values = []
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                values.append(int(select_json_object(line, {"group_index"}, r2)["group_index"]))
    if values != sorted(set(values)):
        raise RuntimeError("Frozen R2 recalibration calendar is duplicated or out of order")
    return values


def read_initial_state(path: Path, r2: Any) -> dict[str, Any]:
    raw = path.read_bytes()
    wanted = {"theta0", "sigma0", "normal_initial_sha256"}
    data = select_json_object(raw, wanted, r2)
    support_raw = top_raw_value(raw, "fixed_support_bank", r2)
    data["fixed_support_bank_sha256"] = str(
        select_json_object(support_raw, {"sha256"}, r2)["sha256"])
    empty_raw = top_raw_value(raw, "c1_empty_state_sha256", r2)
    data["c1_empty_B0"] = str(select_json_object(empty_raw, {"B0"}, r2)["B0"])
    data["c1_empty_mask"] = str(select_json_object(empty_raw, {"B-mask-fixed"}, r2)["B-mask-fixed"])
    return data


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def object_cache_row(arrays: dict[str, np.ndarray], row: int) -> dict[str, Any]:
    return {
        "base_map": np.asarray(arrays["base_maps"][row], dtype=np.float32).copy(),
        "top_ids": np.asarray(arrays["top32_patch_ids"][row], dtype=np.uint16).copy(),
        "top_features": np.asarray(arrays["top32_features"][row], dtype=np.float32).copy(),
        "top_d_n": np.asarray(arrays["top32_d_n"][row], dtype=np.float32).copy(),
        "score": float(np.max(arrays["base_maps"][row])),
    }


def bcap_view(arrays: dict[str, np.ndarray], row: int, bcap: Any) -> Any:
    return bcap.C0View(
        base_map=np.asarray(arrays["base_maps"][row], dtype=np.float32).copy(),
        top_ids=np.asarray(arrays["top32_patch_ids"][row], dtype=np.uint16).copy(),
        top_features=np.asarray(arrays["top32_features"][row], dtype=np.float32).copy(),
        top_d_n=np.asarray(arrays["top32_d_n"][row], dtype=np.float32).copy(),
    )


def verify_direct_snapshots(*, product: str, r2_root: Path, w3_root: Path,
                            validation: dict[str, Any], bcap_manifest: dict[str, Any],
                            torch: Any, native: Any, runner: Any, tmra: Any,
                            r2: Any) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]]]:
    r2_dir = r2_root / product
    r2_entries = validation.get("checkpoint_manifest", [])
    if len(r2_entries) != 9:
        raise RuntimeError(f"Expected 9 direct R2 checkpoints for {product}")
    r2_by_q: dict[int, dict[str, Any]] = {}
    r2_snapshots_root = r2_dir
    for entry in r2_entries:
        q = int(entry["query_count"])
        snap = r2_snapshots_root / entry["path"]
        if sha256_file(snap) != str(entry["sha256"]):
            raise RuntimeError(f"R2 checkpoint file hash mismatch at q={q}")
        payload = torch.load(snap, map_location="cpu")
        if payload.get("writer").bank is not payload.get("bank"):
            raise RuntimeError(f"R2 checkpoint writer/bank identity mismatch at q={q}")
        normal_sha = native.normal_state_digest(payload["bank"], tmra)
        mask_sha = runner.numeric_native_digest(payload["c1_codebooks"]["B-mask-fixed"])
        if normal_sha != entry["normal_state_sha256"]:
            raise RuntimeError(f"R2 C0 digest mismatch at q={q}")
        if mask_sha != entry["c1_state_sha256"]["B-mask-fixed"]:
            raise RuntimeError(f"R2 B-mask-fixed digest mismatch at q={q}")
        r2_by_q[q] = {"normal": normal_sha, "mask": mask_sha,
                      "group_index": int(entry["group_index"]), "sha256": str(entry["sha256"])}
        del payload

    bcap_entries = bcap_manifest.get("snapshots", [])
    if len(bcap_entries) != 9:
        raise RuntimeError(f"Expected 9 direct M1-W3 B-cap checkpoints for {product}")
    bcap_by_q: dict[int, dict[str, Any]] = {}
    bcap_dir = w3_root / product
    for entry in bcap_entries:
        q = int(entry["query_count"])
        snap = bcap_dir / entry["path"]
        if sha256_file(snap) != str(entry["sha256"]):
            raise RuntimeError(f"M1-W3 B-cap checkpoint file hash mismatch at q={q}")
        payload = torch.load(snap, map_location="cpu")
        c1 = payload.get("c1_codebook")
        if c1 is None:
            c1 = payload.get("c1")
        digest = r2.numeric_native_digest(c1)
        if digest != entry["c1_state_sha256"]:
            raise RuntimeError(f"M1-W3 B-cap checkpoint digest mismatch at q={q}")
        bcap_by_q[q] = {"c1": digest, "group_index": int(entry["group_index"]),
                        "sha256": str(entry["sha256"])}
        del payload
    if 0 not in r2_by_q or 0 not in bcap_by_q:
        raise RuntimeError("An initial direct checkpoint is absent")
    return r2_by_q, bcap_by_q


def load_current_states(*, product: str, r2_root: Path, w3_root: Path,
                        validation: dict[str, Any], initial: dict[str, Any],
                        torch: Any, native: Any, runner: Any, bcap_replay: Any,
                        impl: Any, device: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
    entry = next(x for x in validation["checkpoint_manifest"] if int(x["query_count"]) == 0)
    snapshot = r2_root / product / entry["path"]
    payload = runner.restore_snapshot(snapshot, torch=torch, device=device)
    bank, writer = payload["bank"], payload["writer"]
    c1_mask = payload["c1_codebooks"]["B-mask-fixed"]
    if writer.bank is not bank or bank.corr_cfg.enabled or bank.use_defect_bank:
        raise RuntimeError("Restored shared C0 state is not the frozen normal-only bank")
    expected_mask = initial["c1_empty_mask"]
    actual_mask = runner.numeric_native_digest(c1_mask)
    if actual_mask != expected_mask:
        raise RuntimeError("Initial B-mask-fixed C1 differs from the frozen empty state")
    if int(c1_mask.K) != 1024:
        raise RuntimeError("B-mask-fixed C1 capacity differs from the frozen 1,024-anchor contract")
    c1_cap, cap_initial_sha = bcap_replay.load_bcap_c1(
        impl=impl, product=product, expected_digest=initial["c1_empty_B0"],
        torch=torch, device=device)
    if cap_initial_sha != initial["c1_empty_B0"]:
        raise RuntimeError("B-cap C1 initialization differs from the frozen empty state")
    if int(c1_cap.K) != 1024:
        raise RuntimeError("B-cap C1 capacity differs from the frozen 1,024-anchor contract")
    return bank, writer, c1_mask, c1_cap, payload


def audit_or_score_product(*, phase: str, product: str, r2_root: Path, w3_root: Path,
                           data_root: Path, local_root: Path, validation: dict[str, Any],
                           bcap_manifest: dict[str, Any], initial: dict[str, Any],
                           trigger_positions: list[int], events: list[dict[str, Any]],
                           bcap_events: list[dict[str, Any]], r2_by_q: dict[int, dict[str, Any]],
                           bcap_by_q: dict[int, dict[str, Any]], torch: Any, native: Any,
                           runner: Any, bcap_replay: Any, impl: Any, tmra: Any,
                           device: Any, cfg: Any, state_rows: list[dict[str, Any]],
                           calibration_rows_path: Path | None = None,
                           calibration_view_index: dict[str, dict[int, int]] | None = None,
                           calibration_features: np.ndarray | None = None,
                           threshold_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    bank, writer, c1_mask, c1_cap, payload = load_current_states(
        product=product, r2_root=r2_root, w3_root=w3_root, validation=validation,
        initial=initial, torch=torch, native=native, runner=runner,
        bcap_replay=bcap_replay, impl=impl, device=device)
    initial_normal = native.normal_state_digest(bank, tmra)
    if initial_normal != initial["normal_initial_sha256"]:
        raise RuntimeError("Initial shared C0 state differs from the frozen receipt")
    if native.fixed_bank_profile(bank)["sha256"] != initial["fixed_support_bank_sha256"]:
        raise RuntimeError("Shared C0 fixed Support bank differs from the original R2 receipt")
    if initial_normal != r2_by_q[0]["normal"] or r2_by_q[0]["mask"] != initial["c1_empty_mask"]:
        raise RuntimeError("Initial R2 checkpoint and frozen state receipt disagree")
    r2_final = read_json(r2_root / product / "final_seal.local-only.json")
    if r2_final.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("Original R2 feedback stream is not sealed complete")
    if len(events) != len(bcap_events):
        raise RuntimeError("R2 and M1-W3 feedback event counts differ")
    if len(events) != int(r2_final["query_count"]):
        raise RuntimeError("R2 feedback count differs from its frozen reconstruction receipt")
    if len(trigger_positions) != int(validation["frozen_trigger_count"]):
        raise RuntimeError("Frozen trigger count differs from the R2 reconstruction receipt")
    if sorted(trigger_positions) != read_recalibration_positions(
            r2_root / product / "c64_recalibration.local-only.jsonl", runner):
        raise RuntimeError("Frozen trigger calendar differs from the executed R2 trigger receipts")
    query_count = 0
    state_rows.append({"product": product, "state_index": 0, "group_index": None,
                       "query_count": 0, "status": "INITIAL_STATE_MATCHED",
                       "c0_sha256": initial_normal,
                       "bcap_c1_sha256": runner.numeric_native_digest(c1_cap),
                       "bmask_c1_sha256": runner.numeric_native_digest(c1_mask)})
    if phase == "calibrate":
        score_and_record_state(
            product=product, state_index=0, group_index=None, query_count=0,
            bank=bank, c1_cap=c1_cap, c1_mask=c1_mask, tmra=tmra, native=native,
            runner=runner, impl=impl,
            torch=torch, device=device, cfg=cfg, features=calibration_features,
            view_index=calibration_view_index or {}, local_root=local_root,
            calibration_rows_path=calibration_rows_path, threshold_rows=threshold_rows,
            is_initial=True, previous_thresholds=None)

    trigger_set = set(trigger_positions)
    trigger_rows_seen: set[int] = set()
    q_to_group: dict[int, int] = {}
    event_indices: set[int] = set()
    r2_arrays: dict[str, np.ndarray] = {}
    r2_cache = r2_root / product / "feature_cache"
    for name, filename in (("test_features", "test_features.npy"),
                           ("base_maps", "base_maps.npy"),
                           ("top32_features", "top32_features.npy"),
                           ("top32_patch_ids", "top32_patch_ids.npy"),
                           ("top32_d_n", "top32_d_n.npy")):
        r2_arrays[name] = np.load(r2_cache / filename, mmap_mode="r")
    for event, cap_event in zip(events, bcap_events):
        event_id = str(event["event_id"])
        group_index = int(event["group_index"])
        position = int(event["position"])
        label = int(event["binary_label"])
        row = int(event["feature_cache_row"])
        if group_index in event_indices:
            raise RuntimeError("Feedback events contain duplicate group indices")
        event_indices.add(group_index)
        if (str(cap_event["event_id"]) != event_id or int(cap_event["group_index"]) != group_index
                or int(cap_event["position"]) != position or int(cap_event["binary_label"]) != label):
            raise RuntimeError(f"R2/M1-W3 event identity mismatch at group index {group_index}")
        if (cap_event.get("binary_revealed_after_bcap_seal") is not True
                or cap_event.get("rich_feedback_fields_decoded") is not False):
            raise RuntimeError(f"B-cap event disclosure boundary failed at group index {group_index}")
        if row < 0 or row >= len(r2_arrays["test_features"]):
            raise RuntimeError("Original R2 feature-cache row is out of range")
        if row != group_index * 5 + (position % 5):
            raise RuntimeError("Original feedback position and cached view row disagree")
        normal_before = native.normal_state_digest(bank, tmra)
        mask_before = runner.numeric_native_digest(c1_mask)
        cap_before = runner.numeric_native_digest(c1_cap)
        if normal_before != event["state_before_normal"] or mask_before != event["state_before_mask"]:
            raise RuntimeError(f"R2 pre-event C0/C1 digest mismatch at group index {group_index}")
        if cap_before != str(cap_event["c1_state_sha256_before"]):
            raise RuntimeError(f"B-cap pre-event C1 digest mismatch at group index {group_index}")
        if str(cap_event.get("outcome")) != str(event["outcome"]):
            raise RuntimeError(f"R2/B-cap frozen outcome mismatch at group index {group_index}")

        c0 = object_cache_row(r2_arrays, row)
        coefficients = event["mask_coefficients"]
        if len(coefficients) != 32:
            raise RuntimeError("B-mask-fixed original C1 receipt lacks 32 candidate rows")
        templates = list(runner.candidate_templates(c0))
        if len(templates) != len(coefficients):
            raise RuntimeError("B-mask-fixed candidate template count differs from original receipt")
        prepared_mask = []
        for template, coeff in zip(templates, coefficients):
            if int(template.patch_id) != int(coeff["patch_id"]):
                raise RuntimeError(f"B-mask-fixed candidate order changed at group index {group_index}")
            if int(coeff["sign"]) != (1 if label else -1):
                raise RuntimeError(f"B-mask-fixed original update sign mismatch at group index {group_index}")
            prepared_mask.append(runner.replace(
                template, native_gate_passed=bool(coeff["selected"]),
                beta_abs=float(coeff["beta_abs"])))
        stats_mask = native.native_c1_update(
            c1_mask, prepared_mask, label=label, outcome=str(event["outcome"]),
            position=position, torch=torch, device=device)
        if stats_mask != event["mask_update_stats"]:
            raise RuntimeError(f"B-mask-fixed native update receipt mismatch at group index {group_index}")

        bcap_feedback = bcap_replay.BinaryFeedback(label=label, position=position)
        bcap_c0 = bcap_view(r2_arrays, row, bcap_replay)
        prepared_cap, stats_cap = bcap_replay.update_c1(
            c1_cap, bcap_c0, bcap_feedback, theta0=float(initial["theta0"]),
            torch=torch, device=device, native_runtime=native)
        if (prepared_cap.distance_admitted_count != int(cap_event["distance_admitted_count"])
                or prepared_cap.selected_count != int(cap_event["selected_count"])
                or prepared_cap.minimum_strength_gate_count != int(cap_event["minimum_strength_gate_count"])
                or stats_cap != cap_event["native_update_stats"]):
            raise RuntimeError(f"B-cap original update receipt mismatch at group index {group_index}")
        if not np.isclose(prepared_cap.beta_abs_sum_before_strength_gate,
                          float(cap_event["beta_abs_sum_before_strength_gate"]), rtol=0.0, atol=1e-7):
            raise RuntimeError(f"B-cap original strength receipt mismatch at group index {group_index}")
        for field, actual_value in (("beta_abs_min", prepared_cap.beta_abs_min),
                                    ("beta_abs_max", prepared_cap.beta_abs_max)):
            expected_value = cap_event.get(field)
            if ((actual_value is None) != (expected_value is None)
                    or (actual_value is not None and not np.isclose(float(actual_value), float(expected_value), rtol=0.0, atol=1e-7))):
                raise RuntimeError(f"B-cap {field} receipt mismatch at group index {group_index}")

        normal_write = event["normal_write"]
        if label == 1:
            if normal_write.get("action") != "verified_defect_no_normal_write":
                raise RuntimeError("Original positive feedback unexpectedly wrote to C0")
        else:
            feature = torch.from_numpy(np.array(r2_arrays["test_features"][row],
                                                dtype=np.float32, copy=True)).to(device)
            actual_write = native.greedy_normal_update(
                impl, writer, [feature], c0, position=position,
                theta=float(initial["theta0"]), sigma=float(initial["sigma0"]), torch=torch)
            for field in ("action", "reason", "keep"):
                if actual_write.get(field) != normal_write.get(field):
                    raise RuntimeError(f"Original C0 update receipt mismatch at group index {group_index}: {field}")
            if "write_value" in normal_write and not np.isclose(
                    float(actual_write.get("write_value", np.nan)), float(normal_write["write_value"]),
                    rtol=0.0, atol=1e-7):
                raise RuntimeError(f"Original C0 write strength mismatch at group index {group_index}")

        query_count += 1
        normal_after = native.normal_state_digest(bank, tmra)
        mask_after = runner.numeric_native_digest(c1_mask)
        cap_after = runner.numeric_native_digest(c1_cap)
        if normal_after != event["state_after_normal"] or mask_after != event["state_after_mask"]:
            raise RuntimeError(f"R2 post-event C0/C1 digest mismatch at group index {group_index}")
        if cap_after != str(cap_event["c1_state_sha256_after"]):
            raise RuntimeError(f"B-cap post-event C1 digest mismatch at group index {group_index}")
        if query_count in r2_by_q:
            direct = r2_by_q[query_count]
            if normal_after != direct["normal"] or mask_after != direct["mask"]:
                raise RuntimeError(f"Recovered R2 state differs from direct checkpoint at q={query_count}")
        if query_count in bcap_by_q and cap_after != bcap_by_q[query_count]["c1"]:
            raise RuntimeError(f"Recovered B-cap state differs from direct checkpoint at q={query_count}")
        q_to_group[query_count] = group_index
        if group_index in trigger_set:
            trigger_rows_seen.add(group_index)
            state_idx = len(state_rows)
            state_rows.append({"product": product, "state_index": state_idx,
                               "group_index": group_index, "query_count": query_count,
                               "status": "POST_TRIGGER_STATE_MATCHED", "c0_sha256": normal_after,
                               "bcap_c1_sha256": cap_after, "bmask_c1_sha256": mask_after})
            if phase == "calibrate":
                score_and_record_state(
                    product=product, state_index=state_idx, group_index=group_index,
                    query_count=query_count, bank=bank, c1_cap=c1_cap, c1_mask=c1_mask,
                    tmra=tmra, native=native, runner=runner, impl=impl,
                    torch=torch, device=device, cfg=cfg,
                    features=calibration_features, view_index=calibration_view_index or {},
                    local_root=local_root, calibration_rows_path=calibration_rows_path,
                    threshold_rows=threshold_rows, is_initial=False,
                    previous_thresholds=thresholds_for_product(threshold_rows, product))

    if trigger_rows_seen != trigger_set:
        raise RuntimeError("One or more registered threshold refreshes have no verified feedback state")
    expected_queries = int(r2_final["query_count"])
    if query_count != expected_queries:
        raise RuntimeError(f"Recovered event count mismatch: {query_count} vs {expected_queries}")
    if len(state_rows) != 1 + len(trigger_positions):
        raise RuntimeError("Recovered threshold-state coverage count is incomplete")
    return {"query_count": query_count, "trigger_count": len(trigger_positions),
            "state_count": len(state_rows), "trigger_group_indices": trigger_positions,
            "direct_r2_checkpoints_verified": len(r2_by_q),
            "direct_bcap_checkpoints_verified": len(bcap_by_q),
            "event_digests_verified": len(events), "state_status": "PASS"}


def thresholds_for_product(rows: list[dict[str, Any]] | None, product: str) -> dict[str, float] | None:
    if not rows:
        return None
    latest = {arm: None for arm in ARMS}
    for row in rows:
        if row["product"] != product:
            continue
        for arm in ARMS:
            latest[arm] = float(row["arms"][arm]["threshold_effective"])
    return latest if all(value is not None for value in latest.values()) else None


def score_and_record_state(*, product: str, state_index: int, group_index: int | None,
                           query_count: int, bank: Any, c1_cap: Any, c1_mask: Any,
                           tmra: Any, native: Any, runner: Any, impl: Any,
                           torch: Any, device: Any, cfg: Any,
                           features: np.ndarray | None,
                           view_index: dict[str, dict[int, int]], local_root: Path,
                           calibration_rows_path: Path | None,
                           threshold_rows: list[dict[str, Any]] | None,
                           is_initial: bool,
                           previous_thresholds: dict[str, float] | None) -> None:
    if features is None or calibration_rows_path is None or threshold_rows is None:
        raise RuntimeError("Calibration score phase lacks the frozen normal feature cache")
    before = native.normal_state_digest(bank, tmra)
    arm_c1 = {"B-cap": c1_cap, "B-mask-fixed": c1_mask}
    c1_before = {arm: runner.numeric_native_digest(codebook) for arm, codebook in arm_c1.items()}
    object_score_map: dict[str, dict[str, np.float32]] = {}
    score_records: list[dict[str, Any]] = []
    ordered_keys = sorted(view_index)
    started = time.perf_counter()
    for sample_key in ordered_keys:
        view_scores = {arm: [] for arm in ARMS}
        for camera in range(1, 6):
            row = int(view_index[sample_key][camera])
            feature = torch.from_numpy(np.array(features[row], dtype=np.float32, copy=True)).to(device)
            c0 = native.score_c0(impl=impl, bank=bank,
                                 feature_layers=[feature], cfg=cfg, torch=torch)
            for arm, codebook in arm_c1.items():
                delta = native.native_c1_delta(codebook, c0["top_features"], torch, device)
                full = np.asarray(c0["base_map"], dtype=np.float32).copy()
                full[np.asarray(c0["top_ids"], dtype=np.int64)] += np.asarray(delta, dtype=np.float32)
                view_scores[arm].append(float(np.float32(np.max(full))))
        object_scores = {arm: np.float32(max(view_scores[arm])) for arm in ARMS}
        object_score_map[sample_key] = object_scores
        score_records.append({
            "product": product, "state_index": int(state_index),
            "group_index": None if group_index is None else int(group_index),
            "query_count": int(query_count), "sample_key": sample_key,
            "view_scores": view_scores,
            "object_scores": {arm: float(object_scores[arm]) for arm in ARMS},
        })
    with calibration_rows_path.open("ab") as stream:
        for record in score_records:
            stream.write(canonical_bytes(record) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    n = len(object_score_map)
    if n < 9:
        raise RuntimeError("Frozen finite-sample threshold rank is not computable")
    alpha = 0.10
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        raise RuntimeError("Finite-sample rank exceeds the frozen calibration sample size")
    row: dict[str, Any] = {"product": product, "state_index": int(state_index),
                           "group_index": None if group_index is None else int(group_index),
                           "query_count": int(query_count), "sample_count": n,
                           "alpha": alpha, "k_1based": k,
                           "effective_start_group_index": 0 if is_initial else int(group_index) + 1,
                           "normal_score_computation_seconds": time.perf_counter() - started,
                           "arms": {}}
    for arm in ARMS:
        values = np.sort(np.asarray([object_score_map[key][arm] for key in ordered_keys], dtype=np.float32))
        sk = np.float32(values[k - 1])
        raw = np.nextafter(sk, np.float32(np.inf))
        prev = None if is_initial else float((previous_thresholds or {})[arm])
        effective = float(raw) if is_initial else float(np.clip(float(raw), prev - 0.01, prev + 0.01))
        clip_delta = float(effective - float(raw))
        clip_dir = "NONE" if abs(clip_delta) <= 0.0 else ("UP" if clip_delta > 0 else "DOWN")
        tie_count = int(np.count_nonzero(np.asarray([object_score_map[key][arm] for key in ordered_keys], dtype=np.float32) == sk))
        over = int(np.count_nonzero(np.asarray([object_score_map[key][arm] for key in ordered_keys], dtype=np.float32) >= np.float32(effective)))
        row["arms"][arm] = {
            "order_statistic_score_Sk": float(sk), "tie_count_at_Sk": tie_count,
            "threshold_raw_nextafter": float(raw), "threshold_previous": prev,
            "threshold_effective": effective, "clip_direction": clip_dir,
            "clip_magnitude": abs(clip_delta), "empirical_normal_exceedances": over,
            "empirical_normal_exceedance_rate": over / n,
        }
    threshold_rows.append(row)
    after = native.normal_state_digest(bank, tmra)
    c1_after = {arm: runner.numeric_native_digest(codebook) for arm, codebook in arm_c1.items()}
    if after != before or c1_after != c1_before:
        raise RuntimeError("Calibration scoring modified C0 or a C1 memory bank")
    # The C1 numeric digest is checked by the caller's event-level state receipt;
    # current bank state remains read-only during scoring.
    print(json.dumps({"phase": "calibration_score", "product": product,
                      "state_index": state_index, "state_count_product": 0,
                      "normal_objects": n, "elapsed_seconds": round(time.perf_counter()-started, 2)}),
          flush=True)


def build_calibration_view_index(whitelist_path: Path, feature_manifest_path: Path,
                                 product: str) -> tuple[dict[str, dict[int, int]], np.ndarray]:
    whitelist = read_json(whitelist_path)
    manifest = read_json(feature_manifest_path)
    feature_receipt = read_json(feature_manifest_path.parents[2] / "feature_preparation_receipt.local-only.json")
    expected_feature = feature_receipt.get("product_features", {}).get(product, {})
    if (whitelist.get("privacy") != "local-only"
            or whitelist.get("schema") != "abmg.m1w4_r2.private_final_calibration_whitelist.v1"
            or manifest.get("schema") != "abmg.m1w4_r2.calibration_feature_cache.v1"
            or manifest.get("product") != product
            or feature_receipt.get("status") != "FEATURES_SEALED"
            or int(manifest.get("group_count", -1)) != int(expected_feature.get("group_count", -2))
            or int(manifest.get("view_count", -1)) != int(expected_feature.get("view_count", -2))
            or manifest.get("features_file", {}).get("sha256") != expected_feature.get("features_sha256")
            or int(manifest.get("features_file", {}).get("bytes", -1)) != int(expected_feature.get("feature_bytes", -2))):
        raise RuntimeError("Final whitelist or frozen feature manifest schema mismatch")
    frozen_whitelist_sha = canonical_sha256(whitelist)
    freeze = read_json(feature_manifest_path.parents[2] / "whitelist_freeze.local-only.json")
    if (freeze.get("status") != "FROZEN_PRE_SCORE"
            or freeze.get("final_private_whitelist_sha256") != frozen_whitelist_sha):
        raise RuntimeError("Private calibration whitelist differs from its frozen pre-score digest")
    groups = [g for g in whitelist["groups"] if g["product"] == product]
    expected = {(g["sample_key"], int(m["camera_id"]), m["relative_path"])
                for g in groups for m in g["members"]}
    actual_rows = manifest["identity"]
    actual = {(r["sample_key"], int(r["camera_id"]), r["relative_path"]) for r in actual_rows}
    if expected != actual or len(actual_rows) != len(expected):
        raise RuntimeError("Calibration feature identities do not exactly match the frozen whitelist")
    index: dict[str, dict[int, int]] = defaultdict(dict)
    for row in actual_rows:
        key, camera = str(row["sample_key"]), int(row["camera_id"])
        if camera in index[key]:
            raise RuntimeError("Duplicate calibration feature camera identity")
        index[key][camera] = int(row["index"])
    if any(sorted(camera_rows) != [1, 2, 3, 4, 5] for camera_rows in index.values()):
        raise RuntimeError("Feature whitelist contains an incomplete five-view object")
    feature_path = feature_manifest_path.with_name("calibration_features.npy")
    if (feature_path.stat().st_size != int(expected_feature["feature_bytes"])
            or sha256_file(feature_path) != str(expected_feature["features_sha256"])):
        raise RuntimeError("Frozen calibration feature tensor checksum differs from its receipt")
    features = np.load(feature_path, mmap_mode="r")
    if features.shape != (len(actual_rows), *FEATURE_SHAPE) or features.dtype != np.float32:
        raise RuntimeError("Frozen calibration feature tensor shape or dtype differs from the contract")
    return dict(index), features


def audit_main(args: argparse.Namespace, r2: Any, native: Any, runner: Any,
               bcap_replay: Any, torch: Any, impl: Any, tmra: Any, v02: Any) -> None:
    r2_root, w3_root = args.r2_root.resolve(), args.w3_root.resolve()
    local_root = args.local_root.resolve()
    all_state_rows: list[dict[str, Any]] = []
    product_results = {}
    started = time.perf_counter()
    process_started = time.process_time()
    device = torch.device("cuda")
    for product in PRODUCTS:
        r2_dir, w3_dir = r2_root / product, w3_root / product
        validation = read_json(r2_dir / "reconstruction_validation.local-only.json")
        initial = read_initial_state(r2_dir / "initial_state.local-only.json", r2)
        trigger_positions, trigger_count = read_trigger_positions(
            r2_root / "frozen_inputs.local-only.json", product, r2)
        if trigger_count != int(validation["frozen_trigger_count"]):
            raise RuntimeError(f"Frozen trigger count mismatch for {product}")
        events = read_r2_events(r2_dir / "feedback_updates.local-only.jsonl", r2)
        cap_events = read_bcap_events(w3_dir / "feedback_updates.local-only.jsonl", r2)
        disclosure_count = verify_feedback_timing(
            product=product, r2_dir=r2_dir, w3_dir=w3_dir,
            events=events, bcap_events=cap_events, r2=r2)
        bcap_manifest = read_json(w3_dir / "checkpoint_manifest.local-only.json")
        r2_by_q, bcap_by_q = verify_direct_snapshots(
            product=product, r2_root=r2_root, w3_root=w3_root,
            validation=validation, bcap_manifest=bcap_manifest,
            torch=torch, native=native, runner=runner, tmra=tmra, r2=r2)
        product_state_rows: list[dict[str, Any]] = []
        result = audit_or_score_product(
            phase="audit", product=product, r2_root=r2_root, w3_root=w3_root,
            data_root=args.data_root, local_root=local_root, validation=validation,
            bcap_manifest=bcap_manifest, initial=initial,
            trigger_positions=trigger_positions, events=events, bcap_events=cap_events,
            r2_by_q=r2_by_q, bcap_by_q=bcap_by_q, torch=torch, native=native,
            runner=runner, bcap_replay=bcap_replay, impl=impl, tmra=tmra, device=device,
            cfg=native.native_p0_config(), state_rows=product_state_rows)
        product_results[product] = result
        product_results[product]["verified_feedback_disclosures_after_group_seal"] = disclosure_count
        all_state_rows.extend(product_state_rows)
        print(json.dumps({"phase": "state_audit", "product": product,
                          "events": result["query_count"], "triggers": result["trigger_count"],
                          "states": result["state_count"], "status": "PASS"}), flush=True)
    lock_path = args.repo_root.resolve() / "docs/research_preparation/abmg_m1w4_r2_archive/ANALYSIS_LOCK.md"
    lock_sha = sha256_file(lock_path)
    receipt = {
        "schema": "abmg.m1w4_r2.state_recovery.v1", "status": "PASS",
        "analysis_lock_sha256": lock_sha,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_contract": "only existing R2/M1-W3 caches, fixed feedback receipts and checkpoints; no test prediction or evaluation truth",
        "product_results": product_results,
        "private_whitelist_sha256": read_json(local_root / "whitelist_freeze.local-only.json")["final_private_whitelist_sha256"],
        "direct_checkpoint_files_verified": sum(x["direct_r2_checkpoints_verified"] + x["direct_bcap_checkpoints_verified"] for x in product_results.values()),
        "state_rows_local_only": all_state_rows,
        "test_predictions_read": False, "test_truth_read": False,
        "mask_fields_decoded": 0, "type_fields_decoded": 0,
        "wall_seconds": time.perf_counter() - started,
        "process_cpu_seconds": time.process_time() - process_started,
        "resources": {"cpu": cpu_identity(), "python": sys.version,
                      "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                      "gpu": torch.cuda.get_device_name(0),
                      "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
                      "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                      "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
                      "process_rss_bytes": rss_bytes(),
                      "local_output_tree_bytes": sum(p.stat().st_size for p in local_root.rglob("*") if p.is_file()),
                      "free_bytes_after_audit": shutil.disk_usage(local_root).free},
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "process_rss_bytes": rss_bytes(),
    }
    write_json(local_root / "state_recovery.local-only.json", receipt)
    safe = {
        "schema": "abmg.m1w4_r2.state_coverage.v1", "status": "PASS",
        "products": {p: {"required_states": product_results[p]["state_count"],
                          "verified_events": product_results[p]["event_digests_verified"],
                          "verified_r2_direct_checkpoints": product_results[p]["direct_r2_checkpoints_verified"],
                          "verified_bcap_direct_checkpoints": product_results[p]["direct_bcap_checkpoints_verified"],
                          "trigger_count": product_results[p]["trigger_count"]}
                     for p in PRODUCTS},
        "direct_checkpoint_files_verified": receipt["direct_checkpoint_files_verified"],
        "test_predictions_read": False, "test_truth_read": False,
        "mask_fields_decoded": 0, "type_fields_decoded": 0,
    }
    write_json(local_root / "state_coverage.local-only.json", safe)
    print(json.dumps({"state_coverage": safe, "wall_seconds": receipt["wall_seconds"],
                      "gpu_peak_allocated_bytes": receipt["gpu_peak_allocated_bytes"]}, indent=2))


def calibrate_main(args: argparse.Namespace, r2: Any, native: Any, runner: Any,
                   bcap_replay: Any, torch: Any, impl: Any, tmra: Any, v02: Any) -> None:
    r2_root, w3_root, local_root = args.r2_root.resolve(), args.w3_root.resolve(), args.local_root.resolve()
    lock_path = args.repo_root.resolve() / "docs/research_preparation/abmg_m1w4_r2_archive/ANALYSIS_LOCK.md"
    lock_sha = sha256_file(lock_path)
    coverage = read_json(local_root / "state_coverage.local-only.json")
    recovery = read_json(local_root / "state_recovery.local-only.json")
    if coverage.get("status") != "PASS" or recovery.get("status") != "PASS" or recovery.get("analysis_lock_sha256") != lock_sha:
        raise RuntimeError("State recovery must PASS under the current frozen analysis lock before calibration scoring")
    feature_receipt = read_json(local_root / "feature_preparation_receipt.local-only.json")
    if feature_receipt.get("status") != "FEATURES_SEALED":
        raise RuntimeError("White-list feature preparation is not sealed")
    freeze = read_json(local_root / "whitelist_freeze.local-only.json")
    safe_qualification = read_json(local_root / "SAFE_QUALIFICATION_SUMMARY.local-only.json")
    if (freeze.get("status") != "FROZEN_PRE_SCORE"
            or freeze.get("final_private_whitelist_sha256") != recovery.get("private_whitelist_sha256")
            or safe_qualification.get("status") != "QUALIFIED_FOR_CALIBRATION"):
        raise RuntimeError("Calibration whitelist/qualification does not match the audited frozen state")
    for p in PRODUCTS:
        required = 114 if p == "porcelain_doll" else 112
        if int(coverage["products"][p]["required_states"]) != required:
            raise RuntimeError("Independent threshold-state coverage is incomplete")

    device = torch.device("cuda")
    cfg = native.native_p0_config()
    score_path = local_root / "calibration_scores.partial.local-only.jsonl"
    trajectory_path = local_root / "threshold_trajectory.partial.local-only.jsonl"
    if score_path.exists() or trajectory_path.exists():
        raise FileExistsError("Refusing to overwrite a prior partial calibration score run")
    score_path.write_bytes(b"")
    trajectory_path.write_bytes(b"")
    threshold_rows_all: list[dict[str, Any]] = []
    per_product = {}
    started = time.perf_counter()
    process_started = time.process_time()
    for product in PRODUCTS:
        r2_dir, w3_dir = r2_root / product, w3_root / product
        validation = read_json(r2_dir / "reconstruction_validation.local-only.json")
        initial = read_initial_state(r2_dir / "initial_state.local-only.json", r2)
        trigger_positions, _ = read_trigger_positions(r2_root / "frozen_inputs.local-only.json", product, r2)
        events = read_r2_events(r2_dir / "feedback_updates.local-only.jsonl", r2)
        cap_events = read_bcap_events(w3_dir / "feedback_updates.local-only.jsonl", r2)
        disclosure_count = verify_feedback_timing(
            product=product, r2_dir=r2_dir, w3_dir=w3_dir,
            events=events, bcap_events=cap_events, r2=r2)
        bcap_manifest = read_json(w3_dir / "checkpoint_manifest.local-only.json")
        r2_by_q, bcap_by_q = verify_direct_snapshots(
            product=product, r2_root=r2_root, w3_root=w3_root,
            validation=validation, bcap_manifest=bcap_manifest,
            torch=torch, native=native, runner=runner, tmra=tmra, r2=r2)
        view_index, features = build_calibration_view_index(
            local_root / "final_calibration_whitelist.local-only.json",
            local_root / product / "feature_cache" / "cache_manifest.local-only.json", product)
        local_threshold_rows: list[dict[str, Any]] = []
        # The scorer closure uses the same native implementation and local state.
        product_start = time.perf_counter()
        state_rows: list[dict[str, Any]] = []
        score_context = {"impl": impl}
        result = audit_or_score_product(
            phase="calibrate", product=product, r2_root=r2_root, w3_root=w3_root,
            data_root=args.data_root, local_root=local_root, validation=validation,
            bcap_manifest=bcap_manifest, initial=initial,
            trigger_positions=trigger_positions, events=events, bcap_events=cap_events,
            r2_by_q=r2_by_q, bcap_by_q=bcap_by_q, torch=torch, native=native,
            runner=runner, bcap_replay=bcap_replay, impl=impl, tmra=tmra,
            device=device, cfg=cfg, state_rows=state_rows,
            calibration_rows_path=score_path, calibration_view_index=view_index,
            calibration_features=features, threshold_rows=local_threshold_rows)
        threshold_rows_all.extend(local_threshold_rows)
        for row in local_threshold_rows:
            append_jsonl(trajectory_path, row)
        per_product[product] = {**result, "calibration_objects": len(view_index),
                                "calibration_states": len(local_threshold_rows),
                                "verified_feedback_disclosures_after_group_seal": disclosure_count,
                                "scoring_wall_seconds": time.perf_counter() - product_start}
        print(json.dumps({"phase": "calibration_product_complete", "product": product,
                          "states": len(local_threshold_rows), "objects": len(view_index),
                          "elapsed_seconds": per_product[product]["scoring_wall_seconds"]}), flush=True)

    # Seal calibration scores and thresholds before opening any test score stream.
    score_path_final = local_root / "calibration_scores.local-only.jsonl"
    trajectory_path_final = local_root / "threshold_trajectory.local-only.jsonl"
    os.replace(score_path, score_path_final)
    os.replace(trajectory_path, trajectory_path_final)
    trajectory_digest = sha256_file(trajectory_path_final)
    calibration_seal = {
        "schema": "abmg.m1w4_r2.calibration_seal.v1", "status": "SEALED_BEFORE_TEST_SCORES",
        "analysis_lock_sha256": lock_sha,
        "state_recovery_sha256": sha256_file(local_root / "state_recovery.local-only.json"),
        "private_whitelist_sha256": recovery["private_whitelist_sha256"],
        "calibration_scores_sha256": sha256_file(score_path_final),
        "threshold_trajectory_sha256": trajectory_digest,
        "products": per_product,
        "state_count_total": len(threshold_rows_all),
        "test_prediction_score_sources_read": False, "test_truth_read": False,
        "mask_fields_decoded": 0, "type_fields_decoded": 0,
        "wall_seconds": time.perf_counter() - started,
        "process_cpu_seconds": time.process_time() - process_started,
        "resources": {"cpu": cpu_identity(), "python": sys.version,
                      "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
                      "gpu": torch.cuda.get_device_name(0),
                      "gpu_total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
                      "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                      "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(0)),
                      "process_rss_bytes": rss_bytes(),
                      "calibration_feature_cache_bytes": sum(
                          (local_root / p / "feature_cache" / "calibration_features.npy").stat().st_size
                          for p in PRODUCTS),
                      "local_output_tree_bytes": sum(p.stat().st_size for p in local_root.rglob("*") if p.is_file()),
                      "free_bytes_after_calibration": shutil.disk_usage(local_root).free},
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "process_rss_bytes": rss_bytes(),
    }
    calibration_seal["seal_sha256"] = canonical_sha256(calibration_seal)
    write_json(local_root / "calibration_seal.local-only.json", calibration_seal)
    safe_trajectory = {
        "schema": "abmg.m1w4_r2.safe_threshold_trajectory.v1",
        "status": "SEALED_BEFORE_TEST_SCORES",
        "products": {},
        "test_prediction_score_sources_read": False,
        "test_truth_read": False,
    }
    for product in PRODUCTS:
        rows = [row for row in threshold_rows_all if row["product"] == product]
        safe_trajectory["products"][product] = {
            "normal_objects": rows[0]["sample_count"],
            "scoring_states": len(rows),
            "k_rank": rows[0]["k_1based"],
            "alpha": rows[0]["alpha"],
            "initial_thresholds": {arm: rows[0]["arms"][arm]["threshold_effective"] for arm in ARMS},
            "refresh_count": max(0, len(rows) - 1),
            "cap_refresh_frequency": {arm: sum(row["arms"][arm]["clip_direction"] != "NONE" for row in rows[1:]) for arm in ARMS},
            "mean_calibration_normal_exceedance_rate": {arm: float(np.mean([row["arms"][arm]["empirical_normal_exceedance_rate"] for row in rows])) for arm in ARMS},
            "final_thresholds": {arm: rows[-1]["arms"][arm]["threshold_effective"] for arm in ARMS},
        }
    write_json(local_root / "SAFE_THRESHOLD_TRAJECTORY.local-only.json", safe_trajectory)
    print(json.dumps({"phase": "calibration_sealed", "states": calibration_seal["state_count_total"],
                      "seal_sha256": calibration_seal["seal_sha256"],
                      "wall_seconds": calibration_seal["wall_seconds"]}, indent=2), flush=True)

    # Only after the calibration trajectory has a durable seal, read the already
    # sealed R2 and M1-W3 prediction scores and create new hard predictions.
    prediction_rows, source_receipts = build_test_predictions(
        r2_root=r2_root, w3_root=w3_root, local_root=local_root,
        trajectory_rows=threshold_rows_all, products=PRODUCTS, r2=r2)
    prediction_path = local_root / "sealed_predictions.local-only.jsonl"
    if prediction_path.exists():
        raise FileExistsError("Refusing to overwrite sealed prediction output")
    for row in prediction_rows:
        append_jsonl(prediction_path, row)
    prediction_seal = {
        "schema": "abmg.m1w4_r2.prediction_seal.v1", "status": "SEALED_BEFORE_TEST_TRUTH",
        "analysis_lock_sha256": lock_sha,
        "calibration_seal_sha256": calibration_seal["seal_sha256"],
        "prediction_rows_sha256": sha256_file(prediction_path),
        "prediction_rows": len(prediction_rows), "source_prediction_receipts": source_receipts,
        "products": {p: {"group_count": sum(x["product"] == p for x in prediction_rows),
                          "view_score_sources": {"B-cap": "M1-W3 sealed R2-cache replay", "B-mask-fixed": "R2 sealed predictions"}}
                     for p in PRODUCTS},
        "test_truth_read": False, "mask_fields_decoded": 0, "type_fields_decoded": 0,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    prediction_seal["seal_sha256"] = canonical_sha256(prediction_seal)
    write_json(local_root / "prediction_seal.local-only.json", prediction_seal)
    print(json.dumps({"phase": "predictions_sealed", "rows": len(prediction_rows),
                      "seal_sha256": prediction_seal["seal_sha256"], "test_truth_read": False}, indent=2))


def build_test_predictions(*, r2_root: Path, w3_root: Path, local_root: Path,
                           trajectory_rows: list[dict[str, Any]], products: tuple[str, ...],
                           r2: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    r2_global = read_json(r2_root / "global_seal.local-only.json")
    w3_global = read_json(w3_root / "global_seal.local-only.json")
    if (r2_global.get("status") != "SEALED_COMPLETE"
            or w3_global.get("status") != "SEALED_COMPLETE"
            or r2_global.get("all_products_and_arms_sealed_before_evaluation_labels") is not True
            or w3_global.get("all_product_predictions_sealed_before_evaluation_labels") is not True):
        raise RuntimeError("Existing test prediction sources are not globally sealed before labels")
    by_threshold: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for product in products:
        by_threshold[product] = defaultdict(list)
        for row in trajectory_rows:
            if row["product"] == product:
                by_threshold[product][int(row["effective_start_group_index"])].append(row)
    prediction_rows: list[dict[str, Any]] = []
    source_receipts: dict[str, Any] = {}
    for product in products:
        mask_path = r2_root / product / "sealed_predictions.jsonl"
        cap_path = w3_root / product / "sealed_predictions.local-only.jsonl"
        if not cap_path.is_file():
            cap_path = w3_root / product / "sealed_predictions.jsonl"
        mask_source_sha = sha256_file(mask_path)
        cap_source_sha = sha256_file(cap_path)
        expected_mask_sha = r2_global.get("products", {}).get(product, {}).get("prediction_sha256")
        expected_cap_sha = w3_global.get("products", {}).get(product, {}).get("prediction_sha256")
        if mask_source_sha != expected_mask_sha or cap_source_sha != expected_cap_sha:
            raise RuntimeError("Existing R2/M1-W3 sealed prediction source checksum mismatch")
        mask_rows = {}
        mask_count = 0
        with mask_path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = r2._object_selective_raw(
                    line, {"arm", "event_id", "group_id", "group_index", "camera_id", "score", "state_signature"})
                if row.get("arm") != "B-mask-fixed":
                    continue
                key = str(row["event_id"])
                if key in mask_rows:
                    raise RuntimeError("R2 B-mask-fixed sealed predictions duplicate an event")
                mask_rows[key] = row
                mask_count += 1
        cap_rows = {}
        with cap_path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = r2._object_selective_raw(
                    line, {"event_id", "group_id", "group_index", "camera_id", "score", "state_signature"})
                key = str(row["event_id"])
                if key in cap_rows:
                    raise RuntimeError("M1-W3 B-cap sealed predictions duplicate an event")
                cap_rows[key] = row
        if set(mask_rows) != set(cap_rows):
            raise RuntimeError("R2 B-mask-fixed and M1-W3 B-cap sealed view identities differ")
        groups: dict[int, dict[str, Any]] = {}
        for event_id, mask in mask_rows.items():
            cap = cap_rows[event_id]
            for field in ("group_id", "group_index", "camera_id"):
                if mask[field] != cap[field]:
                    raise RuntimeError("R2 and M1-W3 object/view identity mismatch")
            gi, cam = int(mask["group_index"]), int(mask["camera_id"])
            if cam not in range(1, 6):
                raise RuntimeError("Test score camera identity is outside C1-C5")
            group = groups.setdefault(gi, {"product": product, "group_id": str(mask["group_id"]),
                                           "group_index": gi, "views": {}})
            if group["group_id"] != str(mask["group_id"]) or cam in group["views"]:
                raise RuntimeError("Five-view group identity is conflicting or duplicated")
            group["views"][cam] = {"B-cap": float(cap["score"]),
                                   "B-mask-fixed": float(mask["score"]),
                                   "event_id": event_id}
        threshold_rows = sorted((row for row in trajectory_rows if row["product"] == product),
                                key=lambda x: int(x["effective_start_group_index"]))
        if not threshold_rows or threshold_rows[0]["effective_start_group_index"] != 0:
            raise RuntimeError("Independent threshold trajectory lacks its initial legal threshold")
        expected_groups = 758 if product == "porcelain_doll" else 757
        expected_views = 3790 if product == "porcelain_doll" else 3785
        if len(groups) != expected_groups or mask_count != expected_views or len(cap_rows) != expected_views:
            raise RuntimeError("Sealed test score stream has an unexpected frozen group/view count")
        current = {arm: float(threshold_rows[0]["arms"][arm]["threshold_effective"]) for arm in ARMS}
        update_i = 1
        for gi in sorted(groups):
            while (update_i < len(threshold_rows)
                   and int(threshold_rows[update_i]["effective_start_group_index"]) <= gi):
                current = {arm: float(threshold_rows[update_i]["arms"][arm]["threshold_effective"]) for arm in ARMS}
                update_i += 1
            group = groups[gi]
            if sorted(group["views"]) != [1, 2, 3, 4, 5]:
                raise RuntimeError("Test object is not a complete five-view group")
            for arm, source_rows in (("B-cap", cap_rows), ("B-mask-fixed", mask_rows)):
                signatures = {str(source_rows[group["views"][camera]["event_id"]]["state_signature"])
                              for camera in range(1, 6)}
                if len(signatures) != 1:
                    raise RuntimeError("Five views of one object were not scored under one frozen state")
            scores = {arm: max(group["views"][camera][arm] for camera in range(1, 6)) for arm in ARMS}
            first = group["views"][1]
            prediction_rows.append({
                "product": product, "group_id": group["group_id"], "group_index": int(gi),
                "view_event_ids": [group["views"][camera]["event_id"] for camera in range(1, 6)],
                "object_scores": scores,
                "thresholds": dict(current),
                "predictions": {arm: int(scores[arm] >= current[arm]) for arm in ARMS},
                "threshold_source_state_index": max(
                    i for i, t in enumerate(threshold_rows)
                    if int(t["effective_start_group_index"]) <= gi),
                "score_source_state_signature": {
                    "B-cap": str(cap_rows[first["event_id"]]["state_signature"]),
                    "B-mask-fixed": str(mask_rows[first["event_id"]]["state_signature"]),
                },
            })
        source_receipts[product] = {
            "r2_mask_prediction_sha256": mask_source_sha,
            "m1w3_cap_prediction_sha256": cap_source_sha,
            "mask_view_rows": mask_count, "cap_view_rows": len(cap_rows),
            "object_groups": len(groups),
        }
    return prediction_rows, source_receipts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("audit", "calibrate"), required=True)
    parser.add_argument("--r2-root", type=Path, required=True)
    parser.add_argument("--w3-root", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    if Path(sys.prefix).name.lower() != "torch":
        raise RuntimeError("M1-W4-R2 state recovery must use the authorized torch environment")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    repo_root = args.repo_root.resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.research_abmg.m1w1 import native_runtime as native
    from scripts.research_abmg.m1w2_r1 import run_m1w2_r1 as runner
    from scripts.research_abmg.m1w3 import replay_bcap as bcap_replay
    from scripts.research_abmg.m1w3 import bcap_engine
    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Authorized single CUDA GPU is unavailable")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090 Ti":
        raise RuntimeError("Unexpected CUDA device")
    native.VENDOR = args.vendor_root.resolve()
    native.verify_pinned_vendor()
    model = native.verify_model_artifacts()
    if (model["checkpoint_sha256"] != EXPECTED_CHECKPOINT
            or model["hub_source_tree_sha256"] != EXPECTED_HUB_TREE):
        raise RuntimeError("DINOv2 model artifacts differ from the frozen R2 configuration")
    impl, tmra, v02, backbone = native.load_legacy_modules(torch)
    del backbone
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(0)

    r2_root, w3_root = args.r2_root.resolve(), args.w3_root.resolve()
    r2_run = read_json(r2_root / "run_manifest.local-only.json")
    r2_global = read_json(r2_root / "global_seal.local-only.json")
    r2_cache = read_json(r2_root / "cache_validation.local-only.json")
    w3_run = read_json(w3_root / "run_manifest.local-only.json")
    w3_global = read_json(w3_root / "global_seal.local-only.json")
    if (r2_run.get("status") != "SEALED_COMPLETE" or r2_global.get("status") != "SEALED_COMPLETE"
            or r2_cache.get("status") != "PASS" or r2_cache.get("checkpoint_snapshots_restored") != 18
            or r2_run.get("type_fields_read") != 0 or r2_cache.get("type_fields_read") != 0
            or r2_cache.get("global_seal_sha256") != sha256_file(r2_root / "global_seal.local-only.json")):
        raise RuntimeError("Authorized R2 run/cache integrity receipts do not PASS")
    if w3_run.get("status") != "SEALED_COMPLETE" or w3_global.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("M1-W3 B-cap sealed replay receipt does not PASS")
    if args.phase == "audit":
        audit_main(args, runner, native, runner, bcap_replay, torch, impl, tmra, v02)
    else:
        calibrate_main(args, runner, native, runner, bcap_replay, torch, impl, tmra, v02)


if __name__ == "__main__":
    main()
