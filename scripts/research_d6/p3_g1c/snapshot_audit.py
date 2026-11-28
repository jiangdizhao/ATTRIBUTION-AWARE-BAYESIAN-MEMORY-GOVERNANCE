"""Freeze and structurally audit the completed G1B annotations.

This process may read annotation content for identity/schema/completion checks.
It is intentionally separate from stage_a_predict.py; Stage A has no path to
these snapshot files.
"""
from __future__ import annotations

import json
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1c_common import ROOT, RUN, SNAPSHOT, read_csv, read_json, require, sha_file, write_json

G1B = ROOT / "outputs/research_d6/p3_g1b/run_20261121_01"
G1A = ROOT / "outputs/research_d6/p3_g1a/run_20261121_01"
REPLAY = ROOT / "outputs/research_d6/p2/correction_memory_replay/run_20261119_01"
E2B = ROOT / "outputs/research_d6/p2/e2b/r1_run_20261116_01"
E2A1 = ROOT / "outputs/research_d6/p2/e2a1"

COPY_SOURCES = {
    "source_g1b/annotation_queue.csv": G1B / "annotation_queue.csv",
    "source_g1b/image_mapping.csv": G1B / "image_mapping.csv",
    "source_g1b/exposure_ledger.csv": G1B / "exposure_ledger.csv",
    "source_g1b/input_freeze_receipt.json": G1B / "input_freeze_receipt.json",
    "source_g1b/annotation_authorization.json": G1B / "annotation_authorization.json",
    "source_g1b/blind_repeat_groups.csv": G1B / "blind_repeat_groups.csv",
    "source_g1b/blind_repeat_mapping.csv": G1B / "blind_repeat_mapping.csv",
    "source_g1b/attribute_definition_card_v1_1.md": G1B / "attribute_definition_card_v1_1.md",
    "source_g1b/annotation_operational_guide_v1_1.md": G1B / "annotation_operational_guide_v1_1.md",
    "source_g1b/annotation_protocol_addendum_v1.json": G1B / "annotation_protocol_addendum_v1.json",
    "source_g1b/session_timing.json": G1B / "session_timing.json",
    "source_g1b/D-cal/annotations.csv": G1B / "D-cal/annotations.csv",
    "source_g1b/D-cal/annotation_corrections.jsonl": G1B / "D-cal/annotation_corrections.jsonl",
    "source_g1b/D-eval/annotations.csv": G1B / "D-eval/annotations.csv",
    "source_g1b/D-eval/annotation_corrections.jsonl": G1B / "D-eval/annotation_corrections.jsonl",
    "source_g1a/authorized_images.csv": G1A / "authorized_images.csv",
    "source_g1a/development_roles.csv": G1A / "development_roles.csv",
    "source_g1a/exposure_ledger.csv": G1A / "exposure_ledger.csv",
    "source_g1a/final_execution_receipt.json": G1A / "final_execution_receipt.json",
    "source_g1a/run_summary.json": G1A / "run_summary.json",
    "source_g1a/selection_summary.json": G1A / "selection_summary.json",
    "source_g1a/stress_selection.csv": G1A / "stress_selection.csv",
    "source_g1a/unlabeled_scores.csv": G1A / "unlabeled_scores.csv",
    "source_g1a/history/history_validation.json": G1A / "history/history_validation.json",
    "source_g1a/history/h12_theta.npy": G1A / "history/h12_theta.npy",
    "source_g1a/history/anchor_features.npz": G1A / "history/anchor_features.npz",
    "source_x_replay/event_anchors.csv": REPLAY / "event_anchors.csv",
    "source_x_replay/unscored_predictions.csv": REPLAY / "unscored_predictions.csv",
    "source_e2a1/dinov2/feature_manifest.csv": E2A1 / "dinov2/feature_manifest.csv",
    "source_e2a1/registered_input_manifest.csv": E2A1 / "registered_input_manifest.csv",
    "source_e2b/checkpoint_12/record.json": E2B / "trajectories/dinov2__G-Mean__X/learner/checkpoint_12/record.json",
    "source_e2b/checkpoint_12/state.npz": E2B / "trajectories/dinov2__G-Mean__X/learner/checkpoint_12/state.npz",
}
STATES = {"present", "absent_assessable", "unobservable_or_uncertain", "not_applicable"}
ROLES = {"P3_G1A_D_CAL", "P3_G1A_D_EVAL"}


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def audit() -> dict:
    require(not (SNAPSHOT / "snapshot_manifest.json").exists(), "SNAPSHOT_ALREADY_EXISTS")
    for rel, source in COPY_SOURCES.items():
        require(source.is_file(), f"INPUT_MISSING:{rel}")

    freeze = read_json(G1B / "input_freeze_receipt.json")
    authorization = read_json(G1B / "annotation_authorization.json")
    require(authorization.get("status") == "APPROVED", "ANNOTATION_AUTHORIZATION_NOT_APPROVED")
    require(authorization.get("scope") == "G1B_D_CAL_AND_D_EVAL_MANUAL_PRESENTATION_ONLY",
            "ANNOTATION_AUTHORIZATION_SCOPE_MISMATCH")
    require(authorization.get("input_freeze_receipt_sha256") == sha_file(G1B / "input_freeze_receipt.json"),
            "AUTHORIZATION_RECEIPT_SHA_MISMATCH")
    require(freeze.get("queue", {}).get("annotation_queue_sha256") == sha_file(G1B / "annotation_queue.csv"),
            "FROZEN_QUEUE_SHA_MISMATCH")
    require(freeze.get("queue", {}).get("unique_images") == 120
            and freeze.get("queue", {}).get("total_presentations") == 144,
            "FROZEN_QUEUE_EXPECTED_CARDINALITY_MISMATCH")

    g1a_expect = freeze["g1a_input_sha256"]
    g1a_file_names = {
        "authorized_images.csv": "authorized_images.csv",
        "development_roles.csv": "development_roles.csv",
        "exposure_ledger.csv": "exposure_ledger.csv",
        "final_execution_receipt.json": "final_execution_receipt.json",
        "run_summary.json": "run_summary.json",
        "selection_summary.json": "selection_summary.json",
        "stress_selection.csv": "stress_selection.csv",
        "unlabeled_scores.csv": "unlabeled_scores.csv",
    }
    for receipt_name, file_name in g1a_file_names.items():
        require(sha_file(G1A / file_name) == g1a_expect[receipt_name], f"G1A_RECEIPT_SHA_MISMATCH:{file_name}")
    history = read_json(G1A / "history/history_validation.json")
    require(history.get("status") == "PASS" and history.get("checkpoint") == 12
            and history.get("historical_anchor_count") == 5 and history.get("anchor_positive") == 2
            and history.get("anchor_negative") == 3 and history.get("new_attribute_labels_read") is False
            and history.get("protected_storage_accessed") is False, "G1A_HISTORY_VALIDATION_NOT_PASS")
    theta = np.ascontiguousarray(np.load(G1A / "history/h12_theta.npy", allow_pickle=False), dtype=np.float64)
    theta_sha = __import__("hashlib").sha256(theta.tobytes()).hexdigest()
    require(theta_sha == history["h12_theta_sha256"], "H12_THETA_ARRAY_SHA_MISMATCH")
    h12_record_path = E2B / "trajectories/dinov2__G-Mean__X/learner/checkpoint_12/record.json"
    h12_state_path = E2B / "trajectories/dinov2__G-Mean__X/learner/checkpoint_12/state.npz"
    h12_record = read_json(h12_record_path)
    require(h12_record.get("record_sha256") == history["h12_record_sha256"], "H12_RECORD_IDENTITY_MISMATCH")
    require(sha_file(h12_state_path) == history["h12_state_npz_sha256"], "H12_STATE_SHA_MISMATCH")
    require(sha_file(E2A1 / "dinov2/feature_manifest.csv") == history["feature_manifest_sha256"],
            "E2A1_FEATURE_MANIFEST_SHA_MISMATCH")
    require(sha_file(E2A1 / "registered_input_manifest.csv") ==
            "820947acd834aad337f1c46587051f3f4f9bdee6b174dcc2c89de0bb43830e63", "E2A1_INPUT_MANIFEST_SHA_MISMATCH")

    queue = read_csv(G1B / "annotation_queue.csv")
    require(len(queue) == 144, "QUEUE_PRESENTATION_COUNT")
    q_by_pid = {r["presentation_id"]: r for r in queue}
    require(len(q_by_pid) == len(queue), "QUEUE_DUPLICATE_PRESENTATION_ID")
    require(len({r["opaque_image_id"] for r in queue}) == 120, "QUEUE_UNIQUE_IMAGE_COUNT")
    require(Counter(r["presentation_kind"] for r in queue) == Counter({"FIRST": 120, "REPEAT": 24}),
            "QUEUE_KIND_COUNTS")
    q_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in queue:
        require(r["study_role"] in ROLES, "QUEUE_ROLE_INVALID")
        q_by_image[r["opaque_image_id"]].append(r)
    repeat_before_first_order = 0
    for image_id, rows in q_by_image.items():
        firsts = [r for r in rows if r["presentation_kind"] == "FIRST"]
        require(len(firsts) == 1 and len(rows) in {1, 2}, "QUEUE_PER_IMAGE_REPEAT_CARDINALITY")
        for row in rows:
            require(row["product"] == firsts[0]["product"] and row["opaque_group_id"] == firsts[0]["opaque_group_id"]
                    and row["study_role"] == firsts[0]["study_role"] and row["view"] == firsts[0]["view"],
                    "QUEUE_REPEAT_IDENTITY_MISMATCH")
        repeats = [r for r in rows if r["presentation_kind"] == "REPEAT"]
        if repeats:
            require(repeats[0]["first_presentation_id"] == firsts[0]["presentation_id"],
                    "QUEUE_REPEAT_REFERENCE_MISMATCH")
            if int(repeats[0]["presentation_order"]) < int(firsts[0]["presentation_order"]):
                repeat_before_first_order += 1

    roles = read_csv(G1A / "development_roles.csv")
    role_by_id = {r["opaque_image_id"]: r for r in roles}
    require(len(roles) == 120 and len(role_by_id) == 120, "G1A_ROLE_CARDINALITY")
    for image_id, qrows in q_by_image.items():
        role = role_by_id.get(image_id)
        require(role is not None, "QUEUE_IMAGE_NOT_IN_FROZEN_G1A_ROLES")
        q = qrows[0]
        require(role["opaque_group_id"] == q["opaque_group_id"]
                and role["product_slot"] == q["product_slot"]
                and role["study_role"] == q["study_role"] and role["view"] == q["view"],
                "QUEUE_G1A_ROLE_IDENTITY_MISMATCH")

    timing = read_json(G1B / "session_timing.json").get("presentations", {})
    require(set(timing) == set(q_by_pid), "SESSION_TIMING_PRESENTATION_SET_MISMATCH")
    timing_exact = True
    for pid, record in timing.items():
        parse_time(record["first_displayed_utc"])
        require(float(record["elapsed_seconds"]) >= 0, "SESSION_TIMING_NEGATIVE_DURATION")

    annotation_counts = {}
    missing_rows = invalid_state_count = role_mismatch = duplicate_annotation_ids = invalid_timing_fields = 0
    revision_counts = Counter()
    annotation_maps = {}
    for role_name in ("D-cal", "D-eval"):
        rows = read_csv(G1B / role_name / "annotations.csv")
        annotation_maps[role_name] = {r["presentation_id"]: r for r in rows}
        duplicate_annotation_ids += len(rows) - len(annotation_maps[role_name])
        expected = {r["presentation_id"] for r in queue if r["study_role"] == ("P3_G1A_" + role_name.upper().replace("-", "_"))}
        missing_rows += len(expected - set(annotation_maps[role_name])) + len(set(annotation_maps[role_name]) - expected)
        for row in rows:
            q = q_by_pid.get(row["presentation_id"])
            if q is None or any(row.get(a) != q.get(b) for a, b in (("opaque_image_id", "opaque_image_id"),
                    ("opaque_group_id", "opaque_group_id"), ("product", "product"), ("study_role", "study_role"), ("view", "view"))):
                role_mismatch += 1
            if row.get("attribute_name") != "surface_abrasion_visible" or row.get("attribute_state") not in STATES:
                invalid_state_count += 1
            try:
                revision_counts[int(row.get("annotation_revision", ""))] += 1
                duration = float(row.get("cumulative_active_seconds", ""))
                if duration < 0:
                    invalid_timing_fields += 1
            except (ValueError, TypeError):
                invalid_timing_fields += 1
            recorded = timing.get(row["presentation_id"], {})
            if recorded and row.get("first_displayed_utc") != recorded.get("first_displayed_utc"):
                timing_exact = False
        expected_count = 58 if role_name == "D-cal" else 86
        require(len(rows) == expected_count, f"ANNOTATION_RECORD_COUNT:{role_name}")
        annotation_counts[role_name] = len(rows)

    corrections = {}
    correction_valid = True
    for role_name in ("D-cal", "D-eval"):
        rows = annotation_maps[role_name]
        log = []
        path = G1B / role_name / "annotation_corrections.jsonl"
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            log.append(obj)
            pid = obj.get("presentation_id")
            if pid not in rows or obj.get("new_record", {}).get("presentation_id") != pid:
                correction_valid = False
            if int(obj.get("revision_to", -1)) != int(obj.get("revision_from", -2)) + 1:
                correction_valid = False
        corrections[role_name] = len(log)

    require(duplicate_annotation_ids == 0, "ANNOTATION_DUPLICATE_PRESENTATION_ID")
    require(missing_rows == 0, f"ANNOTATION_ROW_SET_OR_FIELD_MISSING:{missing_rows}")
    require(invalid_state_count == 0, "ANNOTATION_ILLEGAL_OR_MISSING_STATE")
    require(role_mismatch == 0, "ANNOTATION_ROLE_OR_IDENTITY_MISMATCH")
    require(invalid_timing_fields == 0, "ANNOTATION_TIMING_OR_REVISION_FIELD_INVALID")
    require(correction_valid, "ANNOTATION_CORRECTION_LOG_INVALID")

    # Snapshot all source files only after preflight identity checks pass.
    SNAPSHOT.mkdir(parents=True, exist_ok=False)
    file_records = {}
    for rel, source in COPY_SOURCES.items():
        dest = SNAPSHOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        source_sha, copied_sha = sha_file(source), sha_file(dest)
        require(source_sha == copied_sha, f"SNAPSHOT_COPY_SHA_MISMATCH:{rel}")
        file_records[rel] = {"sha256": copied_sha, "bytes": dest.stat().st_size}
    manifest = {
        "schema": "lp.d6.p3.g1c.input-snapshot.v1",
        "created_utc": datetime.now().astimezone().isoformat(),
        "source_head": "c47c3b42b981eb66ca9331ac3853e977c86e5425",
        "source_branch": "stage3-eg-famar-execution",
        "files": file_records,
    }
    write_json(SNAPSHOT / "snapshot_manifest.json", manifest)
    summary = {
        "schema": "lp.d6.p3.g1c.preflight.v1",
        "status": "PREFLIGHT_PASS",
        "queue_unique_images": 120,
        "queue_presentations": 144,
        "queue_first": 120,
        "queue_repeat": 24,
        "dcal_annotation_presentations": annotation_counts["D-cal"],
        "deval_annotation_presentations": annotation_counts["D-eval"],
        "dcal_records_missing_or_extra": 0,
        "deval_records_missing_or_extra": 0,
        "illegal_or_missing_states": 0,
        "role_mismatches": 0,
        "duplicate_annotation_presentation_ids": 0,
        "correction_log_lines": corrections,
        "correction_log_structure_valid": correction_valid,
        "timing_records": len(timing),
        "timing_timestamps_match_annotation_rows": timing_exact,
        "repeat_before_first_in_registered_queue_order": repeat_before_first_order,
        "authorization_status": authorization["status"],
        "authorization_receipt_hash_matches": True,
        "historical_receipt_pre_annotation_status": freeze.get("status"),
        "old_protected_intersection": "UNKNOWN",
        "snapshot_file_count": len(file_records),
        "snapshot_manifest_sha256": sha_file(SNAPSHOT / "snapshot_manifest.json"),
        "operator_blinding_deviation": "A small number of D-cal raw rows were inadvertently displayed during schema inspection before Stage A; D-eval rows were not displayed. No scores or outcomes were available then and no labels are passed to Stage A.",
    }
    write_json(RUN / "preflight_summary.json", summary)
    return summary


if __name__ == "__main__":
    result = audit()
    print(json.dumps({k: v for k, v in result.items() if k != "operator_blinding_deviation"}, indent=2))
