"""Finalize source-exposure reconciliation and file-level integrity evidence."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1c_common import ROOT, RUN, SNAPSHOT, read_csv, read_json, require, sha_file, write_csv, write_json

G1B = ROOT / "outputs/research_d6/p3_g1b/run_20261121_01"
G1A = ROOT / "outputs/research_d6/p3_g1a/run_20261121_01"
REPLAY = ROOT / "outputs/research_d6/p2/correction_memory_replay/run_20261119_01"
E2A1 = ROOT / "outputs/research_d6/p2/e2a1"
E2B_RUN = ROOT / "outputs/research_d6/p2/e2b/r1_run_20261116_01"


def _source_for_snapshot(rel: str) -> Path:
    top, tail = rel.split("/", 1)
    if top == "source_g1b": return G1B / tail
    if top == "source_g1a": return G1A / tail
    if top == "source_x_replay": return REPLAY / tail
    if top == "source_e2a1": return ROOT / "outputs/research_d6/p2/e2a1" / tail
    if top == "source_e2b": return E2B_RUN / "trajectories/dinov2__G-Mean__X/learner/checkpoint_12" / tail.split("/", 1)[1]
    raise RuntimeError("UNKNOWN_SNAPSHOT_SOURCE")


def _validate_correction_revisions() -> dict:
    output = RUN / "correction_revision_integrity.json"
    require(not output.exists(), "CORRECTION_REVISION_REPORT_EXISTS")
    by_role = {}
    for role in ("D-cal", "D-eval"):
        anns = {r["presentation_id"]: r for r in read_csv(SNAPSHOT / f"source_g1b/{role}/annotations.csv")}
        log = [json.loads(line) for line in (SNAPSHOT / f"source_g1b/{role}/annotation_corrections.jsonl").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        per_pid = defaultdict(list)
        local_mismatch = identity_mismatch = current_behind = 0
        for item in log:
            pid = item.get("presentation_id")
            prev, new = item.get("previous_record", {}), item.get("new_record", {})
            if int(item.get("revision_to", -1)) != int(item.get("revision_from", -2)) + 1:
                local_mismatch += 1
            if int(prev.get("annotation_revision", -1)) != int(item.get("revision_from", -2)):
                local_mismatch += 1
            if int(new.get("annotation_revision", -1)) != int(item.get("revision_to", -2)):
                local_mismatch += 1
            if pid not in anns or any(rec.get("presentation_id") != pid for rec in (prev, new)):
                identity_mismatch += 1
            elif int(anns[pid]["annotation_revision"]) < int(item.get("revision_to", -1)):
                current_behind += 1
            per_pid[pid].append(item)
        revision_gaps = 0
        multiple_revisions = 0
        for pid, items in per_pid.items():
            items.sort(key=lambda x: (x.get("recorded_at_utc", ""), int(x.get("revision_from", -1))))
            if len(items) > 1:
                multiple_revisions += 1
            revision_gaps += sum(int(a["revision_to"]) != int(b["revision_from"]) for a, b in zip(items, items[1:]))
        by_role[role] = {"log_entries": len(log), "presentations_with_logged_revisions": len(per_pid),
            "presentations_with_multiple_logged_revisions": multiple_revisions,
            "noncontiguous_links_between_logged_changes": revision_gaps,
            "entry_local_revision_mismatches": local_mismatch,
            "presentation_identity_mismatches": identity_mismatch,
            "current_annotation_revision_behind_log": current_behind}
    code_hash = sha_file(ROOT / "scripts/research_d6/p3_g1b/annotate.py")
    receipt = read_json(G1B / "input_freeze_receipt.json")
    require(code_hash == receipt["code_sha256"]["scripts/research_d6/p3_g1b/annotate.py"],
            "G1B_ANNOTATOR_CODE_HASH_MISMATCH")
    summary = {"schema": "lp.d6.p3.g1c.correction-revision-integrity.v1", "by_role": by_role,
        "annotator_code_sha256": code_hash,
        "interpretation": "A missing consecutive log link can result from an unchanged save incrementing annotation_revision without a correction-log entry; the correction log records changed saved fields, not every save or unrecorded subjective judgment."}
    write_json(output, summary)
    return summary


def _write_exposure_reconciliation() -> dict:
    output = RUN / "exposure_reconciliation.csv"
    require(not output.exists(), "EXPOSURE_RECONCILIATION_EXISTS")
    mapping = {r["opaque_image_id"]: r for r in read_csv(SNAPSHOT / "source_g1b/image_mapping.csv")}
    ledger = {r["opaque_image_id"]: r for r in read_csv(SNAPSHOT / "source_g1b/exposure_ledger.csv")}
    queue = read_csv(SNAPSHOT / "source_g1b/annotation_queue.csv")
    timing = read_json(SNAPSHOT / "source_g1b/session_timing.json")["presentations"]
    annotations = {}
    for role in ("D-cal", "D-eval"):
        for row in read_csv(SNAPSHOT / f"source_g1b/{role}/annotations.csv"):
            annotations[row["presentation_id"]] = row
    q_by_id = defaultdict(list)
    for row in queue: q_by_id[row["opaque_image_id"]].append(row)
    rows = []
    for image_id, m in mapping.items():
        old = ledger[image_id]
        presentations = q_by_id[image_id]
        complete_annotation_rows = sum(q["presentation_id"] in annotations for q in presentations)
        complete_timing_rows = sum(q["presentation_id"] in timing for q in presentations)
        rows.append({"opaque_image_id": image_id, "opaque_group_id": m["opaque_group_id"],
            "product": m["product"], "study_role": m["study_role"], "view": m["view"],
            "source_sha256": m["source_sha256"], "g1a_exposure_status": old["new_study_exposure_status"],
            "g1b_ledger_human_status": old["g1b_human_presentation_status"],
            "queue_presentation_count": len(presentations), "completed_annotation_rows": complete_annotation_rows,
            "timing_records": complete_timing_rows,
            "observed_g1b_presentation": int(complete_annotation_rows == len(presentations) and complete_timing_rows == len(presentations)),
            "g1c_development_exposure_status": "NEW_STUDY_DEV_EXPOSED_AND_ANNOTATED",
            "d_conf_exclusion_required": 1,
            "old_protected_intersection": old["old_protected_intersection"]})
    require(len(rows) == 120 and all(r["observed_g1b_presentation"] for r in rows),
            "G1B_EXPOSURE_RECONCILIATION_INCOMPLETE")
    require(len({r["source_sha256"] for r in rows}) == 120 and len({r["opaque_image_id"] for r in rows}) == 120,
            "SELECTED_SOURCE_EXACT_DUPLICATE_FOUND")
    fields = list(rows[0])
    write_csv(output, rows, fields)
    return {"rows": len(rows), "source_sha_unique": len({r["source_sha256"] for r in rows}),
        "g1a_exposure_values": dict(Counter(r["g1a_exposure_status"] for r in rows)),
        "g1b_ledger_human_values": dict(Counter(r["g1b_ledger_human_status"] for r in rows)),
        "observed_g1b_presentation_values": dict(Counter(r["observed_g1b_presentation"] for r in rows)),
        "old_protected_intersection_values": dict(Counter(r["old_protected_intersection"] for r in rows)),
        "d_conf_exclusion_required_for_all": all(r["d_conf_exclusion_required"] == 1 for r in rows)}


def run() -> dict:
    result_path = RUN / "final_integrity_manifest.json"
    require(not result_path.exists(), "FINAL_INTEGRITY_MANIFEST_EXISTS")
    snapshot_manifest = read_json(SNAPSHOT / "snapshot_manifest.json")
    source_unchanged, source_changed = 0, []
    for rel, record in snapshot_manifest["files"].items():
        source = _source_for_snapshot(rel)
        if sha_file(source) == record["sha256"]: source_unchanged += 1
        else: source_changed.append(rel)
    require(not source_changed, "ORIGINAL_INPUT_CHANGED_AFTER_SNAPSHOT")
    correction = _validate_correction_revisions()
    exposure = _write_exposure_reconciliation()
    process = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True)
    branch = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True, check=True)
    evaluation_dir = RUN / "evaluation_r4"
    files = {}
    for p in sorted(RUN.rglob("*")):
        if p.is_file() and p != result_path:
            files[str(p.relative_to(RUN)).replace("\\", "/")] = {"sha256": sha_file(p), "bytes": p.stat().st_size}
    scripts = sorted((ROOT / "scripts/research_d6/p3_g1c").glob("*.py"))
    test_file = ROOT / "tests/research_d6/test_p3_g1c_negative_control.py"
    scripts_sha = {str(p.relative_to(ROOT)).replace("\\", "/"): sha_file(p) for p in scripts}
    scripts_sha[str(test_file.relative_to(ROOT)).replace("\\", "/")] = sha_file(test_file)
    summary = {
        "schema": "lp.d6.p3.g1c.final-integrity-manifest.v1",
        "status": "G1C_COMPLETE_DEV",
        "branch": branch.stdout.strip(),
        "head": process.stdout.strip(),
        "expected_head": "c47c3b42b981eb66ca9331ac3853e977c86e5425",
        "head_matches_expected": process.stdout.strip() == "c47c3b42b981eb66ca9331ac3853e977c86e5425",
        "snapshot_manifest_sha256": sha_file(SNAPSHOT / "snapshot_manifest.json"),
        "original_snapshot_files_unchanged": source_unchanged,
        "original_snapshot_files_changed": source_changed,
        "stage_a_prediction_sha256": sha_file(RUN / "stage_a_predictions.csv"),
        "stage_a_seal_sha256": sha_file(RUN / "stage_a_seal.json"),
        "dcal_threshold_sha256": sha_file(RUN / "calibration_r2/dcal_thresholds.json"),
        "dcal_curve_sha256": sha_file(RUN / "calibration_r2/dcal_threshold_candidates.csv"),
        "stage_b_prediction_sha256": sha_file(RUN / "stage_b_predictions.csv"),
        "stage_b_seal_sha256": sha_file(RUN / "stage_b_seal.json"),
        "final_evaluation_summary_sha256": sha_file(evaluation_dir / "evaluation_summary.json"),
        "final_evaluation_artifact_hashes": {str(p.relative_to(RUN)).replace("\\", "/"): sha_file(p)
            for p in sorted(evaluation_dir.iterdir()) if p.is_file()},
        "exposure_reconciliation": exposure,
        "correction_revision_integrity": correction,
        "superseded_attempts": {
            "calibration_attempt_1": {"files": ["dcal_thresholds.json", "dcal_threshold_candidates.csv"],
                "reason": "CSV numeric fields were compared as strings in H12 support counts; retained but not used by Stage B."},
            "evaluation_r1": {"reason": "Stopped on an internal evaluation aggregation error before producing result artifacts."},
            "evaluation_r2_r3": {"reason": "Superseded metadata-only corrections; scientific predictions and metrics remained unchanged."},
        },
        "code_sha256": scripts_sha,
        "private_run_files": files,
        "no_model_training_feature_extraction_gpu_or_image_opened_in_g1c": True,
        "d_conf_or_sealed_hold_accessed": False,
        "old_protected_intersection": "UNKNOWN",
    }
    write_json(result_path, summary)
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "branch": result["branch"], "head": result["head"],
        "original_snapshot_files_unchanged": result["original_snapshot_files_unchanged"],
        "exposure_reconciliation": result["exposure_reconciliation"],
        "correction_revision_integrity": result["correction_revision_integrity"],
        "stage_a_prediction_sha256": result["stage_a_prediction_sha256"],
        "stage_b_prediction_sha256": result["stage_b_prediction_sha256"]}, indent=2))
