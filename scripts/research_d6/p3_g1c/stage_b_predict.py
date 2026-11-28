"""Label-free D-eval prediction stage, requiring frozen D-cal thresholds."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1c_common import ROOT, RUN, SNAPSHOT, read_csv, read_json, require, sha_file, write_csv, write_json

ARMS = {
    "G": ("g_distance", "g_anchor_label", None),
    "G+C": ("g_distance", "g_anchor_label", "g_confidence_gate_pass"),
    "L": ("l_distance", "l_anchor_label", None),
    "L+C": ("l_distance", "l_anchor_label", "l_confidence_gate_pass"),
}


def decide(row: dict[str, str], arm: str, threshold_record: dict) -> dict:
    distance_key, anchor_key, gate_key = ARMS[arm]
    if threshold_record["threshold_kind"] == "NEVER_REUSE":
        distance_pass = False
        confidence_pass = gate_key is None or int(row[gate_key]) == 1
        reuse = False
        reason = "never_reuse_calibration"
    else:
        threshold = float(threshold_record["threshold"])
        distance_pass = float(row[distance_key]) <= threshold
        confidence_pass = gate_key is None or int(row[gate_key]) == 1
        reuse = distance_pass and confidence_pass
        if reuse:
            reason = "reused_flipped" if int(row[anchor_key]) != int(row["h12_prediction"]) else "reused_same_label"
        elif not distance_pass and not confidence_pass:
            reason = "both_gates_rejected"
        elif not distance_pass:
            reason = "distance_rejected"
        else:
            reason = "confidence_rejected"
    return {"prediction": int(row[anchor_key]) if reuse else int(row["h12_prediction"]),
            "reuse": int(reuse), "distance_pass": int(distance_pass),
            "confidence_pass": int(confidence_pass), "reason": reason}


def run() -> dict:
    out = RUN / "stage_b_predictions.csv"
    seal_path = RUN / "stage_b_seal.json"
    require(not out.exists() and not seal_path.exists(), "STAGE_B_REFUSES_OVERWRITE")
    stage_a_path, stage_a_seal_path = RUN / "stage_a_predictions.csv", RUN / "stage_a_seal.json"
    cal_path = RUN / "calibration_r2/dcal_thresholds.json"
    require(stage_a_path.is_file() and stage_a_seal_path.is_file() and cal_path.is_file(), "STAGE_B_INPUT_MISSING")
    a_seal, calibration = read_json(stage_a_seal_path), read_json(cal_path)
    require(a_seal.get("status") == "SEALED_LABEL_FREE_PREDICTIONS"
            and sha_file(stage_a_path) == a_seal.get("stage_a_prediction_sha256"), "STAGE_B_STAGE_A_SEAL_INVALID")
    require(calibration.get("status") == "D_CALIBRATED" and calibration.get("support_ready") is True,
            "STAGE_B_CALIBRATION_NOT_READY")
    require(sha_file(HERE / "stage_a_predict.py") == a_seal.get("stage_a_code_sha256"),
            "STAGE_B_STAGE_A_CODE_CHANGED")
    queue_path = SNAPSHOT / "source_g1b/annotation_queue.csv"
    queue_sha = read_json(SNAPSHOT / "snapshot_manifest.json")["files"]["source_g1b/annotation_queue.csv"]["sha256"]
    require(sha_file(queue_path) == queue_sha, "STAGE_B_QUEUE_SNAPSHOT_SHA_MISMATCH")
    q = {r["opaque_image_id"]: r for r in read_csv(queue_path)
         if r["presentation_kind"] == "FIRST" and r["study_role"] == "P3_G1A_D_EVAL"}
    rows = [r for r in read_csv(stage_a_path) if r["study_role"] == "P3_G1A_D_EVAL"]
    require(len(rows) == 80 and len(q) == 80 and {r["opaque_image_id"] for r in rows} == set(q),
            "STAGE_B_D_EVAL_IDENTITY_SET_MISMATCH")

    output_rows = []
    for row in rows:
        queue_row = q[row["opaque_image_id"]]
        require(row["opaque_group_id"] == queue_row["opaque_group_id"]
                and row["product_slot"] == queue_row["product_slot"]
                and row["view"] == queue_row["view"], "STAGE_B_QUEUE_ROLE_MISMATCH")
        out_row = {k: row[k] for k in row}
        out_row["presentation_kind"] = "FIRST"
        out_row["first_presentation_id"] = queue_row["presentation_id"]
        for arm in ARMS:
            result = decide(row, arm, calibration["arm_thresholds"][arm])
            for key, value in result.items():
                out_row[f"{arm.replace('+', '_PLUS')}_{key}"] = value
        # The Never Reuse arm is an exact copy of H12 at every selected ID.
        out_row["never_reuse_prediction"] = int(row["h12_prediction"])
        output_rows.append(out_row)
    fields = list(output_rows[0].keys())
    write_csv(out, output_rows, fields)
    seal = {
        "schema": "lp.d6.p3.g1c.stage-b-seal.v1",
        "status": "SEALED_LABEL_FREE_D_EVAL_PREDICTIONS",
        "prediction_count": len(output_rows),
        "unique_development_groups": len({r["opaque_group_id"] for r in output_rows}),
        "unique_products": len({r["product_slot"] for r in output_rows}),
        "stage_a_prediction_sha256": sha_file(stage_a_path),
        "stage_a_seal_sha256": sha_file(stage_a_seal_path),
        "dcal_threshold_sha256": sha_file(cal_path),
        "dcal_curve_sha256": calibration["curve_sha256"],
        "queue_sha256": sha_file(queue_path),
        "prediction_sha256": sha_file(out),
        "code_sha256": sha_file(Path(__file__)),
        "deval_annotation_file_opened": False,
        "official_defect_types_read": False,
        "gt_masks_read": False,
        "never_reuse_equals_h12": all(int(r["never_reuse_prediction"]) == int(r["h12_prediction"]) for r in output_rows),
    }
    write_json(seal_path, seal)
    return seal


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, indent=2))
