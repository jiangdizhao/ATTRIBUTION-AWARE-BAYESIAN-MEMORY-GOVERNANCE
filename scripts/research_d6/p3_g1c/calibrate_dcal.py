"""D-cal-only threshold calibration. Requires an immutable Stage-A seal."""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1c_common import ROOT, RUN, SNAPSHOT, read_csv, read_json, require, sha_file, verify_manifest_files, write_csv, write_json

STATES = {"present": 1, "absent_assessable": 0, "unobservable_or_uncertain": None, "not_applicable": None}
ARMS = {
    "G": ("g_distance", "g_anchor_label", None),
    "G+C": ("g_distance", "g_anchor_label", "g_confidence_gate_pass"),
    "L": ("l_distance", "l_anchor_label", None),
    "L+C": ("l_distance", "l_anchor_label", "l_confidence_gate_pass"),
}


def group_rates(rows: list[dict], prediction_key: str) -> tuple[float | None, float | None, dict]:
    by_product: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["y"] in (0, 1):
            by_product[row["product"]][row["opaque_group_id"]].append(row)
    product_rates = {}
    for product, groups in by_product.items():
        rep, harm = [], []
        group_data = {}
        for group, values in groups.items():
            h_wrong = [r for r in values if r["h12_prediction"] != r["y"]]
            h_right = [r for r in values if r["h12_prediction"] == r["y"]]
            repaired = sum(r[prediction_key] == r["y"] and r["h12_prediction"] != r["y"] for r in values)
            harmed = sum(r[prediction_key] != r["y"] and r["h12_prediction"] == r["y"] for r in values)
            rr = repaired / len(h_wrong) if h_wrong else None
            hr = harmed / len(h_right) if h_right else None
            if rr is not None: rep.append(rr)
            if hr is not None: harm.append(hr)
            group_data[group] = {"h_wrong": len(h_wrong), "h_correct": len(h_right),
                                 "repaired": repaired, "harmed": harmed,
                                 "repair_rate": rr, "harm_rate": hr}
        product_rates[product] = {
            "repair_rate": sum(rep) / len(rep) if rep else None,
            "harm_rate": sum(harm) / len(harm) if harm else None,
            "repair_groups": len(rep), "harm_groups": len(harm), "groups": group_data,
        }
    pr = [x["repair_rate"] for x in product_rates.values() if x["repair_rate"] is not None]
    ph = [x["harm_rate"] for x in product_rates.values() if x["harm_rate"] is not None]
    return (sum(pr) / len(pr) if pr else None, sum(ph) / len(ph) if ph else None, product_rates)


def apply_threshold(rows: list[dict], distance_key: str, anchor_key: str, gate_key: str | None,
                    threshold: float | None) -> list[dict]:
    result = []
    for row in rows:
        if threshold is None:
            reuse = False
        else:
            reuse = float(row[distance_key]) <= threshold and (gate_key is None or int(row[gate_key]) == 1)
        result.append({**row, "candidate_prediction": int(row[anchor_key]) if reuse else int(row["h12_prediction"])})
    return result


def run() -> dict:
    cal_dir = RUN / "calibration_r2"
    thresholds_path = cal_dir / "dcal_thresholds.json"
    curve_path = cal_dir / "dcal_threshold_candidates.csv"
    require(not cal_dir.exists(), "DCAL_R2_REFUSES_OVERWRITE")
    preflight = read_json(RUN / "preflight_summary.json")
    require(preflight.get("status") == "PREFLIGHT_PASS", "DCAL_PREFLIGHT_NOT_PASS")
    snapshot_manifest = read_json(SNAPSHOT / "snapshot_manifest.json")
    # Deliberately verify only shared and D-cal snapshot files. No D-eval label
    # file is opened or hashed in this process.
    dcal_paths = [
        "source_g1b/annotation_queue.csv", "source_g1b/input_freeze_receipt.json",
        "source_g1b/D-cal/annotations.csv", "source_g1b/D-cal/annotation_corrections.jsonl",
        "source_g1b/session_timing.json", "source_g1b/attribute_definition_card_v1_1.md",
        "source_g1b/annotation_operational_guide_v1_1.md", "source_g1b/annotation_protocol_addendum_v1.json",
        "source_g1a/development_roles.csv", "source_g1a/unlabeled_scores.csv",
    ]
    for rel in dcal_paths:
        expected = snapshot_manifest["files"][rel]["sha256"]
        require(sha_file(SNAPSHOT / rel) == expected, f"DCAL_SNAPSHOT_SHA_MISMATCH:{Path(rel).name}")
    stage_a_seal = read_json(RUN / "stage_a_seal.json")
    stage_a_path = RUN / "stage_a_predictions.csv"
    require(stage_a_seal.get("status") == "SEALED_LABEL_FREE_PREDICTIONS"
            and sha_file(stage_a_path) == stage_a_seal.get("stage_a_prediction_sha256"), "DCAL_STAGE_A_SEAL_INVALID")
    require(sha_file(HERE / "stage_a_predict.py") == stage_a_seal.get("stage_a_code_sha256"),
            "DCAL_STAGE_A_CODE_CHANGED_AFTER_SEAL")

    queue = read_csv(SNAPSHOT / "source_g1b/annotation_queue.csv")
    first = {r["opaque_image_id"]: r for r in queue if r["presentation_kind"] == "FIRST"
             and r["study_role"] == "P3_G1A_D_CAL"}
    require(len(first) == 40, "DCAL_FIRST_IMAGE_CARDINALITY")
    annotations = read_csv(SNAPSHOT / "source_g1b/D-cal/annotations.csv")
    ann_by_pid = {r["presentation_id"]: r for r in annotations}
    stage_a = [r for r in read_csv(stage_a_path) if r["study_role"] == "P3_G1A_D_CAL"]
    stage_by_id = {r["opaque_image_id"]: r for r in stage_a}
    require(len(stage_by_id) == 40 and set(stage_by_id) == set(first), "DCAL_ROLE_PREDICTION_SET_MISMATCH")
    joined = []
    for image_id, q in first.items():
        ann = ann_by_pid.get(q["presentation_id"])
        pred = stage_by_id[image_id]
        require(ann is not None and ann["opaque_image_id"] == image_id
                and ann["opaque_group_id"] == q["opaque_group_id"] and ann["study_role"] == q["study_role"],
                "DCAL_FIRST_ANNOTATION_IDENTITY_MISMATCH")
        state = ann["attribute_state"]
        require(state in STATES, "DCAL_FIRST_LABEL_STATE_INVALID")
        numeric_pred = {**pred,
            "h12_logit": float(pred["h12_logit"]),
            "h12_prediction": int(pred["h12_prediction"]),
            "g_anchor_label": int(pred["g_anchor_label"]),
            "g_distance": float(pred["g_distance"]),
            "g_confidence_gate_pass": int(pred["g_confidence_gate_pass"]),
            "l_anchor_label": int(pred["l_anchor_label"]),
            "l_distance": float(pred["l_distance"]),
            "l_confidence_gate_pass": int(pred["l_confidence_gate_pass"]),
        }
        joined.append({**numeric_pred, "product": ann["product"], "opaque_group_id": ann["opaque_group_id"],
                       "y": STATES[state], "state": state})
    product_support = {}
    for product in sorted({r["product"] for r in joined}):
        items = [r for r in joined if r["product"] == product]
        c = Counter(r["state"] for r in items)
        binary = [r for r in items if r["y"] in (0, 1)]
        wrong = sum(r["h12_prediction"] != r["y"] for r in binary)
        right = sum(r["h12_prediction"] == r["y"] for r in binary)
        product_support[product] = {"unique_views": len(items), "four_state": dict(c),
                                    "binary_n": len(binary), "present_n": sum(r["y"] == 1 for r in binary),
                                    "absent_n": sum(r["y"] == 0 for r in binary),
                                    "h12_wrong_n": wrong, "h12_correct_n": right,
                                    "registered_groups": len({r["opaque_group_id"] for r in items})}
    support_ready = len(product_support) == 2 and all(
        x["present_n"] > 0 and x["absent_n"] > 0 and x["h12_wrong_n"] > 0 and x["h12_correct_n"] > 0
        for x in product_support.values())

    curve_rows = []
    selected = {}
    for arm, (distance_key, anchor_key, gate_key) in ARMS.items():
        values = sorted({float(r[distance_key]) for r in joined if r["y"] in (0, 1)})
        candidates: list[float | None] = [None, *values]
        arm_candidates = []
        for threshold in candidates:
            pred_rows = apply_threshold(joined, distance_key, anchor_key, gate_key, threshold)
            repair_macro, harm_macro, product_rates = group_rates(pred_rows, "candidate_prediction")
            rec = {"arm": arm, "threshold_kind": "NEVER_REUSE" if threshold is None else "FINITE",
                   "threshold": "" if threshold is None else threshold,
                   "support_ready": int(support_ready), "product_equal_repair": repair_macro,
                   "product_equal_harm": harm_macro,
                   "within_product_group_equal": 1,
                   "product_details_json": json.dumps(product_rates, sort_keys=True, separators=(",", ":"))}
            curve_rows.append(rec)
            arm_candidates.append((threshold, repair_macro, harm_macro, product_rates))
        eligible = [(t, rr, hr, pr) for t, rr, hr, pr in arm_candidates
                    if support_ready and rr is not None and hr is not None and hr <= 0.05 + 1e-12]
        positive = [item for item in eligible if item[1] > 0.0]
        if not support_ready:
            selected[arm] = {"status": "BLOCKED_UNIDENTIFIABLE_DCAL_SUPPORT", "threshold_kind": None,
                             "threshold": None, "product_equal_repair": None, "product_equal_harm": None}
        elif not positive:
            never = next(x for x in eligible if x[0] is None)
            selected[arm] = {"status": "CALIBRATED_NEVER_REUSE_NO_POSITIVE_REPAIR", "threshold_kind": "NEVER_REUSE",
                             "threshold": None, "product_equal_repair": never[1], "product_equal_harm": never[2],
                             "product_details": never[3]}
        else:
            chosen = sorted(positive, key=lambda x: (-x[1], x[2], x[0]))[0]
            selected[arm] = {"status": "CALIBRATED", "threshold_kind": "FINITE", "threshold": chosen[0],
                             "product_equal_repair": chosen[1], "product_equal_harm": chosen[2],
                             "product_details": chosen[3]}

    cal_dir.mkdir(parents=True, exist_ok=False)
    write_csv(curve_path, curve_rows, ["arm", "threshold_kind", "threshold", "support_ready",
              "product_equal_repair", "product_equal_harm", "within_product_group_equal", "product_details_json"])
    result = {
        "schema": "lp.d6.p3.g1c.dcal-calibration.v1",
        "status": "D_CALIBRATED" if support_ready else "D_CAL_SUPPORT_INCONCLUSIVE",
        "calibration_target": "maximize product-equal repair subject to product-equal harm <= 0.05",
        "within_product_aggregation": "equal mean across registered groups with defined rate",
        "tie_break": "higher repair, then lower harm, then lower finite distance; no positive repair => NEVER_REUSE",
        "labels_used": "registered FIRST presentation per unique D-cal image; uncertain/not-applicable excluded from binary denominators",
        "dcal_unique_views": len(joined),
        "dcal_products": product_support,
        "support_ready": support_ready,
        "confidence_gate_cutoff_from_old_X_query_events": stage_a_seal["confidence_gate_abs_h_logit_median"],
        "arm_thresholds": selected,
        "curve_candidate_count": len(curve_rows),
        "curve_sha256": sha_file(curve_path),
        "stage_a_prediction_sha256": stage_a_seal["stage_a_prediction_sha256"],
        "snapshot_manifest_sha256": sha_file(SNAPSHOT / "snapshot_manifest.json"),
        "dcal_annotation_sha256": sha_file(SNAPSHOT / "source_g1b/D-cal/annotations.csv"),
        "dcal_queue_sha256": sha_file(SNAPSHOT / "source_g1b/annotation_queue.csv"),
        "stage_a_predictions_sealed_before_dcal_labels_read": True,
        "deval_label_file_opened": False,
        "calibration_code_sha256": sha_file(Path(__file__)),
        "supersedes_invalid_attempt": {
            "file": str(RUN / "dcal_thresholds.json"),
            "sha256": sha_file(RUN / "dcal_thresholds.json"),
            "reason": "Initial implementation compared CSV numeric fields as strings in support counts; those output files are retained and excluded from all decisions."
        } if (RUN / "dcal_thresholds.json").exists() else None,
    }
    write_json(thresholds_path, result)
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "support_ready": result["support_ready"],
                      "dcal_products": result["dcal_products"], "arm_thresholds": result["arm_thresholds"],
                      "candidate_count": result["curve_candidate_count"],
                      "stage_a_prediction_sha256": result["stage_a_prediction_sha256"]}, indent=2))
