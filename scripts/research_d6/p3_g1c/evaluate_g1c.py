"""Post-seal evaluator and annotation-quality audit for LP-D6-P3-G1C."""
from __future__ import annotations

import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from g1c_common import ROOT, RUN, SNAPSHOT, read_csv, read_json, require, sha_file, write_csv, write_json
from g1c_metrics import average_precision, confusion, group_equal_rate, rates_from_confusion, roc_auc

G1B = ROOT / "outputs/research_d6/p3_g1b/run_20261121_01"
EVAL_DIR = RUN / "evaluation_r4"
STATES = ("present", "absent_assessable", "unobservable_or_uncertain", "not_applicable")
TO_BINARY = {"present": 1, "absent_assessable": 0, "unobservable_or_uncertain": None, "not_applicable": None}
ARM_COLUMNS = {"G": "G_prediction", "G+C": "G_PLUSC_prediction", "L": "L_prediction", "L+C": "L_PLUSC_prediction"}
REUSE_COLUMNS = {"G": "G_reuse", "G+C": "G_PLUSC_reuse", "L": "L_reuse", "L+C": "L_PLUSC_reuse"}
REASON_COLUMNS = {"G": "G_reason", "G+C": "G_PLUSC_reason", "L": "L_reason", "L+C": "L_PLUSC_reason"}
DISTANCE_COLUMNS = {"G": "g_distance", "G+C": "g_distance", "L": "l_distance", "L+C": "l_distance"}


def _f(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _safe_time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _binary_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r["y"] in (0, 1)]


def _system_metrics(records: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    binary = _binary_rows(records)
    c = confusion(binary, "y", pred_key)
    rates = rates_from_confusion(c)
    h_wrong = sum(r["h12_prediction"] != r["y"] for r in binary)
    h_right = sum(r["h12_prediction"] == r["y"] for r in binary)
    repaired = sum(r["h12_prediction"] != r["y"] and r[pred_key] == r["y"] for r in binary)
    harmed = sum(r["h12_prediction"] == r["y"] and r[pred_key] != r["y"] for r in binary)
    repair_macro, repair_groups = group_equal_rate(
        binary, product_key="product", group_key="opaque_group_id",
        denominator=lambda r: r["h12_prediction"] != r["y"],
        numerator=lambda r: r["h12_prediction"] != r["y"] and r[pred_key] == r["y"])
    harm_macro, harm_groups = group_equal_rate(
        binary, product_key="product", group_key="opaque_group_id",
        denominator=lambda r: r["h12_prediction"] == r["y"],
        numerator=lambda r: r["h12_prediction"] == r["y"] and r[pred_key] != r["y"])
    return {
        "confusion": c, **rates,
        "micro_repair": {"n": repaired, "denominator": h_wrong, "rate": repaired / h_wrong if h_wrong else None},
        "micro_harm": {"n": harmed, "denominator": h_right, "rate": harmed / h_right if h_right else None},
        "group_equal_product_equal_repair": repair_macro,
        "group_equal_product_equal_harm": harm_macro,
        "repair_group_details": repair_groups,
        "harm_group_details": harm_groups,
        "net_correct_delta": (c["tp"] + c["tn"]) - sum(r["h12_prediction"] == r["y"] for r in binary),
        "correct_n": c["tp"] + c["tn"],
        "unique_groups": len({r["opaque_group_id"] for r in records}),
        "unique_products": len({r["product"] for r in records}),
    }


def evaluate_binary_fixture(predictions: list[int], truth: list[int]) -> dict[str, Any]:
    """Small reusable evaluator function used by the synthetic negative control."""
    if len(predictions) != len(truth) or any(x not in (0, 1) for x in predictions + truth):
        raise ValueError("FIXTURE_CARDINALITY_OR_LABEL_INVALID")
    rows = [{"y": y, "p": p} for y, p in zip(truth, predictions)]
    c = confusion(rows, "y", "p")
    return {"confusion": c, **rates_from_confusion(c), "accuracy": (c["tp"] + c["tn"]) / len(rows)}


def _states_by_unique_role(queue: list[dict[str, str]], annotations: dict[str, dict[str, str]],
                           timing: dict[str, dict]) -> tuple[dict[str, dict], dict[str, dict], dict]:
    by_id: dict[str, list[dict]] = defaultdict(list)
    for q in queue:
        ann = annotations[q["presentation_id"]]
        require(ann["opaque_image_id"] == q["opaque_image_id"]
                and ann["opaque_group_id"] == q["opaque_group_id"]
                and ann["study_role"] == q["study_role"], "EVALUATOR_QUEUE_ANNOTATION_IDENTITY_MISMATCH")
        by_id[q["opaque_image_id"]].append({"queue": q, "annotation": ann,
            "displayed": _safe_time(timing[q["presentation_id"]]["first_displayed_utc"])})
    registered, chronological, details = {}, {}, {}
    for image_id, pair in by_id.items():
        first = [x for x in pair if x["queue"]["presentation_kind"] == "FIRST"]
        require(len(first) == 1, "EVALUATOR_REGISTERED_FIRST_CARDINALITY")
        registered[image_id] = first[0]["annotation"]
        chronological_item = min(pair, key=lambda x: (x["displayed"], int(x["queue"]["presentation_order"])))
        chronological[image_id] = chronological_item["annotation"]
        details[image_id] = {"registered_pid": first[0]["queue"]["presentation_id"],
            "chronological_pid": chronological_item["queue"]["presentation_id"],
            "registered_kind": first[0]["queue"]["presentation_kind"],
            "chronological_kind": chronological_item["queue"]["presentation_kind"],
            "registered_state": first[0]["annotation"]["attribute_state"],
            "chronological_state": chronological_item["annotation"]["attribute_state"],
            "registered_confidence": first[0]["annotation"]["confidence"],
            "chronological_confidence": chronological_item["annotation"]["confidence"],
            "registered_location_kind": first[0]["annotation"]["location_kind"],
            "registered_x": first[0]["annotation"]["point_x_normalized"],
            "registered_y": first[0]["annotation"]["point_y_normalized"],
            "chronological_location_kind": chronological_item["annotation"]["location_kind"],
            "chronological_x": chronological_item["annotation"]["point_x_normalized"],
            "chronological_y": chronological_item["annotation"]["point_y_normalized"],
            "product": first[0]["annotation"]["product"],
            "study_role": first[0]["annotation"]["study_role"],
            "opaque_group_id": first[0]["annotation"]["opaque_group_id"]}
    return registered, chronological, details


def _label_counts(records: list[dict]) -> list[dict]:
    groups = defaultdict(Counter)
    group_support = defaultdict(set)
    for r in records:
        for key in ((r["product"], r["study_role"], r["candidate_kind"]),
                    (r["product"], r["study_role"], "ALL_KIND"),
                    ("ALL_PRODUCT", r["study_role"], r["candidate_kind"])):
            groups[key][r["state"]] += 1
            group_support[key].add(r["opaque_group_id"])
    result = []
    for key, values in sorted(groups.items()):
        row = {"product": key[0], "study_role": key[1], "candidate_kind": key[2],
               "registered_groups": len(group_support[key]), "unique_views": sum(values.values())}
        row.update({state: values.get(state, 0) for state in STATES})
        result.append(row)
    return result


def _source_type(path_text: str) -> str:
    name = PureWindowsPath(path_text).name.upper()
    match = re.search(r"_(NG_[A-Z0-9]+|OK)_C[1-5](?:_|\.)", name)
    if match:
        return match.group(1)
    return "UNKNOWN"


def run() -> dict:
    result_path = EVAL_DIR / "evaluation_summary.json"
    require(not EVAL_DIR.exists(), "EVALUATION_REFUSES_OVERWRITE")
    preflight = read_json(RUN / "preflight_summary.json")
    snapshot_manifest = read_json(SNAPSHOT / "snapshot_manifest.json")
    stage_a_path, stage_a_seal_path = RUN / "stage_a_predictions.csv", RUN / "stage_a_seal.json"
    stage_b_path, stage_b_seal_path = RUN / "stage_b_predictions.csv", RUN / "stage_b_seal.json"
    cal_path = RUN / "calibration_r2/dcal_thresholds.json"
    a_seal, b_seal, calibration = read_json(stage_a_seal_path), read_json(stage_b_seal_path), read_json(cal_path)
    require(preflight.get("status") == "PREFLIGHT_PASS", "EVALUATION_PREFLIGHT_INVALID")
    require(a_seal.get("status") == "SEALED_LABEL_FREE_PREDICTIONS"
            and sha_file(stage_a_path) == a_seal.get("stage_a_prediction_sha256"), "EVALUATION_STAGE_A_SEAL_FAILED")
    require(b_seal.get("status") == "SEALED_LABEL_FREE_D_EVAL_PREDICTIONS"
            and sha_file(stage_b_path) == b_seal.get("prediction_sha256"), "EVALUATION_STAGE_B_SEAL_FAILED")
    require(sha_file(stage_a_path) == b_seal.get("stage_a_prediction_sha256"), "EVALUATION_STAGE_A_LINK_FAILED")
    require(sha_file(cal_path) == b_seal.get("dcal_threshold_sha256"), "EVALUATION_DCAL_LINK_FAILED")
    require(sha_file(HERE / "stage_b_predict.py") == b_seal.get("code_sha256"), "EVALUATION_STAGE_B_CODE_CHANGED")
    for rel in ("source_g1b/annotation_queue.csv", "source_g1b/session_timing.json",
                "source_g1b/D-eval/annotations.csv", "source_g1b/D-eval/annotation_corrections.jsonl",
                "source_g1b/image_mapping.csv"):
        require(sha_file(SNAPSHOT / rel) == snapshot_manifest["files"][rel]["sha256"],
                f"EVALUATION_SNAPSHOT_SHA_MISMATCH:{Path(rel).name}")
    EVAL_DIR.mkdir(parents=True, exist_ok=False)

    queue = read_csv(SNAPSHOT / "source_g1b/annotation_queue.csv")
    timing = read_json(SNAPSHOT / "source_g1b/session_timing.json")["presentations"]
    annotations = read_csv(SNAPSHOT / "source_g1b/D-eval/annotations.csv")
    ann_by_pid = {r["presentation_id"]: r for r in annotations}
    require(len(ann_by_pid) == 86, "EVALUATION_D_EVAL_RECORD_COUNT")
    first_labels, chrono_labels, chrono_detail = _states_by_unique_role(
        [q for q in queue if q["study_role"] == "P3_G1A_D_EVAL"], ann_by_pid, timing)
    pred_rows = read_csv(stage_b_path)
    pred_by_id = {r["opaque_image_id"]: r for r in pred_rows}
    require(len(pred_by_id) == 80 and set(pred_by_id) == set(first_labels), "EVALUATION_D_EVAL_UNIQUE_ID_SET")
    records = []
    for image_id, ann in first_labels.items():
        pred = pred_by_id[image_id]
        state = ann["attribute_state"]
        require(state in TO_BINARY, "EVALUATION_STATE_INVALID")
        row = {**pred, "product": ann["product"], "product_slot_name": ann["product"],
               "study_role": ann["study_role"], "state": state, "y": TO_BINARY[state],
               "confidence": ann["confidence"], "notes": ann["notes"],
               "first_displayed_utc": ann["first_displayed_utc"],
               "last_saved_utc": ann["last_saved_utc"],
               "cumulative_active_seconds": float(ann["cumulative_active_seconds"]),
               "location_kind": ann["location_kind"], "point_x_normalized": ann["point_x_normalized"],
               "point_y_normalized": ann["point_y_normalized"]}
        for key in ("h12_prediction", "never_reuse_prediction", "G_prediction", "G_PLUSC_prediction",
                    "L_prediction", "L_PLUSC_prediction", "G_reuse", "G_PLUSC_reuse", "L_reuse", "L_PLUSC_reuse"):
            row[key] = int(row[key])
        row["h12_logit"] = float(row["h12_logit"])
        row["candidate_kind"] = pred["candidate_kind"]
        records.append(row)
    require(all(r["never_reuse_prediction"] == r["h12_prediction"] for r in records),
            "EVALUATION_NEVER_REUSE_DIFFERS_FROM_H12")

    # Private per-item predictions, labels and registered group results.
    item_fields = ["opaque_image_id", "opaque_group_id", "product", "study_role", "candidate_kind", "view",
        "state", "y", "confidence", "h12_logit", "h12_prediction", "never_reuse_prediction",
        "G_prediction", "G_PLUSC_prediction", "L_prediction", "L_PLUSC_prediction",
        "G_reuse", "G_PLUSC_reuse", "L_reuse", "L_PLUSC_reuse", "G_reason", "G_PLUSC_reason", "L_reason", "L_PLUSC_reason",
        "g_distance", "l_distance", "G_distance_pass", "G_PLUSC_distance_pass", "L_distance_pass", "L_PLUSC_distance_pass",
        "G_PLUSC_confidence_pass", "L_PLUSC_confidence_pass", "location_kind", "point_x_normalized", "point_y_normalized"]
    write_csv(EVAL_DIR / "item_evaluation.csv", records, item_fields)

    # Label-quality counts span registered FIRST records in both development
    # roles; model evaluation below remains restricted to D-eval.
    q_first_by_id = {q["opaque_image_id"]: q for q in queue if q["presentation_kind"] == "FIRST"}
    all_annotation_by_pid = {}
    for role_folder in ("D-cal", "D-eval"):
        for ann in read_csv(SNAPSHOT / f"source_g1b/{role_folder}/annotations.csv"):
            all_annotation_by_pid[ann["presentation_id"]] = ann
    all_first_records = []
    for image_id, q in q_first_by_id.items():
        ann = all_annotation_by_pid[q["presentation_id"]]
        all_first_records.append({"opaque_image_id": image_id, "opaque_group_id": q["opaque_group_id"],
            "product": ann["product"], "study_role": ann["study_role"],
            "candidate_kind": q["candidate_kind"], "state": ann["attribute_state"]})
    counts_rows = _label_counts(all_first_records)
    write_csv(EVAL_DIR / "support_counts.csv", counts_rows,
              ["product", "study_role", "candidate_kind", "registered_groups", "unique_views", *STATES])
    products = sorted({r["product"] for r in records})
    product_results = []
    system_names = {"H12": "h12_prediction", "Never Reuse": "never_reuse_prediction", **ARM_COLUMNS}
    for product in products:
        subset = [r for r in records if r["product"] == product]
        states = Counter(r["state"] for r in subset)
        binary = _binary_rows(subset)
        row = {"product": product, "registered_groups": len({r["opaque_group_id"] for r in subset}),
               "unique_views": len(subset), **{state: states.get(state, 0) for state in STATES}}
        for system, pred_key in system_names.items():
            m = _system_metrics(subset, pred_key)
            row[f"{system}_tp"] = m["confusion"]["tp"]
            row[f"{system}_tn"] = m["confusion"]["tn"]
            row[f"{system}_fp"] = m["confusion"]["fp"]
            row[f"{system}_fn"] = m["confusion"]["fn"]
            row[f"{system}_BA"] = m["ba"]
            row[f"{system}_FPR"] = m["fpr"]
            row[f"{system}_FNR"] = m["fnr"]
            if system != "H12" and system != "Never Reuse":
                row[f"{system}_repair_n"] = m["micro_repair"]["n"]
                row[f"{system}_repair_den"] = m["micro_repair"]["denominator"]
                row[f"{system}_harm_n"] = m["micro_harm"]["n"]
                row[f"{system}_harm_den"] = m["micro_harm"]["denominator"]
                row[f"{system}_net_correct"] = m["net_correct_delta"]
                reuse_col = REUSE_COLUMNS[system]
                row[f"{system}_reused_views"] = sum(r[reuse_col] for r in subset)
                row[f"{system}_coverage_all"] = sum(r[reuse_col] for r in subset) / len(subset) if subset else None
                row[f"{system}_coverage_binary"] = sum(r[reuse_col] for r in binary) / len(binary) if binary else None
        h_scores = [r["h12_logit"] for r in binary]
        h_labels = [int(r["y"]) for r in binary]
        row["H12_AP"] = average_precision(h_scores, h_labels)
        row["H12_AUROC"] = roc_auc(h_scores, h_labels)
        product_results.append(row)
    product_fields = list(dict.fromkeys(k for row in product_results for k in row))
    write_csv(EVAL_DIR / "product_metrics.csv", product_results, product_fields)

    # Representative/stress layer and per-registered-group outcomes.
    role_results = []
    for candidate_kind in sorted({r["candidate_kind"] for r in records}):
        for product in products:
            subset = [r for r in records if r["candidate_kind"] == candidate_kind and r["product"] == product]
            if not subset:
                continue
            rr = {"candidate_kind": candidate_kind, "product": product,
                  "registered_groups": len({r["opaque_group_id"] for r in subset}),
                  "unique_views": len(subset), **{s: sum(r["state"] == s for r in subset) for s in STATES}}
            for system, pkey in system_names.items():
                m = _system_metrics(subset, pkey)
                rr[f"{system}_BA"] = m["ba"]
                rr[f"{system}_FPR"] = m["fpr"]
                rr[f"{system}_FNR"] = m["fnr"]
                rr[f"{system}_correct"] = m["correct_n"]
                if system in ARM_COLUMNS:
                    rr[f"{system}_repair_n"] = m["micro_repair"]["n"]
                    rr[f"{system}_repair_den"] = m["micro_repair"]["denominator"]
                    rr[f"{system}_harm_n"] = m["micro_harm"]["n"]
                    rr[f"{system}_harm_den"] = m["micro_harm"]["denominator"]
                    rr[f"{system}_reused"] = sum(r[REUSE_COLUMNS[system]] for r in subset)
            role_results.append(rr)
    role_fields = list(dict.fromkeys(k for row in role_results for k in row))
    write_csv(EVAL_DIR / "representative_stress_metrics.csv", role_results, role_fields)

    group_results = []
    for (product, group), subset in sorted({(r["product"], r["opaque_group_id"]): [x for x in records if x["product"] == r["product"] and x["opaque_group_id"] == r["opaque_group_id"]] for r in records}.items()):
        binary = _binary_rows(subset)
        item = {"product": product, "opaque_group_id": group,
                "candidate_kind": subset[0]["candidate_kind"], "views": len(subset),
                "present": sum(r["state"] == "present" for r in subset),
                "absent": sum(r["state"] == "absent_assessable" for r in subset),
                "uncertain": sum(r["state"] == "unobservable_or_uncertain" for r in subset),
                "not_applicable": sum(r["state"] == "not_applicable" for r in subset),
                "H12_correct": sum(r["h12_prediction"] == r["y"] for r in binary)}
        for system in ARM_COLUMNS:
            predkey = ARM_COLUMNS[system]
            item[f"{system}_correct"] = sum(r[predkey] == r["y"] for r in binary)
            item[f"{system}_repaired"] = sum(r["h12_prediction"] != r["y"] and r[predkey] == r["y"] for r in binary)
            item[f"{system}_harmed"] = sum(r["h12_prediction"] == r["y"] and r[predkey] != r["y"] for r in binary)
            item[f"{system}_reused"] = sum(r[REUSE_COLUMNS[system]] for r in subset)
        group_results.append(item)
    group_fields = list(dict.fromkeys(k for row in group_results for k in row))
    write_csv(EVAL_DIR / "registered_group_metrics.csv", group_results, group_fields)

    # Blind-repeat reliability and actual-display-first sensitivity.
    registered_all = {}
    chrono_all = {}
    chrono_by_role = {}
    repeat_pairs = []
    repeat_before_first = 0
    all_ann = {}
    for role_folder, role_code in (("D-cal", "P3_G1A_D_CAL"), ("D-eval", "P3_G1A_D_EVAL")):
        ann_rows = read_csv(SNAPSHOT / f"source_g1b/{role_folder}/annotations.csv")
        ann = {r["presentation_id"]: r for r in ann_rows}
        subset_q = [q for q in queue if q["study_role"] == role_code]
        timing_rows = timing
        reg, chron, detail = _states_by_unique_role(subset_q, ann, timing_rows)
        registered_all.update(reg); chrono_all.update(chron); chrono_by_role.update(detail)
        all_ann.update(ann)
        q_by_pid = {q["presentation_id"]: q for q in subset_q}
        for repeat in [q for q in subset_q if q["presentation_kind"] == "REPEAT"]:
            first_q = q_by_pid.get(repeat["first_presentation_id"])
            require(first_q is not None, "REPEAT_FIRST_LINK_MISSING")
            first_ann, repeat_ann = ann[first_q["presentation_id"]], ann[repeat["presentation_id"]]
            if int(repeat["presentation_order"]) < int(first_q["presentation_order"]):
                repeat_before_first += 1
            repeat_pairs.append({
                "study_role": role_code, "product": first_ann["product"],
                "opaque_image_id": repeat["opaque_image_id"], "opaque_group_id": repeat["opaque_group_id"],
                "first_presentation_id": first_q["presentation_id"], "repeat_presentation_id": repeat["presentation_id"],
                "registered_first_state": first_ann["attribute_state"], "repeat_state": repeat_ann["attribute_state"],
                "exact_agreement": int(first_ann["attribute_state"] == repeat_ann["attribute_state"]),
                "state_transition": f"{first_ann['attribute_state']}->{repeat_ann['attribute_state']}",
                "first_confidence": first_ann["confidence"], "repeat_confidence": repeat_ann["confidence"],
                "first_notes": first_ann["notes"], "repeat_notes": repeat_ann["notes"],
                "first_location_kind": first_ann["location_kind"], "first_point_x": first_ann["point_x_normalized"],
                "first_point_y": first_ann["point_y_normalized"], "repeat_location_kind": repeat_ann["location_kind"],
                "repeat_point_x": repeat_ann["point_x_normalized"], "repeat_point_y": repeat_ann["point_y_normalized"],
                "registered_first_display_utc": first_ann["first_displayed_utc"],
                "repeat_display_utc": repeat_ann["first_displayed_utc"],
                "chronological_first_kind": detail[repeat["opaque_image_id"]]["chronological_kind"],
                "chronological_first_state": detail[repeat["opaque_image_id"]]["chronological_state"],
            })
    pair_counts = Counter(r["study_role"] for r in repeat_pairs)
    repeat_agreement = sum(r["exact_agreement"] for r in repeat_pairs)
    write_csv(EVAL_DIR / "blind_repeat_pairs.csv", repeat_pairs, list(repeat_pairs[0].keys()))

    # Correction log audit: only saved revisions, never a proxy for all cognitive changes.
    correction_rows = []
    correction_state_changes = Counter()
    for role_folder, role_code in (("D-cal", "P3_G1A_D_CAL"), ("D-eval", "P3_G1A_D_EVAL")):
        path = SNAPSHOT / f"source_g1b/{role_folder}/annotation_corrections.jsonl"
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip(): continue
            obj = json.loads(line)
            prev, new = obj["previous_record"], obj["new_record"]
            old, state = prev.get("attribute_state", ""), new.get("attribute_state", "")
            correction_state_changes[f"{old}->{state}"] += 1
            correction_rows.append({"study_role": role_code, "presentation_id": obj["presentation_id"],
                "opaque_image_id": new.get("opaque_image_id", ""), "product": new.get("product", ""),
                "revision_from": obj.get("revision_from"), "revision_to": obj.get("revision_to"),
                "previous_state": old, "new_state": state, "recorded_at_utc": obj.get("recorded_at_utc", ""),
                "previous_last_saved_utc": prev.get("last_saved_utc", ""),
                "new_last_saved_utc": new.get("last_saved_utc", ""),
                "reason": obj.get("reason", ""), "reason_present": int(bool(obj.get("reason")))})
    write_csv(EVAL_DIR / "correction_audit.csv", correction_rows, list(correction_rows[0].keys()))

    # Sensitivity: replace registered FIRST labels with earliest actual display
    # timestamps. The frozen D-cal thresholds and D-eval predictions remain fixed.
    chrono_eval_records = []
    for row in records:
        ann = chrono_all[row["opaque_image_id"]]
        copied = {**row, "state": ann["attribute_state"], "y": TO_BINARY[ann["attribute_state"]]}
        chrono_eval_records.append(copied)
    chrono_sens = {"definition": "earliest saved first_displayed_utc; ties by registered queue order",
        "registered_FIRST_dcal_thresholds_reused_without_recalibration": True,
        "d_eval_registered_vs_chronological_label_changes": sum(
            chrono_all[i]["attribute_state"] != first_labels[i]["attribute_state"] for i in first_labels),
        "d_eval_chronological_first_kind_counts": dict(Counter(
            chrono_by_role[i]["chronological_kind"] for i in first_labels)),
        "registered_first_pairs_replaced_by_actual_chronology": sum(
            chrono_by_role[i]["chronological_kind"] != "FIRST" for i in first_labels),
        "systems": {"H12": _system_metrics(chrono_eval_records, "h12_prediction"),
                    **{arm: _system_metrics(chrono_eval_records, key) for arm, key in ARM_COLUMNS.items()}},
    }
    write_json(EVAL_DIR / "chronological_first_sensitivity.json", chrono_sens)

    # Ambiguity/confidence/distance descriptive relationships for D-eval only.
    ambiguity = {}
    for state in STATES:
        subset = [r for r in records if r["state"] == state]
        ambiguity[state] = {"n": len(subset), "median_abs_h12_logit": _f([abs(float(r["h12_logit"])) for r in subset]),
            "median_global_distance": _f([float(r["g_distance"]) for r in subset]),
            "median_mixed_distance": _f([float(r["l_distance"]) for r in subset]),
            "confidence_counts": dict(Counter(r["confidence"] for r in subset))}

    # Presentation/save-order summaries; repeated presentations remain repeated
    # observations here and are explicitly descriptive, not independent items.
    timeline_rows = []
    for role_code in ("P3_G1A_D_CAL", "P3_G1A_D_EVAL"):
        prs = [q for q in queue if q["study_role"] == role_code]
        prs.sort(key=lambda q: (_safe_time(timing[q["presentation_id"]]["first_displayed_utc"]),
                                int(q["presentation_order"])))
        n = len(prs)
        for index, chunk in enumerate([prs[i * n // 4:(i + 1) * n // 4] for i in range(4)], 1):
            labels = [all_ann[q["presentation_id"]] for q in chunk]
            states = Counter(r["attribute_state"] for r in labels)
            binary_n = states.get("present", 0) + states.get("absent_assessable", 0)
            confs = Counter(r["confidence"] for r in labels)
            durations = [float(r["cumulative_active_seconds"]) for r in labels]
            timeline_rows.append({"study_role": role_code, "display_time_quartile": index,
                "presentation_count": len(labels), "present": states.get("present", 0),
                "absent_assessable": states.get("absent_assessable", 0),
                "unobservable_or_uncertain": states.get("unobservable_or_uncertain", 0),
                "not_applicable": states.get("not_applicable", 0),
                "present_share_among_binary": states.get("present", 0) / binary_n if binary_n else None,
                "uncertain_na_share": (states.get("unobservable_or_uncertain", 0) + states.get("not_applicable", 0)) / len(labels) if labels else None,
                "confidence_counts_json": json.dumps(dict(confs), sort_keys=True),
                "median_active_seconds": _f(durations)})
    write_csv(EVAL_DIR / "annotation_display_timeline.csv", timeline_rows, list(timeline_rows[0].keys()))

    # Defect type comes only from selected source metadata after both prediction
    # seals. It is a diagnostic crosstab, never converted to attribute truth.
    image_map = {r["opaque_image_id"]: r for r in read_csv(SNAPSHOT / "source_g1b/image_mapping.csv")}
    type_cross = defaultdict(Counter)
    for r in records:
        source_type = _source_type(image_map[r["opaque_image_id"]]["source_image_path"])
        type_cross[(r["product"], source_type)][r["state"]] += 1
    type_rows = []
    for (product, source_type), counts in sorted(type_cross.items()):
        type_rows.append({"product": product, "official_source_type_diagnostic_only": source_type,
                          **{s: counts.get(s, 0) for s in STATES}, "n": sum(counts.values())})
    write_csv(EVAL_DIR / "source_type_diagnostic.csv", type_rows,
              ["product", "official_source_type_diagnostic_only", *STATES, "n"])

    # Overall system metrics and H12 continuous-score metrics.
    overall = {}
    for system, pred_key in system_names.items():
        overall[system] = _system_metrics(records, pred_key)
    binary = _binary_rows(records)
    h_scores = [float(r["h12_logit"]) for r in binary]
    h_labels = [int(r["y"]) for r in binary]
    h_continuous = {"AP": average_precision(h_scores, h_labels), "AUROC": roc_auc(h_scores, h_labels),
                    "support": len(binary), "continuous_scores_unchanged_by_memory": True}
    reasons = {arm: dict(Counter(r[REASON_COLUMNS[arm]] for r in records)) for arm in ARM_COLUMNS}
    rejection = {arm: {"reuse_all": sum(r[REUSE_COLUMNS[arm]] for r in records),
                       "reuse_binary": sum(r[REUSE_COLUMNS[arm]] for r in binary),
                       "reasons": reasons[arm]} for arm in ARM_COLUMNS}
    all_states = Counter(r["state"] for r in records)
    macro_ba = {}
    for sys_name in system_names:
        vals = [row[f"{sys_name}_BA"] for row in product_results if row.get(f"{sys_name}_BA") is not None]
        macro_ba[sys_name] = {"value": sum(vals) / len(vals) if vals else None, "defined_products": len(vals)}
    correction_delays = []
    for r in correction_rows:
        try:
            correction_delays.append((_safe_time(r["recorded_at_utc"]) - _safe_time(
                r["previous_last_saved_utc"])).total_seconds())
        except (ValueError, StopIteration, TypeError):
            pass
    present_location = {role: {"present_n": sum(a["study_role"] == role and a["attribute_state"] == "present" for a in registered_all.values()),
        "present_with_location": sum(a["study_role"] == role and a["attribute_state"] == "present" and a["location_kind"] not in ("", "none") for a in registered_all.values())}
        for role in sorted({a["study_role"] for a in registered_all.values()})}
    repeat_summary = {
        "pairs": len(repeat_pairs), "agreement_n": repeat_agreement,
        "agreement_rate": repeat_agreement / len(repeat_pairs) if repeat_pairs else None,
        "by_role": {role: {"pairs": pair_counts.get(role, 0),
            "agreement_n": sum(x["exact_agreement"] for x in repeat_pairs if x["study_role"] == role),
            "agreement_rate": (sum(x["exact_agreement"] for x in repeat_pairs if x["study_role"] == role) / pair_counts[role]) if pair_counts.get(role) else None,
            "transitions": dict(Counter(x["state_transition"] for x in repeat_pairs if x["study_role"] == role))}
            for role in ("P3_G1A_D_CAL", "P3_G1A_D_EVAL")},
        "queue_repeat_before_registered_first": repeat_before_first,
        "pairs_where_timestamp_first_was_repeat": sum(x["chronological_first_kind"] == "REPEAT" for x in repeat_pairs),
        "repeat_pairs_are_same_annotator_not_interrater": True,
    }
    quality = {
        "schema": "lp.d6.p3.g1c.annotation-quality.v1",
        "dcal_first_unique_labels": 40, "deval_first_unique_labels": 80,
        "presentation_rows": {"D-cal": 58, "D-eval": 86},
        "blind_repeat": repeat_summary,
        "queue_order_registered_repeat_before_first_count": preflight["repeat_before_first_in_registered_queue_order"],
        "repeat_agreement_is_not_interrater_reliability": True,
        "correction_saved_revision_count": len(correction_rows),
        "correction_state_transitions": dict(correction_state_changes),
        "correction_with_reason_count": sum(r["reason_present"] for r in correction_rows),
        "median_correction_recorded_minus_previous_save_seconds": _f(correction_delays),
        "evaluator_r2_superseded_for_metadata_key_label_only": True,
        "present_location_marker_counts": present_location,
        "deval_ambiguity_confidence_distance_by_state": ambiguity,
        "annotation_display_timeline": timeline_rows,
        "registered_vs_chronological_first": {
            "repeat_before_first_in_queue_order": preflight["repeat_before_first_in_registered_queue_order"],
            "unique_images_where_actual_timestamp_first_is_repeat": sum(x["chronological_kind"] == "REPEAT" for x in chrono_by_role.values()),
            "unique_images_where_registered_FIRST_differs_in_state_from_timestamp_first": sum(x["registered_state"] != x["chronological_state"] for x in chrono_by_role.values()),
            "timestamps_complete_for_all_presentations": preflight["timing_records"] == 144 and preflight["timing_timestamps_match_annotation_rows"],
        },
        "standard_formation_limitations": [
            "The annotator reported that the operational standard formed while viewing this image set.",
            "Unrecorded subjective judgments cannot be reconstructed.",
            "Correction JSONL records only revisions saved after an initial save.",
            "Single-annotator repeats measure limited intra-rater stability, not expert agreement or objective truth.",
        ],
    }
    write_json(EVAL_DIR / "annotation_quality_summary.json", quality)
    summary = {
        "schema": "lp.d6.p3.g1c.evaluation-summary.v1",
        "status": "G1C_COMPLETE_DEV",
        "study_scope": "development-only; no D-conf; no sealed/HOLD/GT mask access",
        "selected_unique_images": 120,
        "d_eval_unique_views": len(records),
        "d_eval_registered_groups": len({r["opaque_group_id"] for r in records}),
        "d_eval_products": products,
        "d_eval_four_state_support": dict(all_states),
        "product_metrics_file": "product_metrics.csv",
        "support_counts_file": "support_counts.csv",
        "representative_stress_metrics_file": "representative_stress_metrics.csv",
        "registered_group_metrics_file": "registered_group_metrics.csv",
        "system_metrics": overall,
        "macro_product_ba": macro_ba,
        "h12_continuous_metrics_only": h_continuous,
        "memory_arm_coverage_and_rejections": rejection,
        "quality_summary_file": "annotation_quality_summary.json",
        "chronological_first_sensitivity_file": "chronological_first_sensitivity.json",
        "official_type_crosstab_file": "source_type_diagnostic.csv",
        "official_type_used_as_attribute_truth": False,
        "physical_object_independence_proven": False,
        "registered_groups_used_as_operational_units": True,
        "stage_a_prediction_sha256": a_seal["stage_a_prediction_sha256"],
        "stage_b_prediction_sha256": b_seal["prediction_sha256"],
        "stage_a_and_b_seals_verified_before_deval_label_read": True,
        "operator_dcal_unblinding_deviation": preflight["operator_blinding_deviation"],
        "evaluator_r3_superseded_for_official_type_filename_parsing": True,
        "old_protected_intersection": "UNKNOWN",
        "d_conf_exclusion_required": True,
    }
    write_json(result_path, summary)
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"], "d_eval_unique_views": result["d_eval_unique_views"],
        "d_eval_registered_groups": result["d_eval_registered_groups"], "d_eval_products": result["d_eval_products"],
        "d_eval_four_state_support": result["d_eval_four_state_support"],
        "system_metrics": {k: {"BA": v["ba"], "micro_repair": v["micro_repair"], "micro_harm": v["micro_harm"], "net_correct_delta": v["net_correct_delta"]}
            for k, v in result["system_metrics"].items()},
        "macro_product_ba": result["macro_product_ba"],
        "h12_continuous_metrics_only": result["h12_continuous_metrics_only"],
        "memory_arm_coverage_and_rejections": result["memory_arm_coverage_and_rejections"]}, indent=2))
