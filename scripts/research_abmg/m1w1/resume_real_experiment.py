"""Seal/evaluate an already-complete stream, then resume remaining products."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import run_real_experiment as runner
from .core import canonical_sha256


def _aggregate_rich_feedback(branch: str, feedback: list[dict[str, Any]]) -> dict[str, int | float]:
    names = (
        "queried_defect_events", "mask_valid", "mask_missing", "mask_invalid",
        "binary_fallback", "mask_top32_intersections", "mask_complete_grid_events",
        "mask_grid_positive_patches", "mask_grid_coverage_sum", "mask_top32_coverage_sum",
        "mask_outside_top32_coverage_sum", "native_candidates_before_spatial",
        "candidates_removed_by_mask", "native_candidates_after_spatial",
        "zero_effective_write_events", "inserted", "merged", "replaced", "skipped",
    )
    stats: dict[str, int | float] = {
        name: (0.0 if name.endswith("_sum") else 0) for name in names
    }
    for row in feedback:
        label = int(row["binary_label"])
        write = row["branch_writes"][branch]
        if label == 1:
            stats["queried_defect_events"] += 1
        mask_status = str(write["mask_status"])
        if branch in {"B1", "B2"} and label == 1:
            if mask_status == "VALID":
                stats["mask_valid"] += 1
                stats["mask_complete_grid_events"] += int(bool(write["mask_grid_complete"]))
                stats["mask_grid_positive_patches"] += int(write["mask_grid_positive_patches"])
                stats["mask_grid_coverage_sum"] += float(write["mask_grid_coverage_sum"])
                stats["mask_top32_coverage_sum"] += float(write["mask_top32_coverage_sum"])
                stats["mask_outside_top32_coverage_sum"] += float(write["mask_outside_top32_coverage_sum"])
                stats["candidates_removed_by_mask"] += max(
                    0, int(write["native_candidates_before_spatial"])
                    - int(write["native_candidates_after_spatial"]))
            elif mask_status == "MISSING":
                stats["mask_missing"] += 1
                stats["binary_fallback"] += 1
            elif mask_status == "INVALID":
                stats["mask_invalid"] += 1
                stats["binary_fallback"] += 1
        stats["mask_top32_intersections"] += int(write["mask_top32_intersections"])
        stats["native_candidates_before_spatial"] += int(write["native_candidates_before_spatial"])
        stats["native_candidates_after_spatial"] += int(write["native_candidates_after_spatial"])
        stats["zero_effective_write_events"] += int(int(write["write_count"]) == 0)
        for item in write["writes"]:
            status = str(item["status"])
            if status.startswith("INSERTED"):
                stats["inserted"] += 1
            elif status == "MERGED":
                stats["merged"] += 1
            elif status.startswith("REPLACED"):
                stats["replaced"] += 1
            elif status.startswith("SKIPPED"):
                stats["skipped"] += 1
    return stats


def finalize_sealed_product(product: str) -> dict[str, Any]:
    role, tape = runner.load_protocol_inputs(product)
    category = runner.RUN_ROOT / product
    final_seal_path = category / "final_seal.json"
    existing_final_seal = (runner.read_json(final_seal_path)
                           if final_seal_path.is_file() else None)
    paths = {
        "predictions": category / "sealed_predictions.jsonl",
        "groups": category / "group_seals.jsonl",
        "disclosures": category / "query_disclosures.jsonl",
        "feedback": category / "private_feedback_receipts.jsonl",
        "updates": category / "branch_update_receipts.jsonl",
        "features": category / "feature_manifest.jsonl",
    }
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Cannot finalize product without {key}: {path}")

    predictions = runner.read_jsonl(paths["predictions"])
    groups = runner.read_jsonl(paths["groups"])
    disclosures = runner.read_jsonl(paths["disclosures"])
    feedback = runner.read_jsonl(paths["feedback"])
    updates = runner.read_jsonl(paths["updates"])
    expected_groups = role["stream_group_order"]
    if len(groups) != len(expected_groups) or len(predictions) != 15 * len(groups):
        raise RuntimeError("Sealed stream is incomplete at group/view/branch level")
    if len(disclosures) != len(tape["queries"]) or len(feedback) != len(tape["queries"]):
        raise RuntimeError("Disclosure or feedback receipt count differs from the frozen query tape")
    if len(updates) != 3 * len(tape["queries"]):
        raise RuntimeError("Every query event must have one update receipt per branch")

    forbidden_prediction_fields = {
        "label", "binary_label", "group_label", "anomaly_class", "mask_path", "type_value",
    }
    if any(forbidden_prediction_fields.intersection(row) for row in predictions):
        raise RuntimeError("Sealed prediction rows contain a label or rich-evidence field")

    predictions_by_group: dict[str, list[dict[str, Any]]] = {}
    for row in predictions:
        predictions_by_group.setdefault(str(row["group_id"]), []).append(row)
    group_seal_by_id = {str(row["group_id"]): row for row in groups}
    if len(group_seal_by_id) != len(groups):
        raise RuntimeError("Group seal identities are duplicated")
    for group_index, registered in enumerate(expected_groups):
        group_id = str(registered["group_id"])
        seal = group_seal_by_id.get(group_id)
        group_predictions = predictions_by_group.get(group_id, [])
        if seal is None or seal.get("status") != "SEALED_BEFORE_FEEDBACK":
            raise RuntimeError(f"Missing pre-feedback seal for group {group_id}")
        if int(seal["group_index"]) != group_index or len(group_predictions) != 15:
            raise RuntimeError(f"Group prediction count/index mismatch for group {group_id}")
        branch_hashes = {}
        for branch in runner.BRANCHES:
            branch_rows = [row for row in group_predictions if row["branch"] == branch]
            if len(branch_rows) != 5 or [int(row["camera_id"]) for row in branch_rows] != [1, 2, 3, 4, 5]:
                raise RuntimeError(f"Group {group_id} does not contain five ordered {branch} views")
            branch_hashes[branch] = canonical_sha256(branch_rows)
        expected_group_hash = canonical_sha256({
            "group_id": group_id, "group_index": group_index,
            "branch_prediction_sha256": branch_hashes,
        })
        if seal["branch_prediction_sha256"] != branch_hashes:
            raise RuntimeError(f"Branch prediction hash mismatch for group {group_id}")
        if seal["group_seal_sha256"] != expected_group_hash:
            raise RuntimeError(f"Group seal hash mismatch for group {group_id}")
        if seal["prediction_rows_sha256"] != runner.sha256_bytes(runner.canonical_bytes(group_predictions)):
            raise RuntimeError(f"Prediction row hash mismatch for group {group_id}")

    tape_event_ids = [str(row["event_id"]) for row in tape["queries"]]
    disclosure_ids = [str(row["event_id"]) for row in disclosures]
    feedback_ids = [str(row["event_id"]) for row in feedback]
    if disclosure_ids != tape_event_ids or feedback_ids != tape_event_ids:
        raise RuntimeError("Disclosure/feedback event sequence differs from the frozen tape")
    seals = {str(row["group_id"]): row for row in groups}
    for disclosure, update in zip(disclosures, feedback):
        group_id = str(disclosure["group_id"])
        if (disclosure.get("feedback_revealed_after_seal") is not True
                or disclosure["group_seal_sha256"] != seals[group_id]["group_seal_sha256"]
                or update["group_seal_sha256"] != seals[group_id]["group_seal_sha256"]):
            raise RuntimeError("Query disclosure is not bound to its durable group seal")
    for index in range(0, len(updates), 3):
        triplet = updates[index:index + 3]
        if [row["branch"] for row in triplet] != list(runner.BRANCHES):
            raise RuntimeError("Query update receipts do not preserve the frozen branch order")
        if len({row["event_id"] for row in triplet}) != 1:
            raise RuntimeError("Branch update triplet is split across query events")

    last_feedback = feedback[-1]
    last_update_by_branch = {
        branch: next(row for row in reversed(updates) if row["branch"] == branch)
        for branch in runner.BRANCHES
    }
    query_positions = {str(row["group_id"]): index for index, row in enumerate(expected_groups)}
    max_query_position = max(query_positions[str(row["group_id"])] for row in tape["queries"])
    final_group_position = len(expected_groups) - 1
    if max_query_position > final_group_position:
        raise RuntimeError("A query event is not part of the sealed stream")

    final_seal = {
        "product": product, "status": "SEALED_COMPLETE",
        "group_count": len(groups), "view_count": 5 * len(groups),
        "branch_prediction_row_count": len(predictions),
        "query_count": len(tape_event_ids),
        "prediction_file_sha256": runner.file_sha(paths["predictions"]),
        "group_seal_file_sha256": runner.file_sha(paths["groups"]),
        "feedback_file_sha256": runner.file_sha(paths["feedback"]),
        "query_disclosure_file_sha256": runner.file_sha(paths["disclosures"]),
        "role_manifest_sha256": runner.file_sha(runner.RUN_ROOT / product / "role_manifest.json"),
        "query_tape_sha256": runner.file_sha(runner.RUN_ROOT / product / "query_tape.json"),
        "normal_memory_final_sha256": last_feedback["normal_memory_sha_after"],
        "c1_numeric_final_sha256": {
            branch: last_update_by_branch[branch]["numeric_memory_sha256"]
            for branch in runner.BRANCHES
        },
        "group_predictions_contain_no_labels": True,
        "status_detail": "all 758 object groups and three branches sealed before evaluator projection",
        "post_stream_finalization": "state digests sourced from the last durable feedback/update receipt; no feedback followed the last tape position",
    }
    if existing_final_seal is None:
        runner.write_json(final_seal_path, final_seal)
    elif existing_final_seal != final_seal:
        raise RuntimeError("Existing final seal does not match the durable stream receipts")
    else:
        final_seal = existing_final_seal

    # The evaluator reads test labels only after the final stream seal exists.
    broker = runner.SealedLabelBroker(product, role, tape)
    truth = broker.evaluate_binary_labels_after_seal(final_seal=final_seal)
    predictions_by_branch_group: dict[str, dict[str, list[dict[str, Any]]]] = {
        branch: {} for branch in runner.BRANCHES
    }
    for row in predictions:
        predictions_by_branch_group[row["branch"]].setdefault(str(row["group_id"]), []).append(row)

    group_evaluations: dict[str, list[dict[str, Any]]] = {branch: [] for branch in runner.BRANCHES}
    label_disagreements = 0
    for group in expected_groups:
        group_id = str(group["group_id"])
        event_ids = [str(view["event_id"]) for view in group["views"]]
        labels = {truth[event_id] for event_id in event_ids}
        if len(labels) > 1:
            label_disagreements += 1
        group_label = max(labels)
        for branch in runner.BRANCHES:
            rows = predictions_by_branch_group[branch][group_id]
            if len(rows) != 5:
                raise RuntimeError("Evaluator group projection does not contain five views")
            thresholds = {float(row["threshold"]) for row in rows}
            if len(thresholds) != 1:
                raise RuntimeError("A branch threshold changed within an already sealed group")
            group_evaluations[branch].append({
                "product": product, "branch": branch, "group_id": group_id,
                "group_score": max(float(row["score"]) for row in rows),
                "group_threshold": float(rows[0]["threshold"]),
                "group_label": int(group_label),
                "view_label_disagreement": len(labels) > 1,
            })

    metrics = {
        branch: runner.make_eval_metrics(
            [row["group_label"] for row in group_evaluations[branch]],
            [row["group_score"] for row in group_evaluations[branch]],
            [row["group_threshold"] for row in group_evaluations[branch]],
        ) for branch in runner.BRANCHES
    }
    base = {row["group_id"]: row for row in group_evaluations["B0"]}
    repair_harm = {}
    for branch in ("B1", "B2"):
        repairs = harms = 0
        for row in group_evaluations[branch]:
            baseline = base[row["group_id"]]
            baseline_correct = int(baseline["group_score"] >= baseline["group_threshold"]) == baseline["group_label"]
            branch_correct = int(row["group_score"] >= row["group_threshold"]) == row["group_label"]
            repairs += int(not baseline_correct and branch_correct)
            harms += int(baseline_correct and not branch_correct)
        repair_harm[branch] = {"repairs_vs_B0": repairs, "harms_vs_B0": harms}

    rich_stats = {branch: _aggregate_rich_feedback(branch, feedback) for branch in runner.BRANCHES}
    defect_queries = sum(int(row["binary_label"]) == 1 for row in disclosures)
    type_bound_defect_queries = sum(
        int(int(row["binary_label"]) == 1
            and bool(row.get("type_value"))
            and bool((row.get("mask_audit") or {}).get("status") == "VALID")
            and int((row.get("mask_audit") or {}).get("positive_patch_count", 0)) > 0)
        for row in disclosures
    )
    address_refusals = 0
    first_refusal_position = None
    for row in feedback:
        refused = sum(bool(item.get("address_refused"))
                      for item in row["branch_writes"]["B2"]["writes"])
        address_refusals += refused
        if refused and first_refusal_position is None:
            first_refusal_position = int(row["group_index"])

    max_numeric_error = {
        branch: max(float(row["native_memory_numeric_max_error"][branch]) for row in feedback)
        for branch in runner.BRANCHES
    }
    max_score_error = {
        branch: max(float(row["native_shadow_score_error"])
                    for row in predictions if row["branch"] == branch)
        for branch in runner.BRANCHES
    }
    first20_rows = [row for row in predictions
                    if row["branch"] == "B0" and int(row["position"]) // 5 < 20]
    patch_delta_bound = max(float(row["native_shadow_score_error"]) for row in first20_rows)
    first20_parity = {
        "views": len(first20_rows), "groups": min(20, len(expected_groups)),
        "views_expected": 5 * min(20, len(expected_groups)),
        "max_abs_patch_delta_error": patch_delta_bound,
        "max_abs_score_error_upper_bound": patch_delta_bound,
        "score_error_bound_method": "max-score is 1-Lipschitz in the patch-delta infinity norm",
        "status": "PASS" if len(first20_rows) == 100 and patch_delta_bound <= 1e-4 else "FAIL",
    }
    last_group_index = len(expected_groups) - 1
    last_group_rows = [row for row in predictions if int(row["position"]) // 5 == last_group_index]
    anchor_counts = {
        branch: int(next(row for row in last_group_rows if row["branch"] == branch)["c1_anchor_count"])
        for branch in runner.BRANCHES
    }
    thresholds_final = {
        branch: float(next(row for row in last_group_rows if row["branch"] == branch)["threshold"])
        for branch in runner.BRANCHES
    }
    latest_normal_audit = next((row["normal_writer"].get("memory") for row in reversed(feedback)
                                if isinstance(row.get("normal_writer"), dict)
                                and isinstance(row["normal_writer"].get("memory"), dict)), None)
    if latest_normal_audit is None:
        latest_normal_audit = {
            "status": "NO_QUERIED_NORMAL_WRITE",
            "final_state_sha256": final_seal["normal_memory_final_sha256"],
        }

    original_budget = runner.read_json(runner.RUN_ROOT / "prior_attempt_budget.json")
    failed_campaign = runner.read_json(runner.RUN_ROOT / "campaign_manifest.json")
    if failed_campaign.get("status") != "FAILED_OR_BUDGET_STOP" or not failed_campaign.get("failure"):
        raise RuntimeError("Expected the persisted post-stream assertion failure receipt")
    total_gpu_upper = float(failed_campaign["failure"]["gpu_upper_bound_seconds"])
    model_load_wall = float(failed_campaign["model"]["model_load_synchronized_wall_seconds"])
    product_gpu_upper = total_gpu_upper - float(original_budget["cumulative_gpu_upper_bound_seconds"]) - model_load_wall
    if not math.isfinite(product_gpu_upper) or product_gpu_upper <= 0:
        raise RuntimeError("Cannot derive the completed product GPU upper bound")

    result = {
        "product": product, "protocol": "protocol_adapted_P0",
        "evaluation_unit": "registered five-view object group",
        "view_label_disagreement_groups": label_disagreements,
        "metrics": metrics, "repair_harm_vs_B0": repair_harm,
        "feedback_events": len(tape["queries"]),
        "queried_defect_events": defect_queries,
        "type_bound_defect_events": type_bound_defect_queries,
        "rich_feedback_stats": rich_stats,
        "anchor_counts": anchor_counts,
        "b2_address_merge_refusals": address_refusals,
        "b2_first_address_refusal_group_index": first_refusal_position,
        "normal_memory_final": latest_normal_audit,
        "native_shadow_max_numeric_state_error": max_numeric_error,
        "native_shadow_max_score_error": max_score_error,
        "first20_group_native_parity": first20_parity,
        "thresholds_final": thresholds_final,
        "b3_recalibration_count": sum(row.get("b3_recalibration") is not None for row in feedback),
        "prior_disclosed_query_event_replays": list(original_budget.get("replayed_query_event_ids") or []),
        "unique_query_event_count": len(set(tape_event_ids)),
        "timing_seconds": {
            "support_and_stream_gpu_synchronized_wall_upper_bound": product_gpu_upper,
            "model_load_synchronized_wall_seconds": model_load_wall,
            "prior_attempt_gpu_upper_bound_seconds": float(original_budget["cumulative_gpu_upper_bound_seconds"]),
            "cumulative_task_gpu_upper_bound_seconds": total_gpu_upper,
        },
        "final_seal_sha256": runner.file_sha(final_seal_path),
    }
    evaluation_path = category / "evaluation.json"
    runner.write_json(evaluation_path, result)
    csv_path = category / "per_group_scores.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["product", "branch", "group_id", "group_label", "group_score",
                  "group_threshold", "view_label_disagreement"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for branch in runner.BRANCHES:
            writer.writerows(group_evaluations[branch])

    run_manifest = runner.read_json(category / "run_manifest.json")
    run_manifest.update({
        "status": "SEALED_COMPLETE",
        "final_seal_sha256": runner.file_sha(final_seal_path),
        "evaluation_sha256": runner.file_sha(evaluation_path),
        "feedback_count": len(tape["queries"]),
        "query_disclosure_count": len(disclosures),
        "gpu_upper_bound_seconds": product_gpu_upper,
        "post_stream_finalized_from_sealed_receipts": True,
        "final_seal_state_source": "last durable feedback/update receipts; no query followed the last feedback",
    })
    runner.write_json(category / "run_manifest.json", run_manifest)
    runner.write_json(category / "progress.json", {
        "product": product, "status": "SEALED_COMPLETE",
        "groups_sealed": len(groups), "views_scored": len(predictions) // len(runner.BRANCHES),
        "queries_disclosed": len(disclosures),
        "gpu_seconds_upper_bound": product_gpu_upper,
        "gpu_task_seconds_upper_bound": total_gpu_upper,
    })

    # Preserve the runner assertion failure and carry its cumulative GPU count
    # into the remaining product. The completed category is skipped on resume.
    failure_receipt = {
        "schema": "abmg.m1w1.post_stream_failure_receipt.v1",
        "task": "LP-M1-W1-R1", "attempt": runner.RUN_ROOT.name,
        "status": "POST_STREAM_ASSERTION_FAILURE_RECOVERED_FROM_DURABLE_SEALS",
        "failure": failed_campaign["failure"],
        "groups_sealed": len(groups), "prediction_rows": len(predictions),
        "query_disclosures": len(disclosures), "feedback_receipts": len(feedback),
        "branch_update_receipts": len(updates),
        "failure_occurred_before_final_seal_and_evaluator": True,
        "recovered_without_rerunning_stream_or_rereading_query_labels": True,
        "gpu_upper_bound_seconds": total_gpu_upper,
    }
    runner.write_json(runner.RUN_ROOT / "campaign_failure_receipt.json", failure_receipt)
    previous_attempts = list(original_budget.get("attempts", []))
    previous_attempts.append({
        "id": runner.RUN_ROOT.name,
        "seconds_upper_bound": total_gpu_upper - float(original_budget["cumulative_gpu_upper_bound_seconds"]),
        "basis": "complete porcelain_doll stream plus post-stream assertion failure; all GPU operations accounted incrementally",
    })
    continuation = {
        "schema": "abmg.m1w1.prior_gpu_budget.v1", "task": "LP-M1-W1-R1",
        "task_ceiling_seconds": runner.GPU_CEILING_SECONDS,
        "cumulative_gpu_upper_bound_seconds": total_gpu_upper,
        "remaining_task_ceiling_seconds": runner.GPU_CEILING_SECONDS - total_gpu_upper,
        "accounting_note": "Cumulative through the completed porcelain_doll stream; the remaining product starts from this bound.",
        "replayed_query_event_ids": list(original_budget.get("replayed_query_event_ids") or []),
        "attempts": previous_attempts,
    }
    runner.write_json(runner.RUN_ROOT / "continuation_budget.json", continuation)
    print(json.dumps({"finalized_product": product, "metrics": metrics,
                      "product_gpu_upper_bound_seconds": product_gpu_upper,
                      "cumulative_task_gpu_upper_bound_seconds": total_gpu_upper}, indent=2))
    return result


def main() -> None:
    result = finalize_sealed_product("porcelain_doll")
    campaign = runner.read_json(runner.RUN_ROOT / "campaign_manifest.json")
    campaign["status"] = "PORCELAIN_DOLL_SEALED_SIM_CARD_SET_PENDING"
    campaign["category_results"] = [{"product": result["product"], "evaluation": result["metrics"]}]
    campaign["gpu_upper_bound_seconds"] = result["timing_seconds"]["cumulative_task_gpu_upper_bound_seconds"]
    runner.write_json(runner.RUN_ROOT / "campaign_manifest.json", campaign)
    runner.main()


if __name__ == "__main__":
    main()
