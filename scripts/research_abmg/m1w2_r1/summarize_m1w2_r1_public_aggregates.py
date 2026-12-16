"""Export aggregate-only M1-W2-R1 results after the global seal.

The script reads only sealed local run receipts and writes three aggregate
JSON files. It never emits row identifiers, labels, Masks, patch IDs, features,
or per-event values. It does not run inference or modify the frozen run.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import statistics
from typing import Any


PRODUCTS = ("porcelain_doll", "sim_card_set")
ARMS = ("B0", "B1", "B-count-fixed", "B-mask-fixed")
METRIC_FIELDS = (
    "AUROC", "AP", "BER", "FPR", "FNR", "TP", "TN", "FP", "FN",
    "negative_view_FPR", "negative_group_FPR",
    "negative_group_views_over_threshold_0_to_5",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def compact_primary(product_result: dict[str, Any]) -> dict[str, Any]:
    primary = product_result["primary_endpoint_common_threshold"]
    blocks = primary["fixed_10_time_blocks"]
    same_state = primary["joint_state_interval_ranking_diagnostic"]
    nonzero = [row for row in same_state["intervals"] if abs(row["AUROC_delta"]) > 1e-12]
    return {
        "mask_minus_count_AUROC": primary["mask_minus_count_AUROC"],
        "paired_time_block_bootstrap_95ci": primary["paired_time_block_bootstrap_95ci"],
        "first_candidate_divergence_future_tail": primary["first_candidate_divergence_future_tail"],
        "fixed_10_time_blocks": [
            {key: row[key] for key in ("block", "AUROC_delta", "positive_groups", "negative_groups")}
            for row in blocks
        ],
        "fixed_10_time_block_direction_counts": {
            "positive": sum(row["AUROC_delta"] > 0 for row in blocks),
            "negative": sum(row["AUROC_delta"] < 0 for row in blocks),
            "zero": sum(row["AUROC_delta"] == 0 for row in blocks),
        },
        "joint_state_interval_ranking_diagnostic": {
            key: same_state[key]
            for key in ("valid_intervals", "total_intervals", "covered_groups")
        } | {
            "nonzero_intervals": len(nonzero),
            "positive_nonzero_intervals": sum(row["AUROC_delta"] > 0 for row in nonzero),
            "negative_nonzero_intervals": sum(row["AUROC_delta"] < 0 for row in nonzero),
        },
    }


def evaluation_export(run_root: Path, evaluations: dict[str, Any], manifest: dict[str, Any],
                      regime: str) -> dict[str, Any]:
    payload = {
        "schema": f"abmg.m1w2_r1.{regime}_results.v1",
        "run_id": manifest["run_id"],
        "experiment_identity": manifest["experiment_identity"],
        "status": manifest["status"],
        "threshold_contract": (
            "Per-product, time-varying B0 pre-group threshold shared by all four arms."
            if regime == "common_threshold" else
            "Per-arm C64 0.90 higher quantile at frozen R1 trigger positions, with the original +/-0.01 per-trigger step cap."
        ),
        "group_unit": {
            "views_per_group": 5,
            "group_score": "maximum over five views including the unmodified base-score maximum outside corrected Top-32",
            "group_truth": "any positive view; evaluated only after the global prediction seal",
        },
        "products": {},
        "equal_product_macro": evaluations["equal_product_macro"][regime],
    }
    for product in PRODUCTS:
        result = evaluations["products"][product]
        arms = result[regime]
        product_payload = {
            "object_groups": arms["B0"]["object_groups"],
            "positive_groups": arms["B0"]["positive_groups"],
            "negative_groups": arms["B0"]["negative_groups"],
            "arms": {
                arm: {field: arms[arm][field] for field in METRIC_FIELDS}
                for arm in ARMS
            },
            "paired_error_changes": result["paired_error_changes"][regime],
            "auxiliary_AUROC_differences": result["auxiliary_AUROC_differences"][regime],
        }
        if regime == "common_threshold":
            product_payload["primary_endpoint_and_stability"] = compact_primary(result)
        payload["products"][product] = product_payload
    payload["privacy_note"] = (
        "Aggregate-only. No row-level object, event, image, patch, label, feature, or Mask values are included."
    )
    return payload


def mechanism_export(run_root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    products: dict[str, Any] = {}
    combined_updates = {
        arm: {key: 0 for key in (
            "inserted_total", "merged_total", "replaced_total", "skipped_total",
            "cross_sign_replaced_total",
        )}
        for arm in ARMS
    }
    combined_positive = {arm: 0 for arm in ARMS}
    combined_negative = {arm: 0 for arm in ARMS}

    for product in PRODUCTS:
        product_root = run_root / product
        mechanism = read_json(product_root / "mechanism_receipts.local-only.json")
        validation = read_json(product_root / "reconstruction_validation.local-only.json")
        defects = [row for row in mechanism["events"] if row["binary_label"] == 1]
        mask_access = validation["mask_access_stats"]
        mask_histogram = collections.Counter(row["M_count"] for row in defects)

        strength = {}
        for arm in ARMS:
            strength[arm] = {
                "positive_defect_events": len(defects),
                "pre_minimum_gate_candidates": sum(
                    row["beta_summary"][arm]["before_minimum_gate_count"] for row in defects
                ),
                "sum_abs_beta_before_minimum_gate": round(sum(
                    row["beta_summary"][arm]["beta_abs_sum_before_minimum_gate"]
                    for row in defects
                ), 6),
                "minimum_gate_pass_count": sum(
                    row["beta_summary"][arm]["minimum_gate_pass_count"] for row in defects
                ),
                "events_with_zero_gate_pass": sum(
                    row["beta_summary"][arm]["minimum_gate_pass_count"] == 0 for row in defects
                ),
                "events_with_zero_insert_merge_replace": sum(
                    row["native_update_stats"][arm]["inserted"]
                    + row["native_update_stats"][arm]["merged"]
                    + row["native_update_stats"][arm]["replaced"] == 0
                    for row in defects
                ),
            }

        pre_gate_divergence = sum(row["mask_and_count_ids_differ"] for row in defects)
        post_gate_divergence = 0
        gate_eliminated_divergence = 0
        action_count_divergence = 0
        for row in defects:
            count_ids = {
                item["patch_id"] for item in row["candidate_coefficients"]["B-count-fixed"]
                if item["selected"]
            }
            mask_ids = {
                item["patch_id"] for item in row["candidate_coefficients"]["B-mask-fixed"]
                if item["selected"]
            }
            post_differs = count_ids != mask_ids
            post_gate_divergence += post_differs
            gate_eliminated_divergence += row["mask_and_count_ids_differ"] and not post_differs
            count_actions = row["native_update_stats"]["B-count-fixed"]
            mask_actions = row["native_update_stats"]["B-mask-fixed"]
            count_total = sum(count_actions[key] for key in ("inserted", "merged", "replaced"))
            mask_total = sum(mask_actions[key] for key in ("inserted", "merged", "replaced"))
            action_count_divergence += count_total != mask_total

        updates = mechanism["c1_update_counters"]
        for arm in ARMS:
            for key in combined_updates[arm]:
                combined_updates[arm][key] += updates[arm][key]
            combined_positive[arm] += mechanism["c1_positive_anchor_count"][arm]
            combined_negative[arm] += mechanism["c1_negative_anchor_count"][arm]

        prediction_rows = []
        with (product_root / "sealed_predictions.jsonl").open("r", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["arm"] in ("B-count-fixed", "B-mask-fixed"):
                    prediction_rows.append(row)
        first_future_group = validation["candidate_divergence_first"]["future_start_group_index"]
        by_view = {
            (row["group_index"], row["position"], row["arm"]): row
            for row in prediction_rows
        }
        view_keys = [
            (group, position)
            for group, position, arm in by_view
            if group >= first_future_group and arm == "B-count-fixed"
        ]
        score_differences = 0
        score_changed_groups: set[int] = set()
        common_prediction_disagreements = 0
        common_disagreement_groups: set[int] = set()
        independent_prediction_disagreements = 0
        for group, position in view_keys:
            count_row = by_view[(group, position, "B-count-fixed")]
            mask_row = by_view[(group, position, "B-mask-fixed")]
            if abs(count_row["score"] - mask_row["score"]) > 1e-8:
                score_differences += 1
                score_changed_groups.add(group)
            if count_row["common_prediction"] != mask_row["common_prediction"]:
                common_prediction_disagreements += 1
                common_disagreement_groups.add(group)
            if count_row["prediction"] != mask_row["prediction"]:
                independent_prediction_disagreements += 1

        mean_m = sum(row["M_count"] for row in defects) / len(defects)
        jaccards = [row["mask_count_jaccard"] for row in defects]
        intersections = [row["mask_count_intersection"] for row in defects]
        products[product] = {
            "query_feedbacks": mechanism["event_count"],
            "normal_feedbacks": mechanism["event_count"] - len(defects),
            "queried_defect_masks": len(defects),
            "valid_masks": mask_access["mask_valid"],
            "missing_masks": mask_access["mask_missing"],
            "invalid_masks": mask_access["mask_invalid"],
            "fallback_events": mask_access["fallback_events"],
            "type_fields_read": 0,
            "candidate_sets": {
                "E_count_per_defect": 32,
                "M_definition": "M={p in E: coverage(p)>0}",
                "H_definition": "the first |M| candidates from E by uncorrected C0 rank; ties preserve native order",
                "mean_M_and_H_count": round(mean_m, 4),
                "M_count_histogram": dict(sorted(mask_histogram.items())),
                "mean_candidates_removed_from_E": round(32 - mean_m, 4),
                "M_H_different_before_strength_gate_events": pre_gate_divergence,
                "M_H_different_after_native_strength_gate_events": post_gate_divergence,
                "pre_gate_differences_eliminated_by_strength_gate": gate_eliminated_divergence,
                "main_arm_native_action_count_diff_events": action_count_divergence,
                "mean_M_intersection_H": round(sum(intersections) / len(intersections), 4),
                "mean_jaccard_M_H": round(sum(jaccards) / len(jaccards), 4),
                "median_jaccard_M_H": statistics.median(jaccards),
            },
            "candidate_strength_by_arm": strength,
            "c1_update_counters_all_feedbacks": updates,
            "final_C1_anchor_counts": {
                "total": mechanism["c1_anchor_count"],
                "positive": mechanism["c1_positive_anchor_count"],
                "negative": mechanism["c1_negative_anchor_count"],
            },
            "first_capacity_group_index_by_arm": {
                arm: entry["group_index"] for arm, entry in validation["capacity_first"].items()
            },
            "first_candidate_divergence_group_index": validation["candidate_divergence_first"]["group_index"],
            "future_tail_start_group_index": first_future_group,
            "future_tail_view_comparison": {
                "view_pairs": len(view_keys),
                "scores_differing_by_more_than_1e-8": score_differences,
                "object_groups_with_any_score_difference": len(score_changed_groups),
                "per_view_common_threshold_prediction_disagreements": common_prediction_disagreements,
                "object_groups_with_common_threshold_view_disagreement": len(common_disagreement_groups),
                "per_view_independent_calibration_prediction_disagreements": independent_prediction_disagreements,
            },
        }

    return {
        "schema": "abmg.m1w2_r1.write_mechanism_summary.v1",
        "run_id": manifest["run_id"],
        "experiment_identity": manifest["experiment_identity"],
        "status": manifest["status"],
        "positive_defect_candidate_strength_summaries_include_all_queried_positive_feedbacks": True,
        "products": products,
        "combined_across_two_products": {
            "C1_update_counters_all_feedbacks": combined_updates,
            "final_C1_positive_anchor_count": combined_positive,
            "final_C1_negative_anchor_count": combined_negative,
        },
        "interpretation_boundary": (
            "Equal count is defined before the minimum-strength gate. B-count-fixed and B-mask-fixed reuse the same beta(E) table but can have different coefficient sums, gate pass counts, selected locations, C1 competition, and total update mass. Aggregate counters do not identify a pure geometry-only intervention."
        ),
        "privacy_note": (
            "Aggregate-only; no event/group IDs, per-event labels, Mask arrays, patch IDs, feature vectors, or raw candidate rows."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--archive-root", type=Path, required=True)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    archive_root = args.archive_root.resolve()

    seal = read_json(run_root / "global_seal.local-only.json")
    manifest = read_json(run_root / "run_manifest.local-only.json")
    if seal.get("status") != "SEALED_COMPLETE" or manifest.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("Aggregate export requires the complete global prediction seal")
    if seal.get("all_products_and_arms_sealed_before_evaluation_labels") is not True:
        raise RuntimeError("Global seal does not certify the registered label reveal boundary")
    if manifest.get("type_fields_read") != 0:
        raise RuntimeError("Run manifest reports Type access")

    evaluations = read_json(run_root / "evaluation_results.local-only.json")
    if evaluations.get("global_seal_sha256") is None:
        raise RuntimeError("Evaluation receipt lacks its seal binding")
    for regime, filename in (
        ("common_threshold", "COMMON_THRESHOLD_RESULTS.json"),
        ("independent_calibration", "INDEPENDENT_CALIBRATION_RESULTS.json"),
    ):
        write_json(archive_root / filename, evaluation_export(run_root, evaluations, manifest, regime))
    write_json(archive_root / "WRITE_MECHANISM_SUMMARY.json", mechanism_export(run_root, manifest))
    print(json.dumps({"status": "PASS", "files_written": 3,
                      "experiment_identity": manifest["experiment_identity"],
                      "aggregate_only": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
