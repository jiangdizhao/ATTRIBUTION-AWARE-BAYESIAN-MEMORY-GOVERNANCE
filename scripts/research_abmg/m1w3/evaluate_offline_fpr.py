"""Post-seal group-level evaluation of the four M1-W3 reference arms."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.research_abmg.m1w2_r1 import run_m1w2_r1 as r2
from scripts.research_abmg.m1w3.replay_bcap import (
    canonical_bytes, canonical_sha256, read_group_seals, read_json,
)


PRODUCTS = ("porcelain_doll", "sim_card_set")
ARMS = ("B0", "B-cap", "B-count-fixed", "B-mask-fixed")
R2_ARMS = ("B0", "B1", "B-count-fixed", "B-mask-fixed")
ALPHA = 0.10
SEED = 20261218
BLOCK_LENGTH = 25
BOOTSTRAP_VALID = 2000
BOOTSTRAP_MAX_ATTEMPTS = 20000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify_new_prediction_seals(run_root: Path) -> dict[str, Any]:
    global_seal = read_json(run_root / "global_seal.local-only.json")
    run_manifest = read_json(run_root / "run_manifest.local-only.json")
    if global_seal.get("status") != "SEALED_COMPLETE" or run_manifest.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("All-product B-cap seal must exist before evaluation")
    payload = {k: v for k, v in global_seal.items() if k != "seal_sha256"}
    if canonical_sha256(payload) != global_seal.get("seal_sha256"):
        raise RuntimeError("B-cap global seal digest mismatch")
    products = {}
    for product in PRODUCTS:
        d = run_root / product
        seal = read_json(d / "final_seal.local-only.json")
        product_payload = {k: v for k, v in seal.items() if k != "seal_sha256"}
        if (seal.get("status") != "SEALED_COMPLETE" or
                canonical_sha256(product_payload) != seal.get("seal_sha256")):
            raise RuntimeError(f"B-cap product seal invalid: {product}")
        for name, key in (("sealed_predictions.local-only.jsonl", "prediction_sha256"),
                          ("group_seals.local-only.jsonl", "group_seal_sha256"),
                          ("feedback_updates.local-only.jsonl", "feedback_sha256")):
            if sha256_file(d / name) != seal.get(key):
                raise RuntimeError(f"B-cap local-only file differs from product seal: {product}/{name}")
        rows = read_jsonl(d / "sealed_predictions.local-only.jsonl")
        group_seals = read_group_seals(d / "group_seals.local-only.jsonl")
        if (len(rows) != int(seal["view_count"]) or
                len(group_seals) != int(seal["group_count"]) or
                any("label" in row or "binary_label" in row for row in rows)):
            raise RuntimeError(f"B-cap sealed prediction shape/label contract failed: {product}")
        by_group: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            by_group.setdefault(int(row["group_index"]), []).append(row)
        for index, group_seal in enumerate(group_seals):
            group_rows = sorted(by_group.get(index, []), key=lambda x: int(x["camera_id"]))
            if (len(group_rows) != 5 or [int(x["camera_id"]) for x in group_rows] != [1, 2, 3, 4, 5] or
                    group_seal.get("status") != "SEALED_BEFORE_FEEDBACK" or
                    int(group_seal["group_index"]) != index or
                    canonical_sha256({k: v for k, v in group_seal.items() if k != "group_seal_sha256"}) != group_seal.get("group_seal_sha256") or
                    hashlib.sha256(canonical_bytes(group_rows)).hexdigest() != group_seal["prediction_rows_sha256"]):
                raise RuntimeError(f"B-cap group prediction seal failed at {product}/{index}")
        if (global_seal["products"][product]["seal_sha256"] != seal["seal_sha256"] or
                global_seal["products"][product]["prediction_sha256"] != seal["prediction_sha256"]):
            raise RuntimeError(f"Global seal points to another B-cap product seal: {product}")
        products[product] = {"seal": seal, "rows": rows, "group_seals": group_seals}
    return {"global_seal": global_seal, "run_manifest": run_manifest,
            "products": products}


def confusion(labels: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    return {
        "TP": int(np.sum((labels == 1) & predicted)),
        "TN": int(np.sum((labels == 0) & ~predicted)),
        "FP": int(np.sum((labels == 0) & predicted)),
        "FN": int(np.sum((labels == 1) & ~predicted)),
    }


def fpr_capped_threshold(labels: np.ndarray, scores: np.ndarray,
                         alpha: float = ALPHA) -> tuple[float, dict[str, Any]]:
    if labels.ndim != 1 or scores.ndim != 1 or len(labels) != len(scores):
        raise ValueError("Labels and scores must be aligned group-level vectors")
    if not np.isfinite(scores).all() or len(np.unique(labels)) != 2:
        raise ValueError("FPR-capped endpoint needs finite scores and both group classes")
    # Sort once and evaluate only complete tie blocks. This is O(n log n) rather
    # than recomputing a full confusion matrix for every threshold in bootstrap.
    order = np.argsort(scores, kind="mergesort")[::-1]
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    tp = np.r_[0, np.cumsum(sorted_labels, dtype=np.int64)[ends]]
    fp = np.r_[0, np.cumsum(1 - sorted_labels, dtype=np.int64)[ends]]
    unique_desc = sorted_scores[ends]
    candidates = np.r_[np.nextafter(float(unique_desc[0]), math.inf), unique_desc]
    positives = int(np.sum(labels == 1))
    negatives = int(np.sum(labels == 0))
    fpr_values = fp / negatives
    feasible = np.flatnonzero(fpr_values <= alpha + 1e-15)
    if not len(feasible):
        raise RuntimeError("All-negative boundary should always satisfy the FPR cap")
    max_tp = int(np.max(tp[feasible]))
    best = feasible[tp[feasible] == max_tp]
    min_fp = int(np.min(fp[best]))
    best = best[fp[best] == min_fp]
    best_index = int(best[np.argmax(candidates[best])])
    tau = float(candidates[best_index])
    tp_count, fp_count = int(tp[best_index]), int(fp[best_index])
    tpr = tp_count / positives
    fpr = fp_count / negatives
    counts = {"TP": tp_count, "FP": fp_count,
              "FN": positives - tp_count, "TN": negatives - fp_count}
    fnr = counts["FN"] / positives
    result = {
        "FPR_cap": float(alpha), "threshold": float(tau),
        "threshold_is_all_negative_boundary": bool(tau > float(unique_desc[0])),
        **counts, "actual_FPR": float(fpr), "TPR": float(tpr),
        "FNR": float(fnr), "BER": float((fpr + fnr) / 2),
        "positive_groups": int(positives), "negative_groups": int(negatives),
        "achievable_operating_points_enumerated": int(len(candidates)),
        "tie_blocks_kept_intact": True,
    }
    return tau, result


def group_inputs(product: str, r2_root: Path, bcap_rows: list[dict[str, Any]]) -> dict[str, Any]:
    source = r2_root / product
    private = read_json(source / "per_group_evaluation.local-only.json")
    labels = np.asarray(private["labels"], dtype=np.int64)
    indices = np.asarray(private["group_indices"], dtype=np.int64)
    group_ids = [str(x) for x in private["group_ids"]]
    n = len(labels)
    if not (len(indices) == len(group_ids) == n) or not np.array_equal(indices, np.arange(n)):
        raise RuntimeError(f"R2 group truth projection is not the frozen chronological sequence: {product}")
    if not set(np.unique(labels).tolist()).issubset({0, 1}) or len(np.unique(labels)) != 2:
        raise RuntimeError(f"R2 group truth projection is invalid: {product}")
    scores = {}
    for arm in ("B0", "B-count-fixed", "B-mask-fixed"):
        values = np.asarray(private["arms"][arm]["scores"], dtype=np.float64)
        if values.shape != (n,) or not np.isfinite(values).all():
            raise RuntimeError(f"R2 sealed group scores are incomplete: {product}/{arm}")
        scores[arm] = values

    cache_manifest = read_json(source / "feature_cache" / "cache_manifest.local-only.json")
    test_identity = cache_manifest["test_identity"]
    old_rows = read_jsonl(source / "sealed_predictions.jsonl")
    if len(old_rows) != 4 * len(test_identity):
        raise RuntimeError(f"R2 arm prediction row count mismatch: {product}")
    old_by_event: dict[str, dict[str, dict[str, Any]]] = {}
    for row in old_rows:
        arm, event_id = str(row["arm"]), str(row["event_id"])
        if arm not in R2_ARMS:
            raise RuntimeError("Unexpected R2 arm in sealed prediction file")
        slot = old_by_event.setdefault(event_id, {})
        if arm in slot:
            raise RuntimeError(f"Duplicated R2 prediction identity for {product}")
        slot[arm] = row
    bcap_by_event = {str(row["event_id"]): row for row in bcap_rows}
    if len(bcap_by_event) != len(bcap_rows) or set(bcap_by_event) != set(old_by_event):
        raise RuntimeError(f"B-cap and R2 view identities do not match: {product}")
    cache_ids = {str(row["event_id"]): row for row in test_identity}
    if set(cache_ids) != set(old_by_event):
        raise RuntimeError(f"R2 prediction identities do not match R2 C0 cache: {product}")
    top_ids = np.load(source / "feature_cache" / "top32_patch_ids.npy", mmap_mode="r")
    base_maps = np.load(source / "feature_cache" / "base_maps.npy", mmap_mode="r")
    identity_checks = {"view_rows": 0, "four_arm_identity_rows": 0,
                       "top32_order_matches": 0, "c0_score_matches": 0}
    group_views: dict[str, dict[str, list[float]]] = {
        arm: {"B0": [], "B-count-fixed": [], "B-mask-fixed": [], "B-cap": []}
        for arm in ("B0", "B-count-fixed", "B-mask-fixed")}
    # Build per-arm group maxima from sealed view rows and verify the same C0 row/order.
    rows_by_arm_group: dict[str, dict[int, list[float]]] = {
        arm: {} for arm in ("B0", "B-count-fixed", "B-mask-fixed")}
    bcap_by_group: dict[int, list[float]] = {}
    for event_id, identity in cache_ids.items():
        expected = {"group_id": str(identity["group_id"]),
                    "camera_id": int(identity["camera_id"]),
                    "cache_row": int(identity["index"]),
                    "group_index": int(identity["index"]) // 5}
        cap = bcap_by_event[event_id]
        for key, value in expected.items():
            if cap.get(key) != value:
                raise RuntimeError(f"B-cap identity differs from R2 cache row: {product}/{key}")
        row_index = int(identity["index"])
        top_id_sha = hashlib.sha256(np.asarray(top_ids[row_index], dtype=np.int64).tobytes()).hexdigest()
        c0_score = float(np.max(base_maps[row_index]))
        if not math.isclose(float(cap["c0_score"]), c0_score, rel_tol=0.0, abs_tol=1e-7):
            raise RuntimeError(f"B-cap did not use the sealed R2 C0 base score: {product}")
        identity_checks["view_rows"] += 1
        cap_group = int(cap["group_index"])
        bcap_by_group.setdefault(cap_group, []).append(float(cap["score"]))
        for arm in R2_ARMS:
            row = old_by_event[event_id].get(arm)
            if row is None:
                raise RuntimeError(f"Missing R2 arm prediction identity: {product}/{arm}")
            for key, value in expected.items():
                if row.get(key) != value:
                    raise RuntimeError(f"R2 arm identity mismatch: {product}/{arm}/{key}")
            if (str(row.get("top32_ids_sha256")) != top_id_sha or
                    not math.isclose(float(row["c0_score"]), c0_score,
                                     rel_tol=0.0, abs_tol=1e-7)):
                raise RuntimeError(f"R2 arm C0 candidate order/score differs from cache: {product}/{arm}")
            identity_checks["four_arm_identity_rows"] += 1
            identity_checks["top32_order_matches"] += 1
            identity_checks["c0_score_matches"] += 1
            if arm in rows_by_arm_group:
                rows_by_arm_group[arm].setdefault(int(row["group_index"]), []).append(float(row["score"]))
    if len(bcap_by_group) != n or any(len(v) != 5 for v in bcap_by_group.values()):
        raise RuntimeError(f"B-cap group score aggregation is incomplete: {product}")
    cap_scores = np.asarray([max(bcap_by_group[i]) for i in range(n)], dtype=np.float64)
    for arm, by_group in rows_by_arm_group.items():
        if set(by_group) != set(range(n)) or any(len(v) != 5 for v in by_group.values()):
            raise RuntimeError(f"R2 group score aggregation is incomplete: {product}/{arm}")
        values = np.asarray([max(by_group[i]) for i in range(n)], dtype=np.float64)
        if not np.allclose(values, scores[arm], rtol=0.0, atol=1e-7):
            raise RuntimeError(f"R2 legal group-score projection differs from its sealed view rows: {product}/{arm}")
        scores[arm] = values
    scores["B-cap"] = cap_scores
    return {"labels": labels, "scores": scores, "group_ids": group_ids,
            "group_indices": indices, "identity_checks": identity_checks,
            "private_group_projection_read_after_seal": True}


def paired_errors(labels: np.ndarray, base: np.ndarray, new: np.ndarray) -> dict[str, int]:
    return {
        "any_error_repairs": int(np.sum((base != labels) & (new == labels))),
        "any_new_harms": int(np.sum((base == labels) & (new != labels))),
        "net_correct_change": int(np.sum(new == labels) - np.sum(base == labels)),
        "Bcap_FP_fixed_by_Mask": int(np.sum((labels == 0) & base & ~new)),
        "Bcap_FN_fixed_by_Mask": int(np.sum((labels == 1) & ~base & new)),
        "Mask_new_FP_vs_Bcap": int(np.sum((labels == 0) & ~base & new)),
        "Mask_new_FN_vs_Bcap": int(np.sum((labels == 1) & base & ~new)),
    }


def product_metrics(labels: np.ndarray, scores: dict[str, np.ndarray]) -> dict[str, Any]:
    output = {"group_count": int(len(labels)),
              "positive_groups": int(labels.sum()),
              "negative_groups": int(len(labels) - labels.sum()),
              "arms": {}, "pairwise_delta_FNR": {}, "paired_Bcap_vs_B-mask-fixed": {}}
    predictions = {}
    for arm in ARMS:
        tau, operating = fpr_capped_threshold(labels, scores[arm])
        predicted = scores[arm] >= tau
        predictions[arm] = predicted
        output["arms"][arm] = {
            "AUROC": float(roc_auc_score(labels, scores[arm])),
            "AP": float(average_precision_score(labels, scores[arm])),
            **operating,
        }
    for left, right in (("B-cap", "B0"), ("B-cap", "B-count-fixed"),
                        ("B-cap", "B-mask-fixed"), ("B-mask-fixed", "B-count-fixed")):
        output["pairwise_delta_FNR"][f"{left}_minus_{right}"] = float(
            output["arms"][left]["FNR"] - output["arms"][right]["FNR"])
    output["paired_Bcap_vs_B-mask-fixed"] = paired_errors(
        labels, predictions["B-cap"], predictions["B-mask-fixed"])
    output["prediction_vectors"] = predictions
    return output


def circular_block_indices(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    indices: list[int] = []
    while len(indices) < n:
        start = int(rng.integers(0, n))
        indices.extend((start + step) % n for step in range(length))
    return np.asarray(indices[:n], dtype=np.int64)


def moving_block_bootstrap(data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    product_samples: dict[str, list[float]] = {product: [] for product in PRODUCTS}
    macro_samples: list[float] = []
    attempts = 0
    while len(macro_samples) < BOOTSTRAP_VALID and attempts < BOOTSTRAP_MAX_ATTEMPTS:
        attempts += 1
        deltas = {}
        valid = True
        for product in PRODUCTS:
            source = data[product]
            ix = circular_block_indices(len(source["labels"]), BLOCK_LENGTH, rng)
            y = source["labels"][ix]
            if len(np.unique(y)) != 2:
                valid = False
                break
            # Reselect a realizable FPR-cap threshold independently for every arm
            # inside each paired resample.
            endpoints = {}
            for arm in ARMS:
                _, result = fpr_capped_threshold(y, source["scores"][arm][ix])
                endpoints[arm] = result["FNR"]
            deltas[product] = float(endpoints["B-cap"] - endpoints["B-mask-fixed"])
        if valid:
            for product in PRODUCTS:
                product_samples[product].append(deltas[product])
            macro_samples.append(float(np.mean([deltas[p] for p in PRODUCTS])))
    if len(macro_samples) != BOOTSTRAP_VALID:
        raise RuntimeError("Could not obtain the locked 2,000 valid bootstrap replicates")

    def summarize(values: list[float]) -> dict[str, Any]:
        array = np.asarray(values, dtype=np.float64)
        return {"ci95_percentile": [float(np.quantile(array, .025)),
                                     float(np.quantile(array, .975))],
                "bootstrap_median": float(np.quantile(array, .5)),
                "bootstrap_mean": float(array.mean()),
                "valid_replicates": int(len(array))}

    return {
        "method": "paired circular moving-block bootstrap with full FPR-cap threshold reselection",
        "block_length_object_groups": BLOCK_LENGTH, "seed": SEED,
        "valid_replicates_requested": BOOTSTRAP_VALID,
        "valid_replicates": len(macro_samples), "attempts": attempts,
        "invalid_resamples": attempts - len(macro_samples),
        "same_product_indices_used_for_all_arms": True,
        "products_sampled_separately_then_equal_weighted": True,
        "product_delta_FNR": {p: summarize(product_samples[p]) for p in PRODUCTS},
        "equal_product_macro_delta_FNR": summarize(macro_samples),
        "interval_scope": "paired uncertainty for this one frozen development stream; not cross-product population inference",
    }


def temporal_direction(data: dict[str, dict[str, Any]],
                       metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    output = {"method": "10 contiguous chronological blocks; global full-stream FPR-cap thresholds kept fixed for block FNR; block AUROC is descriptive only",
              "products": {}}
    for product in PRODUCTS:
        source = data[product]
        labels = source["labels"]
        n = len(labels)
        indices = np.arange(n)
        splits = np.array_split(indices, 10)
        cap_tau = metrics[product]["arms"]["B-cap"]["threshold"]
        mask_tau = metrics[product]["arms"]["B-mask-fixed"]["threshold"]
        blocks = []
        for number, ix in enumerate(splits, 1):
            y = labels[ix]
            cap_pred = source["scores"]["B-cap"][ix] >= cap_tau
            mask_pred = source["scores"]["B-mask-fixed"][ix] >= mask_tau
            pos = int(y.sum())
            neg = int(len(y) - pos)
            cap_fnr = (float(np.sum((y == 1) & ~cap_pred) / pos) if pos else None)
            mask_fnr = (float(np.sum((y == 1) & ~mask_pred) / pos) if pos else None)
            if pos and neg:
                auc_delta = float(roc_auc_score(y, source["scores"]["B-cap"][ix]) -
                                  roc_auc_score(y, source["scores"]["B-mask-fixed"][ix]))
            else:
                auc_delta = None
            blocks.append({"block": number, "group_start_index": int(ix[0]),
                           "group_end_index": int(ix[-1]), "group_count": int(len(ix)),
                           "positive_groups": pos, "negative_groups": neg,
                           "Bcap_FNR_at_global_threshold": cap_fnr,
                           "Mask_FNR_at_global_threshold": mask_fnr,
                           "delta_FNR_Bcap_minus_Mask": (float(cap_fnr - mask_fnr)
                                                          if cap_fnr is not None and mask_fnr is not None else None),
                           "AUROC_delta_Bcap_minus_Mask": auc_delta})
        full = metrics[product]["pairwise_delta_FNR"]["B-cap_minus_B-mask-fixed"]
        leave_one_out = []
        for number, excluded in enumerate(splits, 1):
            keep = np.ones(n, dtype=bool)
            keep[excluded] = False
            y = labels[keep]
            if not y.any() or y.all():
                value = None
            else:
                cap_pred = source["scores"]["B-cap"][keep] >= cap_tau
                mask_pred = source["scores"]["B-mask-fixed"][keep] >= mask_tau
                value = float(np.mean([
                    np.sum((y == 1) & ~cap_pred) / np.sum(y == 1) -
                    np.sum((y == 1) & ~mask_pred) / np.sum(y == 1)
                ]))
            leave_one_out.append({"excluded_block": number,
                                  "delta_FNR_Bcap_minus_Mask_at_global_thresholds": value})
        loo_values = [x["delta_FNR_Bcap_minus_Mask_at_global_thresholds"]
                      for x in leave_one_out if x["delta_FNR_Bcap_minus_Mask_at_global_thresholds"] is not None]
        output["products"][product] = {
            "full_stream_delta_FNR_at_selected_thresholds": full,
            "blocks": blocks, "leave_one_block_out": leave_one_out,
            "leave_one_block_out_sign_reversal": bool(
                (full > 0 and any(x <= 0 for x in loo_values)) or
                (full < 0 and any(x >= 0 for x in loo_values))),
        }
    macro_full = float(np.mean([metrics[p]["pairwise_delta_FNR"]["B-cap_minus_B-mask-fixed"]
                                for p in PRODUCTS]))
    macro_loo = []
    for number in range(1, 11):
        vals = [next((x["delta_FNR_Bcap_minus_Mask_at_global_thresholds"]
                      for x in output["products"][p]["leave_one_block_out"]
                      if x["excluded_block"] == number), None) for p in PRODUCTS]
        macro_loo.append({"excluded_block": number,
                          "equal_product_macro_delta_FNR": (float(np.mean(vals))
                                                             if all(v is not None for v in vals) else None)})
    usable = [x["equal_product_macro_delta_FNR"] for x in macro_loo
              if x["equal_product_macro_delta_FNR"] is not None]
    output["equal_product_macro"] = {
        "full_stream_delta_FNR": macro_full,
        "leave_one_block_out": macro_loo,
        "leave_one_block_out_sign_reversal": bool(
            (macro_full > 0 and any(x <= 0 for x in usable)) or
            (macro_full < 0 and any(x >= 0 for x in usable))),
    }
    return output


def aggregate_write_summary(product: str, r2_dir: Path, w3_dir: Path) -> dict[str, Any]:
    bcap_rows = read_jsonl(w3_dir / "feedback_updates.local-only.jsonl")
    old_path = r2_dir / "feedback_updates.local-only.jsonl"
    summary: dict[str, dict[str, dict[str, Any]]] = {
        arm: {"positive": {}, "negative": {}}
        for arm in ("B0", "B-cap", "B-count-fixed", "B-mask-fixed")}
    bcap_by_event = {str(row["event_id"]): row for row in bcap_rows}
    old_labels: dict[str, int] = {}
    old_count = 0
    for line in old_path.open("rb"):
        if not line.strip():
            continue
        row = r2._object_selective_raw(line, {
            "event_id", "binary_label", "E_count", "beta_summary", "native_update_stats",
        })
        event_id = str(row["event_id"])
        label = int(row["binary_label"])
        old_labels[event_id] = label
        old_count += 1
        for arm in ("B0", "B-count-fixed", "B-mask-fixed"):
            beta = row["beta_summary"][arm]
            update = row["native_update_stats"][arm]
            key = "positive" if label else "negative"
            bucket = summary[arm][key]
            bucket.setdefault("feedback_events", 0)
            bucket["feedback_events"] += 1
            bucket["distance_admitted_candidates"] = bucket.get("distance_admitted_candidates", 0) + int(row["E_count"])
            bucket["selected_before_strength_gate"] = bucket.get("selected_before_strength_gate", 0) + int(beta["before_minimum_gate_count"])
            bucket["beta_abs_sum_before_strength_gate"] = bucket.get("beta_abs_sum_before_strength_gate", 0.0) + float(beta["beta_abs_sum_before_minimum_gate"])
            bucket["minimum_strength_gate_passed"] = bucket.get("minimum_strength_gate_passed", 0) + int(beta["minimum_gate_pass_count"])
            for stat in ("inserted", "merged", "replaced", "skipped"):
                bucket[stat] = bucket.get(stat, 0) + int(update.get(stat, 0))
            bucket["zero_effective_write_events"] = bucket.get("zero_effective_write_events", 0) + int(
                not any(int(update.get(k, 0)) > 0 for k in ("inserted", "merged", "replaced")))
    if old_count != len(bcap_rows) or set(old_labels) != set(bcap_by_event):
        raise RuntimeError(f"B-cap query identity set differs from R2: {product}")
    if any(old_labels[key] != int(value["binary_label"]) for key, value in bcap_by_event.items()):
        raise RuntimeError(f"B-cap Binary feedback differs from the authorized R2 tape: {product}")
    for row in bcap_rows:
        label = int(row["binary_label"])
        key = "positive" if label else "negative"
        bucket = summary["B-cap"][key]
        bucket.setdefault("feedback_events", 0)
        bucket["feedback_events"] += 1
        bucket["distance_admitted_candidates"] = bucket.get("distance_admitted_candidates", 0) + int(row["distance_admitted_count"])
        bucket["selected_before_strength_gate"] = bucket.get("selected_before_strength_gate", 0) + int(row["selected_count"])
        bucket["beta_abs_sum_before_strength_gate"] = bucket.get("beta_abs_sum_before_strength_gate", 0.0) + float(row["beta_abs_sum_before_strength_gate"])
        bucket["minimum_strength_gate_passed"] = bucket.get("minimum_strength_gate_passed", 0) + int(row["minimum_strength_gate_count"])
        for stat in ("inserted", "merged", "replaced", "skipped"):
            bucket[stat] = bucket.get(stat, 0) + int(row["native_update_stats"].get(stat, 0))
        bucket["zero_effective_write_events"] = bucket.get("zero_effective_write_events", 0) + int(not row["effective_write"])

    receipt_raw = (r2_dir / "mechanism_receipts.local-only.json").read_bytes()
    native_receipt = r2._object_selective_raw(receipt_raw, {
        "c1_anchor_count", "c1_positive_anchor_count", "c1_negative_anchor_count",
        "c1_update_counters", "writer_audit",
    })
    validation_raw = (r2_dir / "reconstruction_validation.local-only.json").read_bytes()
    capacity_ref = r2._object_selective_raw(validation_raw, {"capacity_first"}).get("capacity_first", {})
    for arm in ("B0", "B-count-fixed", "B-mask-fixed"):
        summary[arm]["final_c1"] = {
            "capacity": 1024,
            "occupied_anchors": int(native_receipt["c1_anchor_count"][arm]),
            "positive_anchors": int(native_receipt["c1_positive_anchor_count"][arm]),
            "negative_anchors": int(native_receipt["c1_negative_anchor_count"][arm]),
            "native_counters": native_receipt["c1_update_counters"][arm],
            "first_capacity_group_index": (capacity_ref.get(arm) or {}).get("group_index"),
        }
    bcap_seal = read_json(w3_dir / "final_seal.local-only.json")
    summary["B-cap"]["final_c1"] = bcap_seal["write_summary"]["final_c1"]

    # The R2 normal writer is shared C0 state; it is deliberately summarized outside C1.
    writer_audit = native_receipt.get("writer_audit", {})
    c0_summary = {
        "state_type": "C0 normal memory; shared trajectory",
        "fixed_support_prototypes": 8192,
        "fixed_support_dtype": "float16",
        "fixed_support_bytes": 67108864,
        "normal_writer_aggregate": writer_audit,
        "c1_negative_anchors_are_not_c0_normal_memory": True,
    }
    # Normalize all arms to explicit zero totals where the native receipt omits a counter.
    for arm in summary:
        for sign in ("positive", "negative"):
            bucket = summary[arm][sign]
            bucket.setdefault("feedback_events", 0)
            for name in ("distance_admitted_candidates", "selected_before_strength_gate",
                         "beta_abs_sum_before_strength_gate", "minimum_strength_gate_passed",
                         "inserted", "merged", "replaced", "skipped", "zero_effective_write_events"):
                bucket.setdefault(name, 0)
    return {"product": product, "arms": summary, "shared_C0_normal_memory": c0_summary,
            "all_226_binary_feedback_identities_and_labels_match": True}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    r2_root, run_root = args.r2_root.resolve(), args.run_root.resolve()
    validation = read_json(run_root / "r2_cache_validation_summary.local-only.json")
    preflight = read_json(run_root / "replay_preflight.local-only.json")
    if validation.get("status") != "PASS" or preflight.get("status") != "PASS":
        raise RuntimeError("Cannot evaluate without a PASS input/cache audit")
    seals = verify_new_prediction_seals(run_root)
    data: dict[str, dict[str, Any]] = {}
    metrics: dict[str, dict[str, Any]] = {}
    writes = {}
    identity_checks = {}
    for product in PRODUCTS:
        cap_rows = seals["products"][product]["rows"]
        data[product] = group_inputs(product, r2_root, cap_rows)
        metrics[product] = product_metrics(data[product]["labels"], data[product]["scores"])
        identity_checks[product] = data[product]["identity_checks"]
        writes[product] = aggregate_write_summary(product, r2_root / product, run_root / product)

    bootstrap = moving_block_bootstrap(data)
    temporal = temporal_direction(data, metrics)
    macro = {"arms": {}, "pairwise_delta_FNR": {}}
    for arm in ARMS:
        macro["arms"][arm] = {}
        for field in ("AUROC", "AP", "actual_FPR", "FNR", "BER"):
            macro["arms"][arm][field] = float(np.mean([metrics[p]["arms"][arm][field] for p in PRODUCTS]))
        macro["arms"][arm]["TP"] = int(sum(metrics[p]["arms"][arm]["TP"] for p in PRODUCTS))
        macro["arms"][arm]["TN"] = int(sum(metrics[p]["arms"][arm]["TN"] for p in PRODUCTS))
        macro["arms"][arm]["FP"] = int(sum(metrics[p]["arms"][arm]["FP"] for p in PRODUCTS))
        macro["arms"][arm]["FN"] = int(sum(metrics[p]["arms"][arm]["FN"] for p in PRODUCTS))
    for pair in ("B-cap_minus_B0", "B-cap_minus_B-count-fixed",
                 "B-cap_minus_B-mask-fixed", "B-mask-fixed_minus_B-count-fixed"):
        macro["pairwise_delta_FNR"][pair] = float(np.mean([
            metrics[p]["pairwise_delta_FNR"][pair] for p in PRODUCTS]))
    macro["paired_Bcap_vs_B-mask-fixed"] = {
        key: int(sum(metrics[p]["paired_Bcap_vs_B-mask-fixed"][key] for p in PRODUCTS))
        for key in metrics[PRODUCTS[0]]["paired_Bcap_vs_B-mask-fixed"]}

    delta = macro["pairwise_delta_FNR"]["B-cap_minus_B-mask-fixed"]
    ci = bootstrap["equal_product_macro_delta_FNR"]["ci95_percentile"]
    product_direction = all(metrics[p]["pairwise_delta_FNR"]["B-cap_minus_B-mask-fixed"] > 0
                            for p in PRODUCTS)
    time_reversal = temporal["equal_product_macro"]["leave_one_block_out_sign_reversal"]
    delta_explore = 0.01
    if ci[0] > delta_explore and product_direction and not time_reversal:
        verdict = "MASK_INCREMENT_SUPPORTED"
    elif ci[0] >= -delta_explore and ci[1] <= delta_explore and all(
            abs(metrics[p]["pairwise_delta_FNR"]["B-cap_minus_B-mask-fixed"]) <= delta_explore
            for p in PRODUCTS):
        verdict = "SIMPLE_BINARY_PRACTICALLY_COMPARABLE"
    elif ci[1] < -delta_explore and not any(
            metrics[p]["pairwise_delta_FNR"]["B-cap_minus_B-mask-fixed"] > delta_explore
            for p in PRODUCTS):
        verdict = "BINARY_ADVANTAGE"
    else:
        verdict = "INSUFFICIENT_EVIDENCE"

    c64_eligible = int(preflight["c64_eligible_full_five_view_groups_total"])
    object_calibration = {
        "status": "NOT_EVALUABLE" if c64_eligible == 0 else "ELIGIBILITY_REQUIRES_REVIEW",
        "eligible_independent_full_five_view_normal_groups": c64_eligible,
        "porcelain_c64_views": int(preflight["products"]["porcelain_doll"]["c64_view_count"]),
        "porcelain_c64_distinct_single_view_groups": int(preflight["products"]["porcelain_doll"]["c64_distinct_group_count"]),
        "sim_c64_views": int(preflight["products"]["sim_card_set"]["c64_view_count"]),
        "sim_c64_distinct_single_view_groups": int(preflight["products"]["sim_card_set"]["c64_distinct_group_count"]),
        "reason": "Each product's authorized C64 cache contains 64 distinct groups with one camera view each; it cannot calibrate five-view object maxima.",
        "test_normal_labels_used_for_calibration": False,
        "minimum_future_input": "independent non-Support/non-selection/non-test normal objects with all five aligned frozen view features and provenance, plus each branch's C1/C0 score state at the frozen calibration trigger times",
    }
    result = {
        "schema": "abmg.m1w3.offline_fpr_cap_results.v1",
        "status": "COMPLETE", "verdict": verdict,
        "primary_estimand": "equal-product macro of product-specific FNR(B-cap)-FNR(B-mask-fixed) under each product's FPR<=0.10 achievable ROC endpoint",
        "delta_direction": "positive favors Mask-fixed",
        "locked_alpha": ALPHA, "exploratory_delta": delta_explore,
        "threshold_selection": "maximum TPR subject to FPR<=alpha; complete score ties; tie-break lower FPR then higher real threshold; all-negative nextafter(max,+inf) included",
        "offline_endpoint_warning": "Sealed test group labels participate in threshold selection; this is an offline ROC attainable-point diagnostic, not a deployment threshold or independent calibration estimate.",
        "products": {p: {
            "group_count": metrics[p]["group_count"],
            "positive_groups": metrics[p]["positive_groups"],
            "negative_groups": metrics[p]["negative_groups"],
            "arms": metrics[p]["arms"],
            "pairwise_delta_FNR": metrics[p]["pairwise_delta_FNR"],
            "paired_Bcap_vs_B-mask-fixed": metrics[p]["paired_Bcap_vs_B-mask-fixed"],
            "identity_and_C0_candidate_checks": identity_checks[p],
        } for p in PRODUCTS},
        "equal_product_macro": macro,
        "main_delta_FNR_bootstrap": bootstrap,
        "temporal_direction_check": temporal,
        "object_calibration": object_calibration,
        "historic_M1W2_count_vs_mask_mechanism_reference": {
            "B-mask-fixed_minus_B-count-fixed_equal_product_AUROC": 0.012975,
            "paired_time_block_95ci": [0.007078, 0.019306],
            "status": "prior R2 development result; not a B-cap comparison",
        },
        "all_labels_used_after_global_Bcap_seal": True,
        "view_level_truth_inferred_from_group_label": False,
        "type_fields_read": 0,
        "identity_row_values_included": False,
    }
    result_path = run_root / "offline_fpr_cap_results.local-only.json"
    result_path.write_text(json.dumps(result, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":"), allow_nan=False) + "\n",
                           encoding="utf-8")
    write_path = run_root / "write_mechanism_summary.local-only.json"
    write_path.write_text(json.dumps({
        "schema": "abmg.m1w3.write_mechanism_summary.v1",
        "status": "COMPLETE", "products": writes,
        "C0_and_C1_interpretation_separated": True,
        "event_level_identity_or_label_rows_included": False,
    }, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({"status": "COMPLETE", "verdict": verdict,
                      "products": {p: {"arms": metrics[p]["arms"],
                                       "deltas": metrics[p]["pairwise_delta_FNR"],
                                       "paired": metrics[p]["paired_Bcap_vs_B-mask-fixed"]}
                                   for p in PRODUCTS},
                      "macro": macro,
                      "main_delta_ci95": bootstrap["equal_product_macro_delta_FNR"],
                      "bootstrap_replicates_valid": bootstrap["valid_replicates"],
                      "object_calibration": {k: object_calibration[k] for k in
                          ("status", "eligible_independent_full_five_view_normal_groups")}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
