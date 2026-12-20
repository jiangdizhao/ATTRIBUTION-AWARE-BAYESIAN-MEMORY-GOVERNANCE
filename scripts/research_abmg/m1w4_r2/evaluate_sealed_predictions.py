"""Evaluate only after the frozen calibration and prediction seals exist.

The evaluator reads the authorized R2 object-level Binary truth projection
after both seals verify. It selectively decodes group identity, group order,
and binary labels; it never opens image, Mask, Type, or source test JSON data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PRODUCTS = ("porcelain_doll", "sim_card_set")
ARMS = ("B-cap", "B-mask-fixed")
BLOCK_LENGTH = 25
BOOTSTRAP_VALID = 2000
BOOTSTRAP_MAX_ATTEMPTS = 20000
BOOTSTRAP_SEED = 20261218
FPR_LIMIT = 0.10
DELTA = 0.01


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


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                         allow_nan=False).encode("utf-8") + b"\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(payload).hexdigest()


def process_rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def selective_json(path: Path, fields: set[str], r2: Any) -> dict[str, Any]:
    return r2._object_selective_raw(Path(path).read_bytes(), fields)


def validate_seal(path: Path, expected_status: str) -> dict[str, Any]:
    row = read_json(path)
    seal = row.get("seal_sha256")
    payload = {key: value for key, value in row.items() if key != "seal_sha256"}
    if row.get("status") != expected_status or seal != canonical_sha256(payload):
        raise RuntimeError(f"Seal validation failed: {path.name}")
    return row


def read_prediction_rows(path: Path, r2: Any) -> dict[str, dict[int, dict[str, Any]]]:
    wanted = {"product", "group_id", "group_index", "object_scores", "thresholds",
              "predictions", "threshold_source_state_index", "score_source_state_signature"}
    result: dict[str, dict[int, dict[str, Any]]] = {product: {} for product in PRODUCTS}
    with path.open("rb") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = r2._object_selective_raw(line, wanted)
            product = str(row["product"])
            if product not in result:
                raise RuntimeError("A sealed prediction includes an unexpected product")
            group_index = int(row["group_index"])
            if group_index in result[product]:
                raise RuntimeError("Sealed object predictions contain duplicate group indices")
            for arm in ARMS:
                score = float(row["object_scores"][arm])
                threshold = float(row["thresholds"][arm])
                prediction = int(row["predictions"][arm])
                if not np.isfinite(score) or not np.isfinite(threshold) or prediction not in (0, 1):
                    raise RuntimeError("Sealed object prediction has invalid score/threshold/label")
                if prediction != int(score >= threshold):
                    raise RuntimeError("Sealed object hard prediction does not match its score/threshold")
            result[product][group_index] = row
    for product, rows in result.items():
        expected = 758 if product == "porcelain_doll" else 757
        if sorted(rows) != list(range(expected)):
            raise RuntimeError(f"Sealed prediction coverage is incomplete for {product}")
    return result


def verify_source_object_maxima(*, product: str, sealed_rows: dict[int, dict[str, Any]],
                                r2_root: Path, w3_root: Path, r2: Any) -> dict[str, int]:
    sources = {
        "B-mask-fixed": r2_root / product / "sealed_predictions.jsonl",
        "B-cap": w3_root / product / "sealed_predictions.local-only.jsonl",
    }
    if not sources["B-cap"].is_file():
        sources["B-cap"] = w3_root / product / "sealed_predictions.jsonl"
    maximum_by_arm: dict[str, dict[int, dict[int, tuple[float, str, str]]]] = {
        arm: {} for arm in ARMS}
    for arm, path in sources.items():
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                wanted = {"arm", "event_id", "group_id", "group_index", "camera_id", "score", "state_signature"}
                row = r2._object_selective_raw(line, wanted)
                if arm == "B-mask-fixed" and row.get("arm") != arm:
                    continue
                group_index, camera = int(row["group_index"]), int(row["camera_id"])
                group = maximum_by_arm[arm].setdefault(group_index, {})
                if camera in group:
                    raise RuntimeError("Frozen source view scores duplicate an object camera")
                group[camera] = (float(row["score"]), str(row["group_id"]),
                                 str(row["state_signature"]))
    expected_views = 3790 if product == "porcelain_doll" else 3785
    for arm in ARMS:
        groups = maximum_by_arm[arm]
        if len(groups) != len(sealed_rows) or sum(len(rows) for rows in groups.values()) != expected_views:
            raise RuntimeError("Frozen score source view/object counts differ from the sealed predictions")
        for group_index, sealed in sealed_rows.items():
            views = groups.get(group_index, {})
            if sorted(views) != [1, 2, 3, 4, 5]:
                raise RuntimeError("Frozen score source has an incomplete C1-C5 object")
            group_ids = {entry[1] for entry in views.values()}
            signatures = {entry[2] for entry in views.values()}
            if (group_ids != {str(sealed["group_id"])} or len(signatures) != 1
                    or next(iter(group_ids)) != str(sealed["group_id"])):
                raise RuntimeError("Frozen score source identity/state differs from sealed object prediction")
            source_max = max(entry[0] for entry in views.values())
            if source_max != float(sealed["object_scores"][arm]):
                raise RuntimeError("Sealed object score is not the exact maximum of its five frozen view scores")
    return {"B-mask-fixed_view_scores_verified": expected_views,
            "B-cap_view_scores_verified": expected_views,
            "object_scores_verified": len(sealed_rows)}


def read_truth_projection(path: Path, r2: Any) -> dict[str, Any]:
    # Deliberately decode no arm scores, historical thresholds, or per-group
    # prediction fields from the private R2 evaluation projection.
    row = selective_json(path, {"group_ids", "labels", "group_indices"}, r2)
    ids = [str(value) for value in row["group_ids"]]
    labels = np.asarray(row["labels"], dtype=np.int8)
    indices = np.asarray(row["group_indices"], dtype=np.int64)
    if (len(ids) != len(labels) or len(indices) != len(labels)
            or len(set(ids)) != len(ids) or len(set(indices.tolist())) != len(indices)
            or not set(np.unique(labels)).issubset({0, 1})):
        raise RuntimeError("Authorized object-level R2 Binary projection is malformed")
    if len(np.unique(labels)) != 2:
        raise RuntimeError("R2 object-level Binary projection lacks both classes")
    return {"group_ids": ids, "labels": labels, "group_indices": indices}


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int8)
    pred = np.asarray(predictions, dtype=np.int8)
    tp = int(np.count_nonzero((y == 1) & (pred == 1)))
    tn = int(np.count_nonzero((y == 0) & (pred == 0)))
    fp = int(np.count_nonzero((y == 0) & (pred == 1)))
    fn = int(np.count_nonzero((y == 1) & (pred == 0)))
    positives, negatives = int(np.count_nonzero(y == 1)), int(np.count_nonzero(y == 0))
    fpr = fp / negatives if negatives else None
    fnr = fn / positives if positives else None
    ber = (fpr + fnr) / 2 if fpr is not None and fnr is not None else None
    return {"normal_objects": negatives, "anomaly_objects": positives,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "FPR": fpr, "FNR": fnr, "BER": ber}


def paired_error_changes(labels: np.ndarray, cap: np.ndarray,
                         mask: np.ndarray) -> dict[str, int]:
    y = np.asarray(labels, dtype=np.int8)
    cap = np.asarray(cap, dtype=np.int8)
    mask = np.asarray(mask, dtype=np.int8)
    cap_err = cap != y
    mask_err = mask != y
    return {
        "FP_fixed_by_Mask": int(np.count_nonzero((y == 0) & (cap == 1) & (mask == 0))),
        "new_FP_from_Mask": int(np.count_nonzero((y == 0) & (cap == 0) & (mask == 1))),
        "FN_fixed_by_Mask": int(np.count_nonzero((y == 1) & (cap == 0) & (mask == 1))),
        "new_FN_from_Mask": int(np.count_nonzero((y == 1) & (cap == 1) & (mask == 0))),
        "total_error_repairs": int(np.count_nonzero(cap_err & ~mask_err)),
        "total_new_harms": int(np.count_nonzero(~cap_err & mask_err)),
        "net_correct_object_change": int(np.count_nonzero(~mask_err) - np.count_nonzero(~cap_err)),
    }


def circular_block_indices(n: int, length: int, rng: np.random.Generator) -> np.ndarray:
    indices: list[int] = []
    while len(indices) < n:
        start = int(rng.integers(0, n))
        indices.extend((start + step) % n for step in range(length))
    return np.asarray(indices[:n], dtype=np.int64)


def delta_fnr(labels: np.ndarray, cap: np.ndarray, mask: np.ndarray) -> float | None:
    positives = int(np.count_nonzero(labels == 1))
    if positives == 0:
        return None
    cap_fnr = float(np.count_nonzero((labels == 1) & (cap == 0)) / positives)
    mask_fnr = float(np.count_nonzero((labels == 1) & (mask == 0)) / positives)
    return cap_fnr - mask_fnr


def summarize_samples(values: list[float]) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    return {"ci95_percentile": [float(np.quantile(array, 0.025)),
                                float(np.quantile(array, 0.975))],
            "bootstrap_median": float(np.quantile(array, 0.5)),
            "bootstrap_mean": float(array.mean()),
            "valid_replicates": int(len(array))}


def paired_block_bootstrap(data: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    product_samples: dict[str, list[float]] = {product: [] for product in PRODUCTS}
    macro_samples: list[float] = []
    attempts = 0
    while len(macro_samples) < BOOTSTRAP_VALID and attempts < BOOTSTRAP_MAX_ATTEMPTS:
        attempts += 1
        deltas: dict[str, float] = {}
        valid = True
        for product in PRODUCTS:
            source = data[product]
            ix = circular_block_indices(len(source["labels"]), BLOCK_LENGTH, rng)
            y = source["labels"][ix]
            # Keep the M1-W3 validity rule: each product resample must retain
            # both classes. Thresholds and hard predictions remain fixed.
            if len(np.unique(y)) != 2:
                valid = False
                break
            delta = delta_fnr(y, source["predictions"]["B-cap"][ix],
                              source["predictions"]["B-mask-fixed"][ix])
            if delta is None:
                valid = False
                break
            deltas[product] = delta
        if valid:
            for product in PRODUCTS:
                product_samples[product].append(deltas[product])
            macro_samples.append(float(np.mean([deltas[product] for product in PRODUCTS])))
    if len(macro_samples) != BOOTSTRAP_VALID:
        raise RuntimeError("Could not obtain the locked 2,000 valid paired block replicates")
    return {
        "method": "paired circular moving-block bootstrap of sealed hard predictions; thresholds fixed",
        "block_length_object_groups": BLOCK_LENGTH, "seed": BOOTSTRAP_SEED,
        "valid_replicates_requested": BOOTSTRAP_VALID,
        "valid_replicates": len(macro_samples), "attempts": attempts,
        "invalid_resamples": attempts - len(macro_samples),
        "same_product_indices_used_for_both_arms": True,
        "products_sampled_separately_then_equal_weighted": True,
        "product_delta_FNR": {product: summarize_samples(product_samples[product])
                              for product in PRODUCTS},
        "equal_product_macro_delta_FNR": summarize_samples(macro_samples),
        "scope_limit": "conditional on this realized calibration and threshold trajectory; excludes finite calibration-set, alternate online trajectory, and cross-product population uncertainty",
    }


def time_direction_check(data: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    product_blocks: dict[str, list[dict[str, Any]]] = {}
    loo_macro: list[dict[str, Any]] = []
    for product in PRODUCTS:
        source = data[product]
        y, cap, mask = (source["labels"], source["predictions"]["B-cap"],
                        source["predictions"]["B-mask-fixed"])
        blocks = [np.asarray(ix, dtype=np.int64) for ix in np.array_split(
            np.arange(len(y), dtype=np.int64), 10)]
        rows = []
        for number, ix in enumerate(blocks, 1):
            rows.append({"block": number, "start_group_index": int(source["group_indices"][ix[0]]),
                         "end_group_index": int(source["group_indices"][ix[-1]]),
                         "object_count": int(len(ix)), "positive_objects": int(y[ix].sum()),
                         "negative_objects": int(len(ix) - y[ix].sum()),
                         "delta_FNR_Bcap_minus_Bmask": delta_fnr(y[ix], cap[ix], mask[ix])})
        product_blocks[product] = rows
    for number in range(10):
        deltas = {}
        for product in PRODUCTS:
            source = data[product]
            omitted = np.array_split(np.arange(len(source["labels"]), dtype=np.int64), 10)[number]
            keep = np.ones(len(source["labels"]), dtype=bool)
            keep[omitted] = False
            d = delta_fnr(source["labels"][keep], source["predictions"]["B-cap"][keep],
                          source["predictions"]["B-mask-fixed"][keep])
            deltas[product] = d
        macro = None if any(value is None for value in deltas.values()) else float(np.mean(list(deltas.values())))
        loo_macro.append({"excluded_block": number + 1, "product_delta_FNR": deltas,
                          "equal_product_macro_delta_FNR": macro})
    full_macro = float(np.mean([
        delta_fnr(data[p]["labels"], data[p]["predictions"]["B-cap"],
                  data[p]["predictions"]["B-mask-fixed"])
        for p in PRODUCTS]))
    reversals = [row for row in loo_macro if row["equal_product_macro_delta_FNR"] is not None
                 and np.sign(row["equal_product_macro_delta_FNR"]) != np.sign(full_macro)]
    return {"method": "10 contiguous chronological deciles; realized hard predictions and thresholds fixed",
            "product_blocks": product_blocks,
            "leave_one_block_out_equal_product_macro": loo_macro,
            "full_stream_equal_product_macro_delta_FNR": full_macro,
            "leave_one_block_out_sign_reversals": len(reversals),
            "leave_one_block_out_sign_stable": len(reversals) == 0}


def threshold_summary(trajectory_path: Path, r2: Any) -> dict[str, Any]:
    fields = {"product", "state_index", "query_count", "sample_count", "k_1based", "alpha",
              "effective_start_group_index", "arms"}
    by_product: dict[str, list[dict[str, Any]]] = {product: [] for product in PRODUCTS}
    with trajectory_path.open("rb") as stream:
        for line in stream:
            if line.strip():
                row = r2._object_selective_raw(line, fields)
                by_product[str(row["product"])].append(row)
    result: dict[str, Any] = {}
    for product, rows in by_product.items():
        rows.sort(key=lambda row: int(row["state_index"]))
        if not rows or [int(row["state_index"]) for row in rows] != list(range(len(rows))):
            raise RuntimeError("Threshold trajectory state sequence is incomplete")
        arms = {}
        for arm in ARMS:
            clip_rows = [row["arms"][arm] for row in rows[1:]]
            thresholds = [float(row["arms"][arm]["threshold_effective"]) for row in rows]
            rates = [float(row["arms"][arm]["empirical_normal_exceedance_rate"]) for row in rows]
            arms[arm] = {
                "initial_threshold": thresholds[0], "final_threshold": thresholds[-1],
                "min_effective_threshold": float(min(thresholds)),
                "max_effective_threshold": float(max(thresholds)),
                "refreshes": len(clip_rows),
                "clipped_refreshes": sum(row["clip_direction"] != "NONE" for row in clip_rows),
                "clip_up_count": sum(row["clip_direction"] == "UP" for row in clip_rows),
                "clip_down_count": sum(row["clip_direction"] == "DOWN" for row in clip_rows),
                "mean_empirical_normal_exceedance_rate_across_states": float(np.mean(rates)),
                "min_empirical_normal_exceedance_rate": float(min(rates)),
                "max_empirical_normal_exceedance_rate": float(max(rates)),
            }
        result[product] = {"normal_calibration_objects": int(rows[0]["sample_count"]),
                           "k_1based": int(rows[0]["k_1based"]), "alpha": float(rows[0]["alpha"]),
                           "state_count": len(rows), "arms": arms}
    return result


def final_verdict(product_results: dict[str, Any], bootstrap: dict[str, Any],
                  time_check: dict[str, Any]) -> str:
    macro = bootstrap["equal_product_macro_delta_FNR"]["ci95_percentile"]
    product_delta = {product: product_results[product]["delta_FNR_Bcap_minus_Bmask"]
                     for product in PRODUCTS}
    fpr_pass = all(product_results[p]["arms"][arm]["FPR"] <= FPR_LIMIT
                   for p in PRODUCTS for arm in ARMS)
    if not fpr_pass:
        return "FPR_CONSTRAINT_NOT_MET"
    if (macro[0] > DELTA and all(value > 0 for value in product_delta.values())
            and time_check["leave_one_block_out_sign_stable"]):
        return "MASK_INCREMENT_SUPPORTED_UNDER_CALIBRATION"
    if (macro[0] >= -DELTA and macro[1] <= DELTA
            and all(value >= -DELTA for value in product_delta.values())):
        return "SIMPLE_BINARY_PRACTICALLY_COMPARABLE"
    if (macro[1] < -DELTA and all(value < 0 for value in product_delta.values())
            and time_check["leave_one_block_out_sign_stable"]):
        return "BINARY_ADVANTAGE"
    return "INSUFFICIENT_EVIDENCE"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2-root", type=Path, required=True)
    parser.add_argument("--w3-root", type=Path, required=True)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args()
    if Path(__import__("sys").prefix).name.lower() != "torch":
        raise RuntimeError("M1-W4-R2 evaluation must use the authorized torch environment")
    if str(args.repo_root.resolve()) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(args.repo_root.resolve()))
    from scripts.research_abmg.m1w2_r1 import run_m1w2_r1 as r2
    from sklearn.metrics import average_precision_score, roc_auc_score

    r2_root, w3_root, local_root = args.r2_root.resolve(), args.w3_root.resolve(), args.local_root.resolve()
    if (local_root / "evaluation_results.local-only.json").exists():
        raise FileExistsError("Refusing to overwrite an existing M1-W4-R2 evaluation result")
    lock_path = args.repo_root.resolve() / "docs/research_preparation/abmg_m1w4_r2_archive/ANALYSIS_LOCK.md"
    lock_sha = sha256_file(lock_path)
    recovery = read_json(local_root / "state_recovery.local-only.json")
    coverage = read_json(local_root / "state_coverage.local-only.json")
    calibration_seal = validate_seal(local_root / "calibration_seal.local-only.json",
                                     "SEALED_BEFORE_TEST_SCORES")
    prediction_seal = validate_seal(local_root / "prediction_seal.local-only.json",
                                     "SEALED_BEFORE_TEST_TRUTH")
    if (recovery.get("status") != "PASS" or coverage.get("status") != "PASS"
            or recovery.get("analysis_lock_sha256") != lock_sha
            or calibration_seal.get("analysis_lock_sha256") != lock_sha
            or prediction_seal.get("analysis_lock_sha256") != lock_sha
            or prediction_seal.get("calibration_seal_sha256") != calibration_seal.get("seal_sha256")
            or calibration_seal.get("test_prediction_score_sources_read") is not False
            or prediction_seal.get("test_truth_read") is not False):
        raise RuntimeError("Pre-evaluation seals, recovery, or frozen analysis lock do not agree")
    trajectory_path = local_root / "threshold_trajectory.local-only.jsonl"
    predictions_path = local_root / "sealed_predictions.local-only.jsonl"
    if (sha256_file(trajectory_path) != calibration_seal.get("threshold_trajectory_sha256")
            or sha256_file(predictions_path) != prediction_seal.get("prediction_rows_sha256")):
        raise RuntimeError("A sealed calibration or prediction artifact changed after sealing")

    # Verify source receipts before associating any test truth.
    r2_global = read_json(r2_root / "global_seal.local-only.json")
    w3_global = read_json(w3_root / "global_seal.local-only.json")
    for product in PRODUCTS:
        source = prediction_seal["source_prediction_receipts"][product]
        mask_path = r2_root / product / "sealed_predictions.jsonl"
        cap_path = w3_root / product / "sealed_predictions.local-only.jsonl"
        if not cap_path.is_file():
            cap_path = w3_root / product / "sealed_predictions.jsonl"
        if (sha256_file(mask_path) != source["r2_mask_prediction_sha256"]
                or sha256_file(cap_path) != source["m1w3_cap_prediction_sha256"]
                or source["r2_mask_prediction_sha256"] != r2_global["products"][product]["prediction_sha256"]
                or source["m1w3_cap_prediction_sha256"] != w3_global["products"][product]["prediction_sha256"]):
            raise RuntimeError("Authorized frozen R2/M1-W3 score sources differ from the prediction seal")

    prediction_rows = read_prediction_rows(predictions_path, r2)
    thresholds = threshold_summary(trajectory_path, r2)
    source_score_checks = {
        product: verify_source_object_maxima(product=product,
                                             sealed_rows=prediction_rows[product],
                                             r2_root=r2_root, w3_root=w3_root, r2=r2)
        for product in PRODUCTS
    }
    # D authorization begins here: both threshold and object prediction streams
    # have durable, verified seals. Read only the R2 group identity/order and
    # object-level Binary labels; leave all historical score fields undecoded.
    started = time.perf_counter()
    process_started = time.process_time()
    data: dict[str, dict[str, np.ndarray]] = {}
    product_results: dict[str, Any] = {}
    for product in PRODUCTS:
        truth_path = r2_root / product / "per_group_evaluation.local-only.json"
        truth = read_truth_projection(truth_path, r2)
        rows_by_index = prediction_rows[product]
        if len(rows_by_index) != len(truth["labels"]):
            raise RuntimeError("Prediction and authorized Binary object truth counts differ")
        ordered_predictions = [rows_by_index[index] for index in sorted(rows_by_index)]
        pred_ids = [str(row["group_id"]) for row in ordered_predictions]
        pred_indices = np.asarray([int(row["group_index"]) for row in ordered_predictions], dtype=np.int64)
        if (pred_ids != truth["group_ids"]
                or not np.array_equal(pred_indices, truth["group_indices"])):
            raise RuntimeError("Sealed predictions do not align exactly with R2 object-level Binary truth order")
        labels = truth["labels"]
        scores = {arm: np.asarray([float(row["object_scores"][arm]) for row in ordered_predictions], dtype=np.float64)
                  for arm in ARMS}
        predictions = {arm: np.asarray([int(row["predictions"][arm]) for row in ordered_predictions], dtype=np.int8)
                       for arm in ARMS}
        arms = {}
        for arm in ARMS:
            arms[arm] = {
                **binary_metrics(labels, predictions[arm]),
                "AUROC": float(roc_auc_score(labels, scores[arm])),
                "AP": float(average_precision_score(labels, scores[arm])),
            }
        repairs = paired_error_changes(labels, predictions["B-cap"], predictions["B-mask-fixed"])
        product_results[product] = {
            "object_count": int(len(labels)), "normal_objects": int(np.count_nonzero(labels == 0)),
            "anomaly_objects": int(np.count_nonzero(labels == 1)), "arms": arms,
            "delta_FNR_Bcap_minus_Bmask": float(arms["B-cap"]["FNR"] - arms["B-mask-fixed"]["FNR"]),
            "delta_FPR_Bcap_minus_Bmask": float(arms["B-cap"]["FPR"] - arms["B-mask-fixed"]["FPR"]),
            "paired_repairs_and_harms": repairs,
            "source_score_identity": {
                "R2_B_mask_source_view_rows": int(prediction_seal["source_prediction_receipts"][product]["mask_view_rows"]),
                "M1W3_B_cap_source_view_rows": int(prediction_seal["source_prediction_receipts"][product]["cap_view_rows"]),
                **source_score_checks[product],
                "object_order_matches_R2_truth_projection": True,
            },
            "calibration_threshold_summary": thresholds[product],
        }
        data[product] = {"labels": labels, "group_indices": truth["group_indices"],
                         "predictions": predictions, "scores": scores}

    bootstrap = paired_block_bootstrap(data)
    time_check = time_direction_check(data)
    verdict = final_verdict(product_results, bootstrap, time_check)
    fpr_pass = all(product_results[p]["arms"][arm]["FPR"] <= FPR_LIMIT
                   for p in PRODUCTS for arm in ARMS)
    macro_delta = float(np.mean([product_results[p]["delta_FNR_Bcap_minus_Bmask"] for p in PRODUCTS]))
    aggregate = {
        "schema": "abmg.m1w4_r2.postseal_evaluation.v1",
        "status": "COMPLETE", "verdict": verdict,
        "analysis_lock_sha256": lock_sha,
        "calibration_seal_sha256": calibration_seal["seal_sha256"],
        "prediction_seal_sha256": prediction_seal["seal_sha256"],
        "primary_endpoint": "equal-product macro of FNR(B-cap)-FNR(B-mask-fixed) at independently calibrated frozen thresholds",
        "positive_delta_favors_B_mask_fixed": True,
        "fpr_limit": FPR_LIMIT, "practical_fnr_margin": DELTA,
        "actual_fpr_constraint_met": fpr_pass,
        "products": product_results,
        "equal_product_macro": {
            "delta_FNR_Bcap_minus_Bmask": macro_delta,
            "delta_FPR_Bcap_minus_Bmask": float(np.mean([product_results[p]["delta_FPR_Bcap_minus_Bmask"] for p in PRODUCTS])),
            "arms": {arm: {metric: float(np.mean([product_results[p]["arms"][arm][metric] for p in PRODUCTS]))
                            for metric in ("FPR", "FNR", "BER", "AUROC", "AP")}
                     for arm in ARMS},
        },
        "paired_block_bootstrap": bootstrap,
        "time_direction_check": time_check,
        "limitations": [
            "Inference is conditional on the realized independent-normal calibration objects and realized online memory/threshold trajectories.",
            "The interval does not cover finite calibration-set sampling, alternate online learning trajectories, or a population of products.",
            "Results are from an already exposed development stream, not an unexposed external confirmation.",
            "Physical serial uniqueness is inferred from official dataset sample keys and is not independently verified.",
        ],
        "labels_read_after_verified_seals": True,
        "test_images_read": False, "mask_fields_decoded": 0, "type_fields_decoded": 0,
        "wall_seconds": time.perf_counter() - started,
        "process_cpu_seconds": time.process_time() - process_started,
        "resources": {"cpu_model": platform.processor() or platform.machine(),
                      "architecture": platform.machine(), "logical_cpu_count": os.cpu_count(),
                      "process_rss_bytes": process_rss_bytes(),
                      "gpu_compute_used": False},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    aggregate["result_sha256"] = canonical_sha256(aggregate)
    write_json(local_root / "evaluation_results.local-only.json", aggregate)
    safe = {key: value for key, value in aggregate.items()
            if key not in {"analysis_lock_sha256", "calibration_seal_sha256", "prediction_seal_sha256"}}
    write_json(local_root / "SAFE_EVALUATION_RESULTS.local-only.json", safe)
    print(json.dumps({"status": aggregate["status"], "verdict": verdict,
                      "delta_FNR_macro": macro_delta,
                      "delta_FNR_ci95": bootstrap["equal_product_macro_delta_FNR"]["ci95_percentile"],
                      "fpr_constraint_met": fpr_pass,
                      "test_truth_read_after_prediction_seal": True}, indent=2))


if __name__ == "__main__":
    main()
