#!/usr/bin/env python3
"""Post-seal, aggregate-only reclassification of the existing R1 references.

No row identifiers, labels, or scores are written to output. The group label
column is consumed only inside this sealed evaluator after final-seal checks.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from collections import defaultdict

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RUN = os.path.join(ROOT, "outputs", "research_abmg", "m1w1", "real_attempt_20261202_05")
ARCHIVE = os.path.join(ROOT, "docs", "research_preparation", "abmg_m1w1_archive", "campaign_metrics_summary.json")
# Keep any rerun output in the ignored, route-specific local receipts folder.
OUT = os.path.join(ROOT, "outputs", "research_abmg", "m1w2_mask_vs_count_20261216_01")
PRODUCTS = {"porcelain_doll": 758, "sim_card_set": 757}
BRANCHES = ("B0", "B1", "B2")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def confusion(labels, predictions):
    out = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for y, pred in zip(labels, predictions):
        if y == 1 and pred == 1:
            out["TP"] += 1
        elif y == 0 and pred == 0:
            out["TN"] += 1
        elif y == 0 and pred == 1:
            out["FP"] += 1
        else:
            out["FN"] += 1
    positives = out["TP"] + out["FN"]
    negatives = out["TN"] + out["FP"]
    fnr = out["FN"] / positives if positives else None
    fpr = out["FP"] / negatives if negatives else None
    ber = (fnr + fpr) / 2 if fnr is not None and fpr is not None else None
    return {**out, "FNR": fnr, "FPR": fpr, "BER": ber}


def read_and_verify_sealed_views(product):
    base = os.path.join(RUN, product)
    seal = read_json(os.path.join(base, "final_seal.json"))
    if seal.get("status") != "SEALED_COMPLETE" or seal.get("group_predictions_contain_no_labels") is not True:
        raise RuntimeError("A product did not pass the recorded final-seal gate.")
    if sha256(os.path.join(base, "sealed_predictions.jsonl")) != seal.get("prediction_file_sha256"):
        raise RuntimeError("Sealed prediction digest did not match the final seal.")
    if sha256(os.path.join(base, "group_seals.jsonl")) != seal.get("group_seal_file_sha256"):
        raise RuntimeError("Group-seal digest did not match the final seal.")

    by_branch_group = {b: defaultdict(list) for b in BRANCHES}
    with open(os.path.join(base, "sealed_predictions.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            branch = row.get("branch")
            if row.get("product") != product or branch not in BRANCHES:
                continue
            by_branch_group[branch][row["group_id"]].append({
                "camera": int(row["camera_id"]),
                "score": float(row["score"]),
                "threshold": float(row["threshold"]),
            })
    expected = PRODUCTS[product]
    for branch in BRANCHES:
        if len(by_branch_group[branch]) != expected:
            raise RuntimeError("Sealed prediction group count mismatch.")
        for views in by_branch_group[branch].values():
            if sorted(v["camera"] for v in views) != [1, 2, 3, 4, 5]:
                raise RuntimeError("A sealed group does not contain the registered five views.")
    return by_branch_group, seal


def evaluate_product(product, baseline_product):
    views, seal = read_and_verify_sealed_views(product)
    base = os.path.join(RUN, product)
    rows = {branch: {} for branch in BRANCHES}
    with open(os.path.join(base, "per_group_scores.csv"), "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            branch = row["branch"]
            if row["product"] != product or branch not in BRANCHES:
                continue
            gid = row["group_id"]
            if gid in rows[branch]:
                raise RuntimeError("Duplicate group row in sealed evaluator output.")
            rows[branch][gid] = {
                "label": int(row["group_label"]),
                "score": float(row["group_score"]),
                "own_threshold": float(row["group_threshold"]),
            }
    if any(len(rows[b]) != PRODUCTS[product] for b in BRANCHES):
        raise RuntimeError("Sealed evaluator group-row count mismatch.")

    gids = set(rows["B0"])
    if any(set(rows[b]) != gids for b in BRANCHES):
        raise RuntimeError("Branch group pairing mismatch.")
    tau0 = {}
    labels = {}
    for gid in gids:
        labels_for_group = {rows[b][gid]["label"] for b in BRANCHES}
        if len(labels_for_group) != 1:
            raise RuntimeError("Branch labels disagree within a sealed group.")
        labels[gid] = labels_for_group.pop()
        tau0[gid] = rows["B0"][gid]["own_threshold"]
        for branch in BRANCHES:
            view_rows = views[branch][gid]
            group_max = max(v["score"] for v in view_rows)
            if abs(group_max - rows[branch][gid]["score"]) > 1e-7:
                raise RuntimeError("Stored group maximum does not match sealed view scores.")
            if any(abs(v["threshold"] - rows[branch][gid]["own_threshold"]) > 1e-10 for v in view_rows):
                raise RuntimeError("Per-view and group threshold records disagree.")
            if abs(rows[branch][gid]["own_threshold"] - tau0[gid]) > 1e-10 and branch == "B0":
                raise RuntimeError("B0 common-threshold schedule mismatch.")

    result = {
        "product": product,
        "seal_status": seal["status"],
        "groups": len(gids),
        "common_threshold_source": "B0 recorded group_threshold at the same pre-group position",
        "branches": {},
    }
    predictions_common = {}
    predictions_own = {}
    for branch in BRANCHES:
        ys = [labels[gid] for gid in gids]
        common_pred = [int(rows[branch][gid]["score"] >= tau0[gid]) for gid in gids]
        own_pred = [int(rows[branch][gid]["score"] >= rows[branch][gid]["own_threshold"]) for gid in gids]
        predictions_common[branch] = dict(zip(gids, common_pred))
        predictions_own[branch] = dict(zip(gids, own_pred))
        common_cm = confusion(ys, common_pred)
        own_cm = confusion(ys, own_pred)
        expected_cm = baseline_product["metrics"][branch]["confusion"]
        if any(own_cm[k] != expected_cm[k] for k in ("TP", "TN", "FP", "FN")):
            raise RuntimeError("Original threshold confusion does not reproduce the archived aggregate.")
        result["branches"][branch] = {
            "AUROC_existing_score_metric": baseline_product["metrics"][branch]["AUROC"],
            "AP_existing_score_metric": baseline_product["metrics"][branch]["AP"],
            "common_B0_schedule": common_cm,
            "own_R1_confusion": own_cm,
            "own_R1_schedule_integrity_check": "PASS",
        }

    for branch in ("B1", "B2"):
        repairs = harms = 0
        for gid, y in labels.items():
            b0_wrong = predictions_common["B0"][gid] != y
            arm_wrong = predictions_common[branch][gid] != y
            if b0_wrong and not arm_wrong:
                repairs += 1
            elif not b0_wrong and arm_wrong:
                harms += 1
        result["branches"][branch]["repairs_vs_B0_common"] = repairs
        result["branches"][branch]["harms_vs_B0_common"] = harms
        result["branches"][branch]["net_error_change_vs_B0_common"] = harms - repairs

    negative_group_count = sum(y == 0 for y in labels.values())
    normal_view = {}
    for mode in ("common_B0_schedule", "each_branch_own_R1_schedule"):
        normal_view[mode] = {}
        for branch in BRANCHES:
            hist = {str(k): 0 for k in range(6)}
            fp_views = 0
            for gid, y in labels.items():
                if y != 0:
                    continue
                threshold = tau0[gid] if mode == "common_B0_schedule" else rows[branch][gid]["own_threshold"]
                k = sum(v["score"] >= threshold for v in views[branch][gid])
                hist[str(k)] += 1
                fp_views += k
            normal_view[mode][branch] = {
                "all_negative_groups": negative_group_count,
                "views_over_threshold_histogram_0_to_5": hist,
                "false_positive_views": fp_views,
                "mean_view_false_positive_rate": fp_views / (5 * negative_group_count) if negative_group_count else None,
                "group_false_positive_rate": result["branches"][branch]["common_B0_schedule"]["FPR"] if mode == "common_B0_schedule" else result["branches"][branch]["own_R1_confusion"]["FPR"],
            }
    result["all_negative_group_view_diagnostic"] = normal_view
    return result


def main():
    start = time.perf_counter()
    baseline = read_json(ARCHIVE)
    by_product = {row["product"]: row for row in baseline["products"]}
    products = [evaluate_product(p, by_product[p]) for p in PRODUCTS]
    product_equal_macro = {branch: {} for branch in BRANCHES}
    for branch in BRANCHES:
        product_equal_macro[branch] = {
            "AUROC_existing_score_metric": sum(p["branches"][branch]["AUROC_existing_score_metric"] for p in products) / len(products),
            "AP_existing_score_metric": sum(p["branches"][branch]["AP_existing_score_metric"] for p in products) / len(products),
            "common_B0_schedule": {
                metric: sum(p["branches"][branch]["common_B0_schedule"][metric] for p in products) / len(products)
                for metric in ("BER", "FNR", "FPR")
            },
            "own_R1_schedule": {
                metric: sum(p["branches"][branch]["own_R1_confusion"][metric] for p in products) / len(products)
                for metric in ("BER", "FNR", "FPR")
            },
        }
    payload = {
        "analysis": "Existing sealed B0/B1/B2 reference reclassification under the recorded B0 per-group threshold schedule",
        "scope": "Reference-only diagnostic; not the B-mask-fixed vs B-count-fixed primary comparison.",
        "products": products,
        "product_equal_macro_descriptive": product_equal_macro,
        "interpretation_limits": [
            "AUROC/AP are copied from the existing sealed aggregate because thresholds do not alter continuous scores.",
            "Group labels were consumed only after final-seal verification and are not written to this output.",
            "View-level false positives are summarized only for all-negative groups; no view-level truth is inferred in mixed-positive groups.",
            "This does not estimate the spatial-position increment or establish arm equivalence."
        ],
        "cpu_threads_cap": 2,
        "gpu_seconds": 0,
        "elapsed_seconds": round(time.perf_counter() - start, 3)
    }
    out = os.path.join(OUT, "common_threshold_reference.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"output": out, "products": len(products), "seal_checks": "PASS",
                      "label_rows_or_ids_emitted": 0, "gpu_seconds": 0,
                      "elapsed_seconds": payload["elapsed_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()

