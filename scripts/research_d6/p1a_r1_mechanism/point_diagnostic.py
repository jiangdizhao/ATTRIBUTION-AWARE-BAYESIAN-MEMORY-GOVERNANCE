"""Post-seal P3 Point localization/readout diagnostic for LP-A-I-R1.

Only the 23 authorized, valid Present Point feature bundles are opened. The
script never opens images or anomaly masks and writes identifiers only to the
ignored run directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import numpy as np

from common import sha256_array, sha256_file, write_csv, write_json

MODEL = "dinov2_vitl14_reg"
CHECKPOINT_SHA = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
SOURCE_TREE_SHA = "7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c"
FEATURE_SCHEMA = "d6.e2.shared_spatial_tokens.v1"
PREPROCESS_SCHEMA = "d6.e2a1.canonical_rgb_letterbox.v1"
POINT_FIELDS = {
    "opaque_image_id", "opaque_group_id", "product", "state",
    "location_kind", "point_x_normalized", "point_y_normalized",
}
ROI_FIELDS = {
    "opaque_image_id", "opaque_group_id", "product", "view", "roi_row", "roi_col",
    "novelty_score", "fully_valid_window_count", "valid_patch_count", "source_sha256",
    "feature_record_sha256", "patch_file_sha256", "mask_file_sha256",
}


def csv_selected(path: Path, fields: set[str], pred) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = fields - set(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"CSV schema missing required columns: {sorted(missing)}")
        return [{key: row[key] for key in fields} for row in reader if pred(row)]


def file_sha(path: Path) -> str:
    return sha256_file(path)


def normalize(x: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    n = float(np.linalg.norm(a))
    if not np.isfinite(n) or n <= 1e-12:
        raise RuntimeError(f"non-normalizable representation: {name}")
    return (a / n).astype(np.float32)


def windows(valid: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(valid, dtype=bool).reshape(32, 32)
    return [(r, c) for r in range(30) for c in range(30)
            if bool(m[r:r + 3, c:c + 3].all())]


def map_point(xn: float, yn: float, geom: dict, valid: np.ndarray) -> tuple[float, float, int, int]:
    if not (math.isfinite(xn) and math.isfinite(yn) and 0 <= xn <= 1 and 0 <= yn <= 1):
        raise RuntimeError("invalid normalized Point coordinate")
    rect = geom.get("content_rect_xyxy")
    if not isinstance(rect, list) or len(rect) != 4:
        raise RuntimeError("canonical geometry has no content rectangle")
    left, top, _, _ = map(float, rect)
    rw, rh = float(geom.get("resized_width", 0)), float(geom.get("resized_height", 0))
    if rw <= 0 or rh <= 0:
        raise RuntimeError("canonical geometry has invalid resize dimensions")
    x, y = left + xn * rw, top + yn * rh
    col, row = min(31, max(0, int(math.floor(x / 14)))), min(31, max(0, int(math.floor(y / 14))))
    if not bool(np.asarray(valid, dtype=bool).reshape(32, 32)[row, col]):
        raise RuntimeError("Point maps to an invalid or padded patch")
    return x, y, row, col


def point_distance(x: float, y: float, row: int, col: int) -> float:
    cx, cy = (col + 1.5) * 14.0, (row + 1.5) * 14.0
    return float(np.hypot(x - cx, y - cy))


def hit_windows(ws: list[tuple[int, int]], pr: int, pc: int) -> list[tuple[int, int]]:
    return [(r, c) for r, c in ws if r <= pr < r + 3 and c <= pc < c + 3]


def random_k_hit_probability(n: int, h: int, k: int) -> float:
    if n <= 0 or h <= 0:
        return 0.0
    if k >= n:
        return 1.0
    # Exact probability of at least one hit in a uniform without-replacement
    # K-subset of the N fully valid 3x3 windows.
    return 1.0 - math.comb(n - h, k) / math.comb(n, k) if n - h >= k else 1.0


def novelty_order(patches: np.ndarray, valid: np.ndarray, ws: list[tuple[int, int]]):
    grid = np.asarray(patches, dtype=np.float32).reshape(32, 32, 1024)
    mask = np.asarray(valid, dtype=bool).reshape(32, 32)
    mean = normalize(grid[mask].mean(axis=0), "valid global patch mean")
    novelty = 1.0 - np.clip(np.einsum("hwd,d->hw", grid, mean), -1.0, 1.0)
    scored = [(float(novelty[r:r + 3, c:c + 3].mean()), r, c) for r, c in ws]
    scored.sort(key=lambda z: (-z[0], z[1], z[2]))
    return scored


def point_centered_window(ws: list[tuple[int, int]], pr: int, pc: int,
                          x: float, y: float) -> tuple[int, int] | None:
    candidates = hit_windows(ws, pr, pc)
    if not candidates:
        return None
    return min(candidates, key=lambda rc: (point_distance(x, y, rc[0], rc[1]), rc[0], rc[1]))


def rc_diff(patches: np.ndarray, valid: np.ndarray, row: int, col: int) -> np.ndarray:
    grid = np.asarray(patches, dtype=np.float32).reshape(32, 32, 1024)
    m = np.asarray(valid, dtype=bool).reshape(32, 32)
    roi = np.zeros((32, 32), dtype=bool)
    roi[row:row + 3, col:col + 3] = True
    outer = np.zeros((32, 32), dtype=bool)
    outer[max(0, row - 1):min(32, row + 4), max(0, col - 1):min(32, col + 4)] = True
    target, ring = roi & m, outer & ~roi & m
    if not target.any() or not ring.any():
        raise RuntimeError("ROI/context lacks valid feature support")
    return normalize(grid[target].mean(axis=0), "ROI mean") - normalize(grid[ring].mean(axis=0), "context mean")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True,
                    help="read-only original repository root containing authorized P3 caches")
    ap.add_argument("--run-dir", type=Path, required=True,
                    help="ignored LP-A-I-R1 run directory containing sealed A-I artifacts")
    args = ap.parse_args()
    source, run = args.source_root.resolve(), args.run_dir.resolve()
    started = time.perf_counter()

    # Enforce the precondition before opening any P3 label/Point source.
    seal_path = run / "stage_a" / "stage_a_seal.json"
    eval_path = run / "evaluator_receipt.json"
    agg_path = run / "AGGREGATE_RESULTS.json"
    if not seal_path.is_file() or not eval_path.is_file() or not agg_path.is_file():
        raise RuntimeError("A-I Stage A/B seals or aggregate are missing")
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    aggregate = json.loads(agg_path.read_text(encoding="utf-8"))
    eval_receipt = json.loads(eval_path.read_text(encoding="utf-8"))
    if seal.get("status") != "SEALED" or seal.get("future_labels_read") is not False:
        raise RuntimeError("A-I Stage A is not a valid label-blind seal")
    if (aggregate.get("status") != "COMPLETE_DEV"
            or eval_receipt.get("stage_a_seal_sha256") != sha256_file(seal_path)
            or eval_receipt.get("future_label_access_after_seal") is not True):
        raise RuntimeError("A-I Stage B evaluation is not sealed/complete")
    lock_path = run / "point_diagnostic_lock.md"
    if not lock_path.is_file():
        raise RuntimeError("Point diagnostic lock is missing")

    # The only P3 labels/coordinates retained are positive Point rows.
    p3_eval = source / "outputs/research_d6/p3_g1c/run_20261128_01/evaluation_r4/item_evaluation.csv"
    p3_roi_path = source / "outputs/research_d6/p1a_context/p3_d_eval_label_blind_roi.csv"
    geometry_path = source / "outputs/research_d6/p1a_context/p3_d_eval_canonical_geometry.json"
    feature_root = source / "outputs/research_d6/p3_g1a/run_20261121_01/dinov2/items"
    point_rows = csv_selected(
        p3_eval, POINT_FIELDS,
        lambda r: r.get("state") == "present" and r.get("location_kind", "").lower() == "point"
        and bool(r.get("point_x_normalized")) and bool(r.get("point_y_normalized")),
    )
    if len(point_rows) != 23 or len({r["opaque_image_id"] for r in point_rows}) != 23:
        raise RuntimeError("authorized valid-present Point count/identity precondition failed")
    point_ids = {r["opaque_image_id"] for r in point_rows}
    roi_rows = csv_selected(p3_roi_path, ROI_FIELDS, lambda r: r.get("opaque_image_id") in point_ids)
    if len(roi_rows) != 23 or {r["opaque_image_id"] for r in roi_rows} != point_ids:
        raise RuntimeError("frozen label-blind ROI does not cover the 23 Point identities exactly")
    roi_by_id = {r["opaque_image_id"]: r for r in roi_rows}
    geometry_all = json.loads(geometry_path.read_text(encoding="utf-8"))
    if not point_ids.issubset(geometry_all):
        raise RuntimeError("canonical geometry missing an authorized Point identity")
    group_count = len({r["opaque_group_id"] for r in point_rows})
    if group_count != 14:
        raise RuntimeError("registered Point group count differs from frozen expectation")

    state_npz = run / "stage_a/a1_a3_state_history_private.npz"
    with np.load(state_npz, allow_pickle=False) as state:
        means = np.asarray(state["dfit_mean"], dtype=np.float64).copy()
        scales = np.asarray(state["dfit_scale"], dtype=np.float64).copy()
        initial = np.asarray(state["a3_w_by_checkpoint"][0], dtype=np.float64).copy()
    if means.shape != (1024,) or scales.shape != (1024,) or initial.shape != (1025,) or np.any(scales <= 0):
        raise RuntimeError("frozen D-fit standardizer or A3 cp0 parameter schema mismatch")
    if sha256_array(means) != seal["standardization"]["mean_sha256"] or sha256_array(scales) != seal["standardization"]["scale_sha256"]:
        raise RuntimeError("D-fit standardization fingerprint mismatch")
    if sha256_file(state_npz) != seal.get("output_files", {}).get("stage_a\\a1_a3_state_history_private.npz"):
        raise RuntimeError("A-I private state file hash mismatch")
    w, b = initial[:-1], float(initial[-1])

    private_views = []
    local_records = []
    product_groups: dict[str, list[dict]] = defaultdict(list)
    for ann in point_rows:
        iid = ann["opaque_image_id"]
        frozen = roi_by_id[iid]
        feature_dir = feature_root / iid
        record_path = feature_dir / "record.json"
        if sha256_file(record_path).lower() != frozen["feature_record_sha256"].lower():
            raise RuntimeError("selected P3 feature-record identity mismatch")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        ident = record.get("identity", {})
        if ident.get("opaque_image_id") != iid or ident.get("source_sha256", "").lower() != frozen["source_sha256"].lower():
            raise RuntimeError("selected P3 feature record source identity mismatch")
        if (ident.get("study") != "LP-D6-P3-G1A" or ident.get("model") != MODEL
                or ident.get("checkpoint_sha256") != CHECKPOINT_SHA
                or ident.get("source_tree_sha256") != SOURCE_TREE_SHA
                or ident.get("feature_interface") != FEATURE_SCHEMA):
            raise RuntimeError("selected P3 feature model/schema identity mismatch")
        specs = record["arrays"]
        patch_spec, mask_spec = specs["patch_unit"], specs["valid_patch_mask"]
        patch_path, mask_path = feature_dir / patch_spec["file"], feature_dir / mask_spec["file"]
        if sha256_file(patch_path).lower() != frozen["patch_file_sha256"].lower():
            raise RuntimeError("selected P3 patch-file hash mismatch")
        if sha256_file(mask_path).lower() != frozen["mask_file_sha256"].lower():
            raise RuntimeError("selected P3 valid-mask file hash mismatch")
        patches = np.load(patch_path, allow_pickle=False)
        valid = np.load(mask_path, allow_pickle=False)
        if patches.shape != (1024, 1024) or patches.dtype != np.float32 or valid.shape != (1024,) or valid.dtype != np.bool_:
            raise RuntimeError("selected P3 cached feature array schema mismatch")
        if sha256_array(patches) != patch_spec["array_sha256"] or sha256_array(valid) != mask_spec["array_sha256"]:
            raise RuntimeError("selected P3 cached feature content hash mismatch")
        if not np.isfinite(patches).all() or int(valid.sum()) != int(record["metadata"]["valid_patch_count"]):
            raise RuntimeError("selected P3 cached feature validity mismatch")
        if not np.allclose(np.linalg.norm(patches, axis=1), 1.0, atol=2e-4):
            raise RuntimeError("selected P3 patch token normalization mismatch")
        geom = geometry_all[iid]
        if geom.get("schema") != PREPROCESS_SCHEMA or "exif_transpose" not in geom.get("exif_policy", ""):
            raise RuntimeError("selected P3 canonical geometry schema mismatch")
        x, y, pr, pc = map_point(float(ann["point_x_normalized"]), float(ann["point_y_normalized"]), geom, valid)
        ws = windows(valid)
        if not ws:
            raise RuntimeError("selected Point item has no legal fully valid 3x3 windows")
        hits = hit_windows(ws, pr, pc)
        scored = novelty_order(patches, valid, ws)
        top1 = (scored[0][1], scored[0][2])
        if top1 != (int(frozen["roi_row"]), int(frozen["roi_col"])):
            raise RuntimeError("recomputed Novelty top-1 disagrees with frozen Stage A ROI")
        manual = point_centered_window(ws, pr, pc, x, y)

        all_scores = []
        score_by_rc = {}
        for rr, cc in ws:
            delta = rc_diff(patches, valid, rr, cc).astype(np.float64)
            standardized = (delta - means) / scales
            score = float(standardized @ w + b)
            if not math.isfinite(score):
                raise RuntimeError("nonfinite frozen-readout point diagnostic score")
            all_scores.append(score)
            score_by_rc[(rr, cc)] = score
        all_scores_np = np.asarray(all_scores, dtype=np.float64)
        auto_score = score_by_rc[top1]
        manual_score = score_by_rc[manual] if manual is not None else None
        random_center_distance = float(np.mean([point_distance(x, y, rr, cc) for rr, cc in ws]))
        point_dist_auto = point_distance(x, y, *top1)
        point_dist_manual = point_distance(x, y, *manual) if manual is not None else None
        by_k = {}
        for k in (1, 4, 8):
            topk_hit = int(any(r <= pr < r + 3 and c <= pc < c + 3 for _, r, c in scored[:k]))
            by_k[str(k)] = {
                "hit": topk_hit,
                "random_expected_hit_probability": random_k_hit_probability(len(ws), len(hits), k),
            }
        result = {
            "opaque_image_id": iid, "opaque_group_id": ann["opaque_group_id"],
            "product": ann["product"], "view": frozen["view"],
            "point_row": pr, "point_col": pc, "valid_window_count": len(ws),
            "point_covering_window_count": len(hits),
            "novelty_rank_of_best_point_covering_window": (min(
                idx + 1 for idx, (_, rr, cc) in enumerate(scored) if (rr, cc) in set(hits)
            ) if hits else None),
            "top1_row": top1[0], "top1_col": top1[1],
            "point_centered_row": manual[0] if manual is not None else None,
            "point_centered_col": manual[1] if manual is not None else None,
            "top1_distance_px": point_dist_auto, "point_centered_distance_px": point_dist_manual,
            "random_mean_center_distance_px": random_center_distance,
            "topk": by_k,
            "auto_f0_score": auto_score, "point_f0_score": manual_score,
            "point_minus_auto_f0_score": manual_score - auto_score if manual_score is not None else None,
            "auto_f0_positive_at_0_5": int(auto_score >= 0.5),
            "point_f0_positive_at_0_5": int(manual_score >= 0.5) if manual_score is not None else None,
            "random_window_f0_mean": float(np.mean(all_scores_np)),
            "random_window_f0_median": float(np.median(all_scores_np)),
            "random_window_f0_positive_fraction": float(np.mean(all_scores_np >= 0.5)),
            "auto_f0_random_window_percentile": float(np.mean(all_scores_np <= auto_score)),
            "point_f0_random_window_percentile": float(np.mean(all_scores_np <= manual_score)) if manual_score is not None else None,
            "feature_record_sha256": sha256_file(record_path),
            "patch_file_sha256": sha256_file(patch_path), "valid_mask_file_sha256": sha256_file(mask_path),
        }
        private_views.append(result)
        local_records.append(result)
        product_groups[ann["product"]].append(result)

    # Aggregate all per-view results only after the sealed A-I evaluator completed.
    def avg(rows: list[dict], key: str):
        values = [float(r[key]) for r in rows if r.get(key) is not None]
        return float(np.mean(values)) if values else None

    def med(rows: list[dict], key: str):
        values = [float(r[key]) for r in rows if r.get(key) is not None]
        return float(np.median(values)) if values else None

    k_aggregate = {}
    for k in (1, 4, 8):
        k_aggregate[str(k)] = {
            "point_hit_count": sum(int(r["topk"][str(k)]["hit"]) for r in private_views),
            "n": len(private_views),
            "point_hit_rate": float(np.mean([r["topk"][str(k)]["hit"] for r in private_views])),
            "mean_exact_random_expected_hit_rate": avg([
                {"v": r["topk"][str(k)]["random_expected_hit_probability"]} for r in private_views
            ], "v"),
        }
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in private_views:
        groups[row["opaque_group_id"]].append(row)
    group_rows = []
    for gid, gr in sorted(groups.items()):
        group_rows.append({
            "opaque_group_id": gid, "product": gr[0]["product"], "n_views": len(gr),
            "top1_hits": sum(r["topk"]["1"]["hit"] for r in gr),
            "top4_hits": sum(r["topk"]["4"]["hit"] for r in gr),
            "top8_hits": sum(r["topk"]["8"]["hit"] for r in gr),
            "mean_point_minus_auto_f0_score": avg(gr, "point_minus_auto_f0_score"),
            "manual_score_exceeds_auto": int(avg(gr, "point_minus_auto_f0_score") is not None and avg(gr, "point_minus_auto_f0_score") > 0),
        })
    product_summary = []
    for product, pr in sorted(product_groups.items()):
        product_summary.append({
            "product": product, "views": len(pr), "groups": len({r["opaque_group_id"] for r in pr}),
            "top1_hits": sum(r["topk"]["1"]["hit"] for r in pr),
            "top4_hits": sum(r["topk"]["4"]["hit"] for r in pr),
            "top8_hits": sum(r["topk"]["8"]["hit"] for r in pr),
            "mean_top1_point_distance_px": avg(pr, "top1_distance_px"),
            "mean_random_center_distance_px": avg(pr, "random_mean_center_distance_px"),
            "mean_auto_f0_score": avg(pr, "auto_f0_score"),
            "mean_point_f0_score": avg(pr, "point_f0_score"),
            "mean_point_minus_auto_f0_score": avg(pr, "point_minus_auto_f0_score"),
        })
    summary = {
        "schema": "lp.p1a.r1.point_diagnostic.aggregate.v1",
        "status": "COMPLETE_DEV",
        "scope": "23 authorized P3/G1C valid Present Point views only; exploratory positive-only diagnostic",
        "n_unique_point_views": len(private_views), "n_registered_groups": len(groups),
        "products": len(product_groups), "all_points_mapped_to_valid_patch": True,
        "all_recomputed_novelty_top1_match_frozen_roi": True,
        "topk": k_aggregate,
        "mean_top1_point_distance_px": avg(private_views, "top1_distance_px"),
        "mean_random_single_window_point_distance_px": avg(private_views, "random_mean_center_distance_px"),
        "top1_distance_median_px": med(private_views, "top1_distance_px"),
        "point_centered_window_available": sum(r["point_centered_row"] is not None for r in private_views),
        "mean_point_centered_distance_px": avg(private_views, "point_centered_distance_px"),
        "mean_auto_f0_score": avg(private_views, "auto_f0_score"),
        "median_auto_f0_score": med(private_views, "auto_f0_score"),
        "auto_f0_positive_count": sum(r["auto_f0_positive_at_0_5"] for r in private_views),
        "mean_point_f0_score": avg(private_views, "point_f0_score"),
        "median_point_f0_score": med(private_views, "point_f0_score"),
        "point_f0_positive_count": sum(r["point_f0_positive_at_0_5"] or 0 for r in private_views),
        "mean_paired_point_minus_auto_f0_score": avg(private_views, "point_minus_auto_f0_score"),
        "median_paired_point_minus_auto_f0_score": med(private_views, "point_minus_auto_f0_score"),
        "point_score_exceeds_auto_count": sum((r["point_minus_auto_f0_score"] or 0) > 0 for r in private_views),
        "point_score_below_auto_count": sum((r["point_minus_auto_f0_score"] or 0) < 0 for r in private_views),
        "point_score_equal_auto_count": sum((r["point_minus_auto_f0_score"] or 0) == 0 for r in private_views),
        "mean_random_window_f0_score": avg(private_views, "random_window_f0_mean"),
        "mean_random_window_positive_fraction": avg(private_views, "random_window_f0_positive_fraction"),
        "mean_auto_f0_random_window_percentile": avg(private_views, "auto_f0_random_window_percentile"),
        "mean_point_f0_random_window_percentile": avg(private_views, "point_f0_random_window_percentile"),
        "product_summary": product_summary,
        "limitations": [
            "all available Point annotations are positive; specificity and attribute discrimination are not estimable",
            "Point is a location cue, not a segmentation mask or proof that all pixels in the 3x3 region are positive",
            "23 views come from 14 registered groups and are not independent physical-object observations",
            "P3 Point views differ from the 102-image E2-A1 learning collection; the readout comparison is cross-collection and descriptive",
        ],
        "point_lock_sha256": sha256_file(lock_path),
        "p3_item_evaluation_sha256": file_sha(p3_eval),
        "p3_label_blind_roi_sha256": file_sha(p3_roi_path),
        "p3_canonical_geometry_sha256": file_sha(geometry_path),
        "frozen_a_i_state_sha256": file_sha(state_npz),
        "runtime_seconds": round(time.perf_counter() - started, 6),
    }
    out = run / "point_diagnostic"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "point_view_results_private.csv", private_views, list(private_views[0].keys()))
    write_csv(out / "point_group_results_private.csv", group_rows, list(group_rows[0].keys()))
    write_json(out / "point_receipt_private.json", {
        "schema": "lp.p1a.r1.point_diagnostic.receipt.v1", "status": "COMPLETE_DEV",
        "selected_views": len(private_views), "groups": len(groups),
        "private_feature_hashes": [{k: r[k] for k in ("opaque_image_id", "feature_record_sha256", "patch_file_sha256", "valid_mask_file_sha256")} for r in private_views],
        "runtime_seconds": round(time.perf_counter() - started, 6),
        "images_opened": 0, "anomaly_masks_opened": 0, "gpu_used": False,
    })
    write_json(out / "POINT_DIAGNOSTIC_AGGREGATE.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("product_summary", "limitations")}, ensure_ascii=False, indent=2))
    print("product_summary_rows:", len(product_summary))
    print("private_outputs_written: 3")


if __name__ == "__main__":
    main()
