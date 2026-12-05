"""Run the authorized LP-A-I contextual feature and sparse-feedback screen.

Commands are intentionally separated:
  prepare       reads only frozen feature/identity inputs and seals Stage A
  run-learning  reads D-fit labels and query feedback in causal order; no future labels
  evaluate      requires trajectory seals, then reads future FIRST labels

No image, mask, model checkpoint, DINOv3, GPU, or protected confirmation input is read.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from context_core import (
    CHECKPOINT_SHA, E2, E2_MANIFEST_SHA, FEATURE_SCHEMA, MODEL, OUT, P1_TAPE,
    P3A, P3B, PREPROCESS_SCHEMA, ROOT, SOURCE_TREE_SHA, STATES,
    binary_target, csv_bytes, current_process_working_set_bytes,
    enumerate_windows, json_bytes, load_array_verified, load_record_verified,
    make_projection, novelty_roi, normalize, point_to_canonical,
    patch_center_valid_mask, point_window_distance, random_window_expected_distance,
    sha256_array, sha256_bytes, sha256_file, spatial_representations,
    validate_group_role_isolation, window_hit_probability, write_csv_once, write_json_once, write_once,
)

sys.path.insert(0, str(ROOT / "scripts"))
from research_d6.p1b.core import RecursiveRidgeLearner  # noqa: E402


D4L = ROOT / "research_pilot" / "LP_W1_D4LITE"
D4B = ROOT / "research_pilot" / "LP_W1_D4B"
D5 = ROOT / "research_pilot" / "LP_W1_D5R_IMAGE_PILOT_V2_2V"
D5_DRAFT = D5 / "p1_gate0_draft"
P3Q = P3B / "annotation_queue.csv"
P3_IMAGE_MAP = P3B / "image_mapping.csv"
P3_RECEIPTS = P3A / "item_feature_receipts_retry_01.csv"
P3_EVAL_ANNOTATIONS = P3B / "D-eval" / "annotations.csv"
P3_EVAL_QUEUE = P3Q
P3_G1C = ROOT / "outputs" / "research_d6" / "p3_g1c" / "run_20261128_01" / "evaluation_r4"
P3_ITEM_EVAL = P3_G1C / "item_evaluation.csv"
P3_REPEAT_PAIRS = P3_G1C / "blind_repeat_pairs.csv"

REPRESENTATIONS = ["Global_CLS", "Global_Patch_Mean", "ROI", "Context",
                   "RC_Concat", "RC_Diff", "Joint_Global_ROI_Context"]
REGULARIZATIONS = [1.0]
SENSITIVITY_REPRESENTATIONS = {"Global_CLS", "RC_Diff"}
SENSITIVITY_LAMBDAS = [0.1, 10.0]
THRESHOLD = 0.5
TAPE_SHA = "13561809074aad72e2f13289723ccba8addc4768395480c50d3173abf66e8cc1"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def selected_rows(path: Path, predicate) -> list[dict[str, str]]:
    """Stream a combined metadata table and retain only explicitly permitted rows."""
    selected = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if predicate(row):
                selected.append(row)
    return selected


def parse_json_cell(value: str):
    return json.loads(value) if value else None


def check_equal(actual, expected, label: str):
    if actual != expected:
        raise RuntimeError(f"{label}: expected {expected!r}, got {actual!r}")


def verify_e2_manifests() -> tuple[list[dict[str, str]], dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    for relative, expected in E2_MANIFEST_SHA.items():
        actual = sha256_file(E2 / relative)
        check_equal(actual.lower(), expected.lower(), f"E2 manifest hash {relative}")
    registered = rows(E2 / "registered_input_manifest.csv")
    canonical = rows(E2 / "canonical_manifest.csv")
    feature = rows(E2 / "dinov2" / "feature_manifest.csv")
    check_equal(len(registered), 102, "E2 registered row count")
    check_equal(len({r["image_id"] for r in registered}), 102, "E2 unique registered IDs")
    check_equal(Counter(r["data_role"] for r in registered), {"D-fit": 54, "D-dev": 48}, "E2 role counts")
    canonical_by_id = {r["image_id"]: r for r in canonical}
    feature_by_id = {r["image_id"]: r for r in feature}
    check_equal(len(canonical_by_id), 102, "canonical ID count")
    check_equal(len(feature_by_id), 102, "DINOv2 feature ID count")
    for r in registered:
        iid = r["image_id"]
        check_equal(canonical_by_id[iid]["source_sha256"].lower(), r["source_sha256"].lower(), f"canonical source SHA {iid}")
        check_equal(feature_by_id[iid]["source_sha256"].lower(), r["source_sha256"].lower(), f"feature source SHA {iid}")
        check_equal(feature_by_id[iid]["model"], MODEL, f"model {iid}")
        check_equal(feature_by_id[iid]["weights_sha256"], CHECKPOINT_SHA, f"checkpoint {iid}")
        check_equal(feature_by_id[iid]["feature_interface_schema"], FEATURE_SCHEMA, f"feature schema {iid}")
        check_equal(parse_json_cell(feature_by_id[iid]["patch_shape"]), [1024, 1024], f"patch shape {iid}")
        check_equal(parse_json_cell(feature_by_id[iid]["cls_shape"]), [1024], f"CLS shape {iid}")
        check_equal(parse_json_cell(feature_by_id[iid]["mask_shape"]), [1024], f"mask shape {iid}")
    return registered, canonical_by_id, feature_by_id


def _load_e2_feature(iid: str, source_sha: str, feature_row: Mapping[str, str]):
    bundle = E2 / "dinov2" / "items" / iid
    record_path = bundle / "record.json"
    record = load_record_verified(record_path, feature_row["record_sha256"], iid, source_sha)
    identity = record.get("identity", {})
    check_equal(identity.get("model"), MODEL, f"E2 record model {iid}")
    check_equal(identity.get("weights_sha256"), CHECKPOINT_SHA, f"E2 record checkpoint {iid}")
    check_equal(identity.get("source_tree_sha256"), SOURCE_TREE_SHA, f"E2 source tree {iid}")
    check_equal(identity.get("feature_interface_schema"), FEATURE_SCHEMA, f"E2 interface {iid}")
    specs = record["arrays"]
    cls = load_array_verified(bundle / specs["cls_unit"]["file"], specs["cls_unit"]["file_sha256"], (1024,), "float32")
    patches = load_array_verified(bundle / specs["patch_unit"]["file"], specs["patch_unit"]["file_sha256"], (1024, 1024), "float32")
    valid = load_array_verified(bundle / specs["valid_patch_mask"]["file"], specs["valid_patch_mask"]["file_sha256"], (1024,), "bool")
    for key, array in (("cls_unit", cls), ("patch_unit", patches), ("valid_patch_mask", valid)):
        if sha256_array(array) != specs[key]["array_sha256"]:
            raise RuntimeError(f"E2_ARRAY_CONTENT_SHA_MISMATCH:{iid}:{key}")
    if int(valid.sum()) != int(feature_row["valid_patch_count"]):
        raise RuntimeError(f"E2_VALID_COUNT_MISMATCH:{iid}")
    if not np.allclose(np.linalg.norm(patches, axis=1), 1.0, atol=2e-4):
        raise RuntimeError(f"E2_PATCH_NORMALIZATION_MISMATCH:{iid}")
    if not np.isclose(np.linalg.norm(cls), 1.0, atol=2e-4):
        raise RuntimeError(f"E2_CLS_NORMALIZATION_MISMATCH:{iid}")
    return cls, patches, valid, sha256_file(record_path), {
        "cls": specs["cls_unit"]["file_sha256"],
        "patch": specs["patch_unit"]["file_sha256"],
        "mask": specs["valid_patch_mask"]["file_sha256"],
    }


def _p3_authorized_identities() -> tuple[list[dict[str, str]], dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    first = selected_rows(P3Q, lambda r: r.get("study_role") == "P3_G1A_D_EVAL"
                          and r.get("presentation_kind") == "FIRST")
    by_id: dict[str, dict[str, str]] = {}
    for r in first:
        iid = r["opaque_image_id"]
        if iid in by_id:
            raise RuntimeError(f"duplicate P3 D-eval FIRST queue item {iid}")
        by_id[iid] = r
    check_equal(len(by_id), 80, "P3 D-eval FIRST unique count")
    image_map = {r["opaque_image_id"]: r for r in selected_rows(P3_IMAGE_MAP,
                 lambda r: r.get("opaque_image_id") in by_id)}
    receipts = {r["opaque_image_id"]: r for r in selected_rows(P3_RECEIPTS,
                lambda r: r.get("opaque_image_id") in by_id)}
    check_equal(set(image_map), set(by_id), "P3 source identity coverage")
    check_equal(set(receipts), set(by_id), "P3 feature receipt coverage")
    for iid, q in by_id.items():
        im = image_map[iid]
        rec = receipts[iid]
        for key in ("opaque_group_id", "product", "view", "study_role"):
            if key in q and key in im:
                check_equal(q[key], im[key], f"P3 queue/map {key} {iid}")
        check_equal(im["study_role"], "P3_G1A_D_EVAL", f"P3 role {iid}")
        check_equal(rec["status"], "COMPLETE", f"P3 feature receipt status {iid}")
    return first, image_map, receipts


def _load_p3_feature(iid: str, image_map: Mapping[str, str], receipt: Mapping[str, str]):
    source_sha = image_map["source_sha256"]
    feature_dir = P3A / "dinov2" / "items" / iid
    record_path = feature_dir / "record.json"
    record = load_record_verified(record_path, receipt["feature_record_sha256"], iid, source_sha)
    ident = record["identity"]
    check_equal(ident.get("study"), "LP-D6-P3-G1A", f"P3 study {iid}")
    check_equal(ident.get("model"), MODEL, f"P3 model {iid}")
    check_equal(ident.get("checkpoint_sha256"), CHECKPOINT_SHA, f"P3 checkpoint {iid}")
    check_equal(ident.get("source_tree_sha256"), SOURCE_TREE_SHA, f"P3 source tree {iid}")
    check_equal(ident.get("feature_interface"), FEATURE_SCHEMA, f"P3 schema {iid}")
    specs = record["arrays"]
    patches = load_array_verified(feature_dir / specs["patch_unit"]["file"], specs["patch_unit"]["file_sha256"], (1024, 1024), "float32")
    valid = load_array_verified(feature_dir / specs["valid_patch_mask"]["file"], specs["valid_patch_mask"]["file_sha256"], (1024,), "bool")
    for key, array in (("patch_unit", patches), ("valid_patch_mask", valid)):
        if sha256_array(array) != specs[key]["array_sha256"]:
            raise RuntimeError(f"P3_ARRAY_CONTENT_SHA_MISMATCH:{iid}:{key}")
    if not np.allclose(np.linalg.norm(patches, axis=1), 1.0, atol=2e-4):
        raise RuntimeError(f"P3_PATCH_NORMALIZATION_MISMATCH:{iid}")
    if int(valid.sum()) != int(record["metadata"]["valid_patch_count"]):
        raise RuntimeError(f"P3_VALID_COUNT_MISMATCH:{iid}")
    canonical_path = P3A / "canonical" / "items" / iid / "record.json"
    canonical = json.loads(canonical_path.read_text(encoding="utf-8"))
    canonical_ident = canonical.get("identity", {})
    if canonical_ident.get("opaque_image_id") != iid:
        raise RuntimeError(f"P3 canonical identity ID mismatch: {iid}")
    if canonical_ident.get("source_sha256", "").lower() != source_sha.lower():
        raise RuntimeError(f"P3_CANONICAL_SOURCE_SHA_MISMATCH:{iid}")
    metadata = canonical.get("metadata", {})
    check_equal(metadata.get("schema"), PREPROCESS_SCHEMA, f"P3 preprocess schema {iid}")
    if "exif_transpose" not in metadata.get("exif_policy", ""):
        raise RuntimeError(f"P3_EXIF_POLICY_MISMATCH:{iid}")
    if metadata.get("source_mode_after_exif") != "RGB":
        raise RuntimeError(f"P3_ORIENTED_MODE_MISMATCH:{iid}")
    expected_valid = patch_center_valid_mask(metadata.get("content_rect_xyxy", []))
    if not np.array_equal(valid.reshape(32, 32), expected_valid):
        raise RuntimeError(f"P3 canonical geometry and valid-patch mask mismatch: {iid}")
    return patches, valid, metadata, sha256_file(record_path), {
        "patch": specs["patch_unit"]["file_sha256"],
        "mask": specs["valid_patch_mask"]["file_sha256"],
    }


def command_prepare() -> dict:
    start = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "stage_a_feature_seal.json").exists():
        raise FileExistsError("Stage A seal already exists; refusing to rerun/overwrite")
    working_set_start = current_process_working_set_bytes()
    registered, canonical_by_id, feature_by_id = verify_e2_manifests()
    p3_queue, p3_image_map, p3_receipts = _p3_authorized_identities()
    tape_protocols, tape_preflight = validate_tape(registered)
    # These role/identity files contain no labels. Stage A has not opened annotation CSVs.
    input_files = [E2 / "registered_input_manifest.csv", E2 / "canonical_manifest.csv",
                   E2 / "dinov2" / "feature_manifest.csv", P1_TAPE,
                   P3Q, P3_IMAGE_MAP, P3_RECEIPTS,
                   D5 / "annotation_queue.csv", D5 / "selection_manifest.csv",
                   D5 / "blind_repeat_mapping.csv"]
    input_hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in input_files}
    projection_2048 = make_projection(2048, 1024, 20261201)
    projection_3072 = make_projection(3072, 1024, 20261202)
    representations = {name: [] for name in REPRESENTATIONS}
    representation_rows = []
    roi_e2_rows = []
    p3_stage_a_rows = []
    p3_geometry = {}
    p3_feature_count = 0
    e2_feature_hashes = {}

    for item in registered:
        iid = item["image_id"]
        cls, patch, valid, record_sha, file_hashes = _load_e2_feature(
            iid, item["source_sha256"], feature_by_id[iid])
        e2_canonical = canonical_by_id[iid]
        if e2_canonical["mask_dinov2_sha256"].lower() != file_hashes["mask"].lower():
            raise RuntimeError(f"E2 canonical/feature valid-mask file SHA mismatch: {iid}")
        if int(e2_canonical["mask_dinov2_count"]) != int(valid.sum()):
            raise RuntimeError(f"E2 canonical/feature valid-mask count mismatch: {iid}")
        if feature_by_id[iid]["mask_file_sha256"].lower() != file_hashes["mask"].lower():
            raise RuntimeError(f"E2 feature manifest valid-mask file SHA mismatch: {iid}")
        rr, cc, novelty, candidate_count = novelty_roi(patch, valid)
        vectors = spatial_representations(cls, patch, valid, rr, cc,
                                          projection_2048, projection_3072)
        for name in REPRESENTATIONS:
            representations[name].append(vectors[name])
        representation_rows.append({
            "image_id": iid, "data_role": item["data_role"], "product": item.get("product", ""),
            "sample_key": item.get("sample_key", ""), "view": item.get("view", ""),
            "source_sha256": item["source_sha256"], "record_sha256": record_sha,
        })
        roi_e2_rows.append({"image_id": iid, "data_role": item["data_role"],
                            "roi_row": rr, "roi_col": cc, "novelty_score": novelty,
                            "fully_valid_window_count": candidate_count,
                            "valid_patch_count": int(valid.sum()),
                            "record_sha256": record_sha,
                            "patch_file_sha256": file_hashes["patch"],
                            "mask_file_sha256": file_hashes["mask"]})
        e2_feature_hashes[iid] = {"record": record_sha, **file_hashes}

    p3_first_by_id = {r["opaque_image_id"]: r for r in p3_queue}
    p3_source_shas = set()
    for iid in sorted(p3_first_by_id):
        q = p3_first_by_id[iid]
        img = p3_image_map[iid]
        receipt = p3_receipts[iid]
        patch, valid, geometry, record_sha, file_hashes = _load_p3_feature(iid, img, receipt)
        rr, cc, novelty, candidate_count = novelty_roi(patch, valid)
        p3_stage_a_rows.append({
            "opaque_image_id": iid, "opaque_group_id": q["opaque_group_id"],
            "product": q["product"], "view": q["view"],
            "candidate_kind": q["candidate_kind"], "roi_row": rr, "roi_col": cc,
            "novelty_score": novelty, "fully_valid_window_count": candidate_count,
            "valid_patch_count": int(valid.sum()), "source_sha256": img["source_sha256"],
            "feature_record_sha256": record_sha,
            "patch_file_sha256": file_hashes["patch"], "mask_file_sha256": file_hashes["mask"],
        })
        p3_geometry[iid] = {k: geometry[k] for k in (
            "content_rect_xyxy", "resized_width", "resized_height",
            "source_width_after_exif", "source_height_after_exif", "exif_policy", "schema")}
        p3_source_shas.add(img["source_sha256"].lower())
        p3_feature_count += 1

    e2_source_shas = {r["source_sha256"].lower() for r in registered}
    if e2_source_shas & p3_source_shas:
        raise RuntimeError("P3_D_EVAL_AND_E2A1_SOURCE_SHA_OVERLAP")
    rep_arrays = {name: np.asarray(values, dtype=np.float32) for name, values in representations.items()}
    for name, array in rep_arrays.items():
        check_equal(array.shape, (102, 1024), f"representation shape {name}")
        if not np.isfinite(array).all():
            raise RuntimeError(f"nonfinite representation {name}")
    npz_path = OUT / "representations.npz"
    if npz_path.exists():
        raise FileExistsError(npz_path)
    np.savez(npz_path, **rep_arrays)
    proj_path = OUT / "projection_matrices.npz"
    if proj_path.exists():
        raise FileExistsError(proj_path)
    np.savez(proj_path, projection_2048=projection_2048, projection_3072=projection_3072)
    write_csv_once(OUT / "representation_index.csv", representation_rows,
                   ["image_id", "data_role", "product", "sample_key", "view", "source_sha256", "record_sha256"])
    write_csv_once(OUT / "e2_label_blind_roi.csv", roi_e2_rows,
                   ["image_id", "data_role", "roi_row", "roi_col", "novelty_score",
                    "fully_valid_window_count", "valid_patch_count", "record_sha256",
                    "patch_file_sha256", "mask_file_sha256"])
    p3_roi_hash = write_csv_once(OUT / "p3_d_eval_label_blind_roi.csv", p3_stage_a_rows,
                   ["opaque_image_id", "opaque_group_id", "product", "view", "candidate_kind",
                    "roi_row", "roi_col", "novelty_score", "fully_valid_window_count",
                    "valid_patch_count", "source_sha256", "feature_record_sha256",
                    "patch_file_sha256", "mask_file_sha256"])
    write_json_once(OUT / "p3_d_eval_canonical_geometry.json", p3_geometry)
    write_json_once(OUT / "tape_preflight.json", {
        "tape_sha256": tape_preflight["tape_sha256"], "tape_rows": tape_preflight["tape_rows"],
        "protocols": {p: {"feedback_count": len(v["feedback"]), "future_count": len(v["future"]),
                          "feedback_groups": len(v["feedback_groups"]), "future_groups": len(v["future_groups"])}
                      for p, v in tape_protocols.items()},
        "cross_protocol_role_overlap": tape_preflight["cross_protocol_role_overlap"],
    })
    projection_hashes = {"projection_2048_sha256": sha256_array(projection_2048),
                         "projection_3072_sha256": sha256_array(projection_3072)}
    representation_manifest = {
        "representation_order": REPRESENTATIONS,
        "index_count": len(representation_rows),
        "arrays_shape": {k: list(v.shape) for k, v in rep_arrays.items()},
        "arrays_sha256": {k: sha256_array(v) for k, v in rep_arrays.items()},
        "representation_file_sha256": sha256_file(npz_path),
        "projection_file_sha256": sha256_file(proj_path),
        "projection_hashes": projection_hashes,
        "projection_seed_policy": {"2048_to_1024": 20261201, "3072_to_1024": 20261202,
                                   "rng": "NumPy PCG64; Gaussian QR; reduced Q; float32 saved"},
        "joint_global_definition": "z_G interpreted as Global_Patch_Mean; CLS is separate",
    }
    write_json_once(OUT / "representation_manifest.json", representation_manifest)
    write_json_once(OUT / "e2_feature_identity.json", {
        "registered_manifest_sha256": input_hashes[str((E2 / "registered_input_manifest.csv").relative_to(ROOT))],
        "canonical_manifest_sha256": input_hashes[str((E2 / "canonical_manifest.csv").relative_to(ROOT))],
        "dinov2_feature_manifest_sha256": input_hashes[str((E2 / "dinov2" / "feature_manifest.csv").relative_to(ROOT))],
        "per_item_sha256": e2_feature_hashes,
    })
    # The Stage-A receipt is the explicit boundary: no annotation or point CSV was opened above.
    seal = {
        "phase": "A-I Stage A, label-blind feature/ROI freeze",
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "e2_registered_count": len(registered), "e2_dfit_count": 54, "e2_ddev_count": 48,
        "p3_authorized_d_eval_unique_count": p3_feature_count,
        "e2_roi_sha256": sha256_file(OUT / "e2_label_blind_roi.csv"),
        "p3_roi_sha256": p3_roi_hash,
        "p3_geometry_sha256": sha256_file(OUT / "p3_d_eval_canonical_geometry.json"),
        "representation_file_sha256": sha256_file(npz_path),
        "projection_file_sha256": sha256_file(proj_path),
        "representation_manifest_sha256": sha256_file(OUT / "representation_manifest.json"),
        "input_file_sha256": input_hashes,
        "source_sha_overlap_e2_p3": 0,
        "annotation_or_point_inputs_read": False,
    }
    write_json_once(OUT / "stage_a_feature_seal.json", seal)
    elapsed = time.perf_counter() - start
    write_json_once(OUT / "prepare_resource_usage.json", {
        "wall_seconds": elapsed, "process_working_set_start_bytes": working_set_start,
        "process_working_set_end_bytes": current_process_working_set_bytes(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "thread_env": {k: os.environ.get(k) for k in
                       ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "loaded_torch": False, "gpu_used": False, "images_opened": False,
    })
    return seal


def _presentation_map_d4lite() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    queue = rows(D4L / "annotation_queue.csv")
    first = {}
    for r in sorted(queue, key=lambda x: int(x["presentation_order"])):
        first.setdefault(r["item_id"], r["presentation_id"])
    if len(first) != 36:
        raise RuntimeError(f"D4-Lite earliest-presentation count {len(first)} != 36")
    annotations = {r["presentation_id"]: r for r in rows(D4L / "annotations.csv")}
    manifest = {r["item_id"]: r for r in rows(D4L / "pilot_manifest.csv")}
    return first, {"annotations": annotations, "manifest": manifest}


def _presentation_map_d4b() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    queue = rows(D4B / "annotation_queue.csv")
    by_item: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in queue:
        by_item[r["item_id"]].append(r)
    first = {iid: min(values, key=lambda x: int(x["presentation_order"]))["presentation_id"]
             for iid, values in by_item.items()}
    if len(first) != 18:
        raise RuntimeError(f"D4B first-presentation count {len(first)} != 18")
    annotations = {r["presentation_id"]: r for r in rows(D4B / "annotations.csv")}
    manifest = {r["item_id"]: r for r in rows(D4B / "source_manifest.csv")}
    return first, {"annotations": annotations, "manifest": manifest}


def load_dfit_labels(registered: Sequence[dict[str, str]]) -> tuple[dict[str, int | None], dict[str, str], dict[str, str], dict]:
    lite_first, lite = _presentation_map_d4lite()
    d4b_first, d4b = _presentation_map_d4b()
    by_sha: dict[str, tuple[str, str, str]] = {}
    source_type: dict[str, str] = {}
    counts = Counter()
    for item_id, pid in lite_first.items():
        state = lite["annotations"].get(pid, {}).get("state", "")
        if state not in STATES:
            raise RuntimeError(f"D4-Lite invalid/missing primary state for {item_id}")
        sha = lite["manifest"][item_id]["sha256"].lower()
        if sha in by_sha:
            raise RuntimeError("duplicate D4-Lite source SHA")
        parts = lite["manifest"][item_id]["source_path"].replace("\\", "/").split("/")
        category = parts[2] if len(parts) > 2 else "UNKNOWN"
        by_sha[sha] = (state, "D4-Lite", category)
        source_type[item_id] = category
        counts[state] += 1
    for item_id, pid in d4b_first.items():
        state = d4b["annotations"].get(pid, {}).get("state", "")
        if state not in STATES:
            raise RuntimeError(f"D4B invalid/missing first state for {item_id}")
        sha = d4b["manifest"][item_id]["actual_sha256"].lower()
        if sha in by_sha:
            raise RuntimeError("duplicate D4B source SHA")
        category = d4b["manifest"][item_id].get("original_source_category", "UNKNOWN")
        by_sha[sha] = (state, "D4B", category)
        source_type[item_id] = category
        counts[state] += 1
    dfit_rows = [r for r in registered if r["data_role"] == "D-fit"]
    labels, label_sources, product_by_id, source_type_by_id = {}, {}, {}, {}
    for r in dfit_rows:
        sha = r["source_sha256"].lower()
        if sha not in by_sha:
            raise RuntimeError(f"D-fit source SHA has no human first label: {r['image_id']}")
        state, source, source_type = by_sha[sha]
        labels[r["image_id"]] = binary_target(state)
        label_sources[r["image_id"]] = source
        product_by_id[r["image_id"]] = r.get("product", "")
        source_type_by_id[r["image_id"]] = source_type
    if len(by_sha) != 54 or set(by_sha) != {r["source_sha256"].lower() for r in dfit_rows}:
        raise RuntimeError("D-fit label/registered identity coverage mismatch")
    binary_count = sum(v is not None for v in labels.values())
    if len(labels) != 54 or binary_count != 52:
        raise RuntimeError(f"D-fit usable label support mismatch: {len(labels)} items/{binary_count} binary")
    return labels, label_sources, product_by_id, {"state_counts": dict(counts), "binary_count": binary_count,
                                                  "source_type_by_id": source_type_by_id}


def d5_metadata_maps() -> tuple[dict[str, dict[str, str]], dict[str, str], dict[str, dict[str, str]]]:
    queue = rows(D5 / "annotation_queue.csv")
    first_by_item: dict[str, str] = {}
    for r in sorted(queue, key=lambda x: int(x.get("presentation_order", x.get("presentation_order_index", "0")))):
        first_by_item.setdefault(r["item_id"], r["presentation_id"])
    # Match the historical D6-P1B loader: first label means earliest queue presentation,
    # including cases where a blinded repeat was displayed before its nominal primary.
    selected_ids = set(first_by_item)
    selected = {r["item_id"]: r for r in selected_rows(D5 / "selection_manifest.csv",
                lambda r: r.get("item_id") in selected_ids)}
    if len(first_by_item) != 48 or set(selected) != set(first_by_item):
        raise RuntimeError("D5 first-presentation manifest is not the frozen 48-view set")
    by_sha = {r["sha256"].lower(): {**r, "first_presentation_id": first_by_item[r["item_id"]]}
              for r in selected.values()}
    if len(by_sha) != 48:
        raise RuntimeError("D5 source SHA not unique")
    return by_sha, first_by_item, selected


def get_d5_first_state(item_id: str, presentation_id: str, annotation_path: Path) -> str:
    # Role-gated read: the learner process parses only the first two identity fields on
    # nonmatching rows; it decodes a state field solely for the current revealed query.
    # This avoids constructing a future-label map before each event.
    with annotation_path.open("rb") as f:
        header = f.readline().lstrip(b"\xef\xbb\xbf").rstrip(b"\r\n")
        expected_header = b"presentation_id,item_id,state,"
        if not header.startswith(expected_header):
            raise RuntimeError("unexpected D5 annotations.csv header")
        for line in f:
            line = line.rstrip(b"\r\n")
            comma1 = line.find(b",")
            comma2 = line.find(b",", comma1 + 1)
            if comma1 <= 0 or comma2 <= comma1 + 1:
                raise RuntimeError("malformed D5 annotation identity prefix")
            pid = line[:comma1].decode("ascii")
            iid = line[comma1 + 1:comma2].decode("ascii")
            if pid == presentation_id and iid == item_id:
                comma3 = line.find(b",", comma2 + 1)
                state_raw = line[comma2 + 1:comma3 if comma3 >= 0 else len(line)]
                state = state_raw.decode("utf-8").strip()
                if state not in STATES:
                    raise RuntimeError(f"invalid D5 four-state label for {item_id}")
                return state
    raise RuntimeError(f"missing D5 FIRST annotation: {item_id}")


def validate_tape(registered: Sequence[dict[str, str]]) -> tuple[dict[str, dict], dict]:
    tape = rows(P1_TAPE)
    actual_tape_sha = sha256_file(P1_TAPE)
    check_equal(actual_tape_sha.lower(), TAPE_SHA.lower(), "registered W/X tape hash")
    check_equal(len(tape), 240, "registered W/X tape row count")
    ids = {r["image_id"]: r for r in registered}
    ddev = {r["image_id"]: r for r in registered if r["data_role"] == "D-dev"}
    d5_by_sha, first_presentation, d5_manifest = d5_metadata_maps()
    sha_to_e2 = {r["source_sha256"].lower(): r["image_id"] for r in registered}
    d5item_to_e2 = {}
    for item_id, m in d5_manifest.items():
        sha = m["sha256"].lower()
        if sha not in sha_to_e2:
            raise RuntimeError(f"D5 selected image absent from E2 registration: {item_id}")
        d5item_to_e2[item_id] = sha_to_e2[sha]
    if set(d5item_to_e2.values()) != set(ddev):
        raise RuntimeError("D5 and E2 D-dev exact source identity sets differ")
    protocol_map = {}
    for protocol in ("W", "X"):
        selected_rows = [r for r in tape if r["protocol"] == protocol and
                         r["feedback_or_future_role"] in {"feedback_query", "future_eval_candidate"}]
        feedback = sorted((r for r in selected_rows if r["feedback_or_future_role"] == "feedback_query"),
                          key=lambda x: int(x["stream_order"]))
        future = [r for r in selected_rows if r["feedback_or_future_role"] == "future_eval_candidate"]
        check_equal(len(feedback), 12, f"{protocol} feedback count")
        check_equal(len(future), 24, f"{protocol} future candidate count")
        if len({r["event_id"] for r in feedback}) != 12:
            raise RuntimeError(f"{protocol} duplicate feedback event id")
        fids = [r["image_id"] for r in feedback]
        uids = [r["image_id"] for r in future]
        if len(set(fids)) != 12 or len(set(uids)) != 24 or set(fids) & set(uids):
            raise RuntimeError(f"{protocol} duplicate or feedback/future view overlap")
        groups_feedback = {(r["product"], r["sample_key"]) for r in feedback}
        groups_future = {(r["product"], r["sample_key"]) for r in future}
        if len(groups_feedback) != 12 or len(groups_future) != 12:
            raise RuntimeError(f"{protocol} group count mismatch")
        try:
            validate_group_role_isolation(groups_feedback, groups_future)
        except ValueError as e:
            raise RuntimeError(f"{protocol} same-group role leakage") from e
        for row in [*feedback, *future]:
            iid = row["image_id"]
            if iid not in ddev:
                raise RuntimeError(f"tape ID outside registered D-dev allowlist: {iid}")
            meta = ddev[iid]
            for key in ("product", "sample_key", "view"):
                if meta.get(key, "") != row.get(key, ""):
                    raise RuntimeError(f"tape/registered {key} mismatch {protocol}/{iid}")
            if iid not in set(d5item_to_e2.values()):
                raise RuntimeError(f"tape ID has no D5 human annotation identity: {iid}")
        if protocol == "X":
            p_fb = {r["product"] for r in feedback}
            p_fu = {r["product"] for r in future}
            if p_fb & p_fu:
                raise RuntimeError("X feedback and future products are not disjoint")
        # Tape identities are registered E2 IDs; retain only nonlabel metadata here.
        protocol_map[protocol] = {"feedback": feedback, "future": future,
                                  "feedback_groups": groups_feedback,
                                  "future_groups": groups_future}
    check_equal(len(set(ddev) & set(d5item_to_e2.values())), 48, "D5/E2 exact D-dev view matches")
    cross_role = {
        "W_feedback_ids_also_X_future": len(
            {r["image_id"] for r in protocol_map["W"]["feedback"]} &
            {r["image_id"] for r in protocol_map["X"]["future"]}),
        "X_feedback_ids_also_W_future": len(
            {r["image_id"] for r in protocol_map["X"]["feedback"]} &
            {r["image_id"] for r in protocol_map["W"]["future"]}),
        "cross_protocol_note": "Role overlaps are retained as separately replayed W/X counterfactuals; labels and learner states are never shared across protocol models.",
    }
    return protocol_map, {"d5_by_sha": d5_by_sha, "first_presentation": first_presentation,
                          "d5_manifest": d5_manifest, "d5item_to_e2": d5item_to_e2,
                          "tape_sha256": actual_tape_sha, "tape_rows": len(tape),
                          "cross_protocol_role_overlap": cross_role}


def _load_standardized_representations() -> tuple[list[dict[str, str]], dict[str, np.ndarray]]:
    index = rows(OUT / "representation_index.csv")
    with np.load(OUT / "representations.npz", allow_pickle=False) as archive:
        reps = {name: np.asarray(archive[name], dtype=np.float64) for name in REPRESENTATIONS}
    for name, x in reps.items():
        if x.shape != (102, 1024):
            raise RuntimeError(f"representation cache shape mismatch {name}")
    if len(index) != 102 or len({r["image_id"] for r in index}) != 102:
        raise RuntimeError("representation index mismatch")
    return index, reps


def command_run_learning() -> dict:
    start = time.perf_counter()
    if not (OUT / "stage_a_feature_seal.json").is_file():
        raise RuntimeError("Stage A label-blind seal is missing")
    receipt_path = OUT / "trajectory_receipt.json"
    if receipt_path.exists():
        raise FileExistsError("trajectory receipt already exists; refusing to rerun")
    index, reps = _load_standardized_representations()
    registered, _, _ = verify_e2_manifests()
    registered_by_id = {r["image_id"]: r for r in registered}
    dfit_labels, dfit_sources, dfit_products, dfit_counts = load_dfit_labels(registered)
    protocols, tape_meta = validate_tape(registered)
    dfit_ids = [r["image_id"] for r in registered if r["data_role"] == "D-fit" and dfit_labels[r["image_id"]] is not None]
    all_dfit_ids = [r["image_id"] for r in registered if r["data_role"] == "D-fit"]
    id_to_index = {r["image_id"]: i for i, r in enumerate(index)}
    dfit_indices = np.asarray([id_to_index[i] for i in dfit_ids], dtype=np.int64)
    dfit_y = np.asarray([dfit_labels[i] for i in dfit_ids], dtype=np.int64)

    run_specs = []
    for protocol in ("W", "X"):
        for representation in REPRESENTATIONS:
            regs = list(REGULARIZATIONS)
            if representation in SENSITIVITY_REPRESENTATIONS:
                regs.extend(SENSITIVITY_LAMBDAS)
            for reg in regs:
                run_specs.append((protocol, representation, float(reg)))
    models = {}
    scaler_rows = []
    start_ws = current_process_working_set_bytes()
    for protocol, representation, reg in run_specs:
        raw = reps[representation]
        x_fit_raw = raw[dfit_indices]
        mean = x_fit_raw.mean(axis=0)
        scale = x_fit_raw.std(axis=0, ddof=0)
        scale[scale < 1e-12] = 1.0
        x_all = (raw - mean) / scale
        x_fit = x_all[dfit_indices]
        learner = RecursiveRidgeLearner(reg)
        learner.initialize(x_fit, dfit_y)
        init_w = learner.w.copy()
        init_digest = learner.state_digest()
        spec_key = (protocol, representation, reg)
        models[spec_key] = {"learner": learner, "x": x_all,
                            "init_w": init_w, "init_digest": init_digest,
                            "mean": mean, "scale": scale,
                            "update_seconds": 0.0, "updates": 0}
        scaler_rows.append({"protocol": protocol, "representation": representation,
                            "lambda": reg, "fit_count": len(dfit_y),
                            "mean_sha256": sha256_array(mean), "scale_sha256": sha256_array(scale),
                            "zero_scale_dims_replaced": int(np.sum(x_fit_raw.std(axis=0, ddof=0) < 1e-12)),
                            "initial_state_sha256": init_digest})
    write_csv_once(OUT / "fit_standardization_manifest.csv", scaler_rows,
                   ["protocol", "representation", "lambda", "fit_count", "mean_sha256", "scale_sha256",
                    "zero_scale_dims_replaced", "initial_state_sha256"])

    query_dir = OUT / "sealed_query_events"
    future_dir = OUT / "sealed_future_checkpoints"
    query_dir.mkdir(exist_ok=True)
    future_dir.mkdir(exist_ok=True)
    reveal_rows = []
    query_seal_rows = []
    future_seal_rows = []
    access_ledger = []
    d5_by_sha = tape_meta["d5_by_sha"]
    first_presentation = tape_meta["first_presentation"]
    d5_manifest = tape_meta["d5_manifest"]
    # Build an ID -> item/presentation mapping from exact source SHA only; no D-dev state is read.
    e2_by_sha = {r["source_sha256"].lower(): r["image_id"] for r in registered}
    item_for_e2 = {}
    for item_id, d5row in d5_manifest.items():
        image_id = e2_by_sha[d5row["sha256"].lower()]
        item_for_e2[image_id] = item_id

    for protocol in ("W", "X"):
        p = protocols[protocol]
        future = p["future"]
        future_indices = [id_to_index[r["image_id"]] for r in future]
        future_meta = {r["image_id"]: r for r in future}
        for cp in (0,):
            cp_rows = []
            for spec_key, model in models.items():
                pp, rep, reg = spec_key
                if pp != protocol:
                    continue
                learner = model["learner"]
                online_scores = learner.predict_scores(model["x"][future_indices])
                initial_scores = model["x"][future_indices] @ model["init_w"][:-1] + model["init_w"][-1]
                if cp == 0 and not np.array_equal(online_scores, initial_scores):
                    raise RuntimeError(f"B0/recursive initial score mismatch: {protocol}/{rep}/{reg}")
                for future_row, score, b0_score in zip(future, online_scores, initial_scores):
                    cp_rows.append({
                        "protocol": protocol, "checkpoint": cp, "representation": rep, "lambda": reg,
                        "image_id": future_row["image_id"], "product": future_row["product"],
                        "sample_key": future_row["sample_key"], "view": future_row["view"],
                        "source_group_type_evaluator_only": future_row.get("source_group_type", ""),
                        "role": "future_eval_candidate", "online_score": float(score),
                        "online_prediction": int(score >= THRESHOLD), "b0_score": float(b0_score),
                        "b0_prediction": int(b0_score >= THRESHOLD),
                        "online_state_sha256": learner.state_digest(),
                        "b0_initial_state_sha256": model["init_digest"],
                    })
            path = future_dir / f"{protocol}_cp{cp:02d}.csv"
            payload = csv_bytes(cp_rows, ["protocol", "checkpoint", "representation", "lambda", "image_id",
                "product", "sample_key", "view", "source_group_type_evaluator_only", "role", "online_score",
                "online_prediction", "b0_score", "b0_prediction", "online_state_sha256", "b0_initial_state_sha256"])
            digest = write_once(path, payload)
            if sha256_file(path) != digest:
                raise RuntimeError("future prediction checkpoint seal mismatch")
            future_seal_rows.append({"protocol": protocol, "checkpoint": cp,
                                     "file": str(path.relative_to(OUT)), "sha256": digest,
                                     "rows": len(cp_rows), "future_labels_read": False})

        for event_number, event in enumerate(p["feedback"], start=1):
            iid = event["image_id"]
            idx = id_to_index[iid]
            rows_before_reveal = []
            # Scores, identities and model state are committed before the corresponding label lookup.
            for spec_key, model in models.items():
                pp, rep, reg = spec_key
                if pp != protocol:
                    continue
                learner = model["learner"]
                score = float(learner.predict_scores(model["x"][idx:idx + 1])[0])
                b0_score = float(model["x"][idx:idx + 1] @ model["init_w"][:-1] + model["init_w"][-1])
                if event_number == 1 and score != b0_score:
                    raise RuntimeError(f"B0/recursive first-query score mismatch: {protocol}/{rep}/{reg}")
                rows_before_reveal.append({
                    "protocol": protocol, "event_index": event_number, "event_id": event["event_id"],
                    "stream_order": int(event["stream_order"]), "image_id": iid,
                    "sample_key": event["sample_key"], "product": event["product"], "view": event["view"],
                    "representation": rep, "lambda": reg, "score_before_reveal": score,
                    "prediction_before_reveal": int(score >= THRESHOLD),
                    "b0_score": b0_score, "b0_prediction": int(b0_score >= THRESHOLD),
                    "state_sha256_before_reveal": learner.state_digest(),
                    "revealed_fields": event["revealed_fields"],
                    "feedback_cost_status": event["feedback_cost_status"],
                })
            payload = csv_bytes(rows_before_reveal, ["protocol", "event_index", "event_id", "stream_order",
                "image_id", "sample_key", "product", "view", "representation", "lambda",
                "score_before_reveal", "prediction_before_reveal", "b0_score", "b0_prediction",
                "state_sha256_before_reveal", "revealed_fields", "feedback_cost_status"])
            event_path = query_dir / f"{protocol}_event{event_number:02d}_pre_reveal.csv"

            item_id = item_for_e2[iid]
            presentation_id = first_presentation[item_id]
            def reveal_state():
                return get_d5_first_state(item_id, presentation_id, D5 / "annotations.csv")
            def no_op(_state):
                return None
            state, digest = __import__("context_core").sealed_reveal_update(
                event_path, payload, reveal_state, no_op)
            state_binary = binary_target(state)
            reveal_rows.append({"protocol": protocol, "event_index": event_number,
                                "event_id": event["event_id"], "image_id": iid,
                                "label_state": state})
            access_ledger.append({"phase": "run-learning", "protocol": protocol,
                                  "event_id": event["event_id"], "image_id": iid,
                                  "role": "feedback_query_revealed_after_seal", "state": state})
            event_update_rows = []
            for spec_key, model in models.items():
                pp, rep, reg = spec_key
                if pp != protocol:
                    continue
                learner = model["learner"]
                before = learner.state_digest()
                update_seconds = 0.0
                if state_binary is not None:
                    update_seconds = learner.observe(model["x"][idx], int(state_binary), event["event_id"])
                    model["update_seconds"] += update_seconds
                    model["updates"] += 1
                after = learner.state_digest()
                event_update_rows.append({
                    "protocol": protocol, "event_index": event_number, "event_id": event["event_id"],
                    "image_id": iid, "representation": rep, "lambda": reg,
                    "state_sha256_before_update": before, "state_sha256_after_update": after,
                    "label_state": state, "binary_update": state_binary is not None,
                    "update_seconds": update_seconds,
                })
            reveal_path = query_dir / f"{protocol}_event{event_number:02d}_reveal_and_update.csv"
            reveal_hash = write_csv_once(reveal_path, event_update_rows,
                ["protocol", "event_index", "event_id", "image_id", "representation", "lambda",
                 "state_sha256_before_update", "state_sha256_after_update", "label_state",
                 "binary_update", "update_seconds"])
            query_seal_rows.append({"protocol": protocol, "event_index": event_number,
                                    "event_id": event["event_id"], "image_id": iid,
                                    "pre_reveal_file": str(event_path.relative_to(OUT)),
                                    "pre_reveal_sha256": digest,
                                    "reveal_update_file": str(reveal_path.relative_to(OUT)),
                                    "reveal_update_sha256": reveal_hash,
                                    "revealed_state": state, "update_count": sum(r["binary_update"] for r in event_update_rows)})
            # Future checkpoint j is produced only after event j reveal/update and remains label-blind.
            cp = event_number
            cp_rows = []
            for spec_key, model in models.items():
                pp, rep, reg = spec_key
                if pp != protocol:
                    continue
                learner = model["learner"]
                scores = learner.predict_scores(model["x"][future_indices])
                initial_scores = model["x"][future_indices] @ model["init_w"][:-1] + model["init_w"][-1]
                for future_row, score, b0_score in zip(future, scores, initial_scores):
                    cp_rows.append({
                        "protocol": protocol, "checkpoint": cp, "representation": rep, "lambda": reg,
                        "image_id": future_row["image_id"], "product": future_row["product"],
                        "sample_key": future_row["sample_key"], "view": future_row["view"],
                        "source_group_type_evaluator_only": future_row.get("source_group_type", ""),
                        "role": "future_eval_candidate", "online_score": float(score),
                        "online_prediction": int(score >= THRESHOLD), "b0_score": float(b0_score),
                        "b0_prediction": int(b0_score >= THRESHOLD),
                        "online_state_sha256": learner.state_digest(),
                        "b0_initial_state_sha256": model["init_digest"],
                    })
            cp_path = future_dir / f"{protocol}_cp{cp:02d}.csv"
            cp_digest = write_once(cp_path, csv_bytes(cp_rows, ["protocol", "checkpoint", "representation", "lambda", "image_id",
                "product", "sample_key", "view", "source_group_type_evaluator_only", "role", "online_score",
                "online_prediction", "b0_score", "b0_prediction", "online_state_sha256", "b0_initial_state_sha256"]))
            future_seal_rows.append({"protocol": protocol, "checkpoint": cp,
                                     "file": str(cp_path.relative_to(OUT)), "sha256": cp_digest,
                                     "rows": len(cp_rows), "future_labels_read": False})

    # Aggregate files are derived solely from already sealed per-event/per-checkpoint files.
    query_all = []
    for seal_row in query_seal_rows:
        query_all.extend(rows(OUT / seal_row["pre_reveal_file"]))
    future_all = []
    for seal_row in future_seal_rows:
        future_all.extend(rows(OUT / seal_row["file"]))
    write_csv_once(OUT / "query_pre_reveal_predictions.csv", query_all,
                   ["protocol", "event_index", "event_id", "stream_order", "image_id", "sample_key", "product", "view",
                    "representation", "lambda", "score_before_reveal", "prediction_before_reveal", "b0_score", "b0_prediction",
                    "state_sha256_before_reveal", "revealed_fields", "feedback_cost_status"])
    write_csv_once(OUT / "future_predictions.csv", future_all,
                   ["protocol", "checkpoint", "representation", "lambda", "image_id", "product", "sample_key", "view",
                    "source_group_type_evaluator_only", "role", "online_score", "online_prediction", "b0_score", "b0_prediction",
                    "online_state_sha256", "b0_initial_state_sha256"])
    write_csv_once(OUT / "feedback_reveals_private.csv", reveal_rows,
                   ["protocol", "event_index", "event_id", "image_id", "label_state"])
    write_csv_once(OUT / "label_access_ledger_private.csv", access_ledger,
                   ["phase", "protocol", "event_id", "image_id", "role", "state"])
    write_csv_once(OUT / "query_event_seals.csv", query_seal_rows,
                   ["protocol", "event_index", "event_id", "image_id", "pre_reveal_file", "pre_reveal_sha256",
                    "reveal_update_file", "reveal_update_sha256", "revealed_state", "update_count"])
    write_csv_once(OUT / "future_checkpoint_seals.csv", future_seal_rows,
                   ["protocol", "checkpoint", "file", "sha256", "rows", "future_labels_read"])
    # Runtime/state summary contains no future annotations.
    model_stats = []
    for spec_key, model in models.items():
        pp, rep, reg = spec_key
        model_stats.append({"protocol": pp, "representation": rep, "lambda": reg,
                            "d_fit_binary_count": len(dfit_y), "feedback_events": 12,
                            "binary_updates": model["updates"], "cumulative_update_seconds": model["update_seconds"],
                            "initial_state_bytes": int(model["learner"].state_payload_bytes()),
                            "final_state_bytes": int(model["learner"].state_payload_bytes()),
                            "b0_head_parameter_bytes": int(model["init_w"].nbytes),
                            "initial_state_sha256": model["init_digest"],
                            "final_state_sha256": model["learner"].state_digest()})
    write_csv_once(OUT / "learner_resource_state_private.csv", model_stats,
                   ["protocol", "representation", "lambda", "d_fit_binary_count", "feedback_events", "binary_updates",
                    "cumulative_update_seconds", "initial_state_bytes", "final_state_bytes", "b0_head_parameter_bytes",
                    "initial_state_sha256", "final_state_sha256"])
    # Preserve D-fit label use separately; future roles do not occur in this table.
    dfit_log = [{"image_id": iid, "data_role": "D-fit", "state_binary": value,
                 "label_source": dfit_sources[iid], "product": dfit_products[iid]}
                for iid, value in dfit_labels.items()]
    write_csv_once(OUT / "dfit_label_use_private.csv", dfit_log,
                   ["image_id", "data_role", "state_binary", "label_source", "product"])
    elapsed = time.perf_counter() - start
    resource = {"wall_seconds": elapsed, "process_seconds": time.process_time(),
                "process_working_set_start_bytes": start_ws,
                "process_working_set_end_bytes": current_process_working_set_bytes(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "torch_imported": False, "gpu_used": False,
                "dfit_first_state_counts": dfit_counts["state_counts"],
                "dfit_binary_used": dfit_counts["binary_count"],
                "tape_sha256": tape_meta["tape_sha256"], "tape_rows": tape_meta["tape_rows"],
                "protocol_counts": {p: {"feedback_events": len(v["feedback"]), "future_candidates": len(v["future"]),
                                         "feedback_groups": len(v["feedback_groups"]), "future_groups": len(v["future_groups"])}
                                    for p, v in protocols.items()}}
    write_json_once(OUT / "learning_resource_usage.json", resource)
    # Verify all required event and checkpoint files exist and are hash-stable before evaluator access.
    expected_future = 2 * 13
    if len(future_seal_rows) != expected_future or len(query_seal_rows) != 24:
        raise RuntimeError("missing sealed causal event/checkpoint rows")
    for s in future_seal_rows:
        if sha256_file(OUT / s["file"]) != s["sha256"]:
            raise RuntimeError("future checkpoint changed before trajectory receipt")
    for s in query_seal_rows:
        if sha256_file(OUT / s["pre_reveal_file"]) != s["pre_reveal_sha256"]:
            raise RuntimeError("pre-reveal prediction changed after seal")
    receipt = {
        "phase": "A-I-3 causal learning trajectories sealed; future labels not read",
        "sealed_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage_a_seal_sha256": sha256_file(OUT / "stage_a_feature_seal.json"),
        "registered_input_sha256": E2_MANIFEST_SHA,
        "tape_sha256": tape_meta["tape_sha256"], "dfit_used_binary_count": len(dfit_y),
        "future_labels_read": False,
        "query_event_seals": query_seal_rows,
        "future_checkpoint_seals": future_seal_rows,
        "aggregate_future_predictions_sha256": sha256_file(OUT / "future_predictions.csv"),
        "aggregate_query_predictions_sha256": sha256_file(OUT / "query_pre_reveal_predictions.csv"),
        "run_spec_count": len(run_specs), "model_state_summary_sha256": sha256_file(OUT / "learner_resource_state_private.csv"),
    }
    write_json_once(receipt_path, receipt)
    return receipt


def _metric_values(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.int64)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    tpr = tp / (tp + fn) if tp + fn else None
    tnr = tn / (tn + fp) if tn + fp else None
    ba = (tpr + tnr) / 2.0 if tpr is not None and tnr is not None else None
    ap = float(average_precision_score(y, score)) if np.any(y == 1) else None
    auc = float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None
    return {"n": len(y), "present": int(np.sum(y == 1)), "absent": int(np.sum(y == 0)),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp, "fnr": (fn / (fn + tp) if fn + tp else None),
            "fpr": (fp / (fp + tn) if fp + tn else None), "ba": ba, "ap": ap, "roc_auc": auc}


def _macro_product_metrics(items: Sequence[dict], score_key: str, pred_key: str) -> tuple[dict, list[dict]]:
    by_product: dict[str, list[dict]] = defaultdict(list)
    for r in items:
        by_product[r["product"]].append(r)
    product_rows = []
    for product, group in sorted(by_product.items()):
        ys = np.asarray([int(r["y"]) for r in group], dtype=np.int64)
        scores = np.asarray([float(r[score_key]) for r in group], dtype=np.float64)
        preds = np.asarray([int(r[pred_key]) for r in group], dtype=np.int64)
        m = _metric_values(ys, scores, preds)
        product_rows.append({"product": product, **m})
    ba_vals = [r["ba"] for r in product_rows if r["ba"] is not None]
    ap_vals = [r["ap"] for r in product_rows if r["ap"] is not None and r["present"] > 0 and r["absent"] > 0]
    auc_vals = [r["roc_auc"] for r in product_rows if r["roc_auc"] is not None]
    return {"macro_product_ba": float(np.mean(ba_vals)) if ba_vals else None,
            "macro_product_ap_both_class_products": float(np.mean(ap_vals)) if ap_vals else None,
            "macro_product_auc_both_class_products": float(np.mean(auc_vals)) if auc_vals else None,
            "ba_defined_products": len(ba_vals), "ap_defined_both_class_products": len(ap_vals),
            "auc_defined_products": len(auc_vals)}, product_rows


def _read_d5_first_states(allowed_e2_ids: set[str]) -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, str]]:
    _by_sha, first_pid_by_item, manifest = d5_metadata_maps()
    labels, source, item_id_by_e2 = {}, {}, {}
    registered, _, _ = verify_e2_manifests()
    e2_by_sha = {r["source_sha256"].lower(): r for r in registered}
    allowed_item_pids = {}
    item_to_e2 = {}
    for item_id, m in manifest.items():
        iid = e2_by_sha[m["sha256"].lower()]["image_id"]
        if iid not in allowed_e2_ids:
            continue
        pid = first_pid_by_item[item_id]
        allowed_item_pids[item_id] = pid
        item_to_e2[item_id] = iid
        source[iid] = m
        item_id_by_e2[iid] = item_id
    allowed_annotations = selected_rows(D5 / "annotations.csv",
        lambda r: r.get("item_id") in allowed_item_pids and
                  r.get("presentation_id") == allowed_item_pids[r.get("item_id", "")])
    by_item = {r["item_id"]: r for r in allowed_annotations}
    if set(by_item) != set(allowed_item_pids):
        raise RuntimeError("D5 evaluator FIRST labels missing for an allowed future item")
    for item_id, pid in allowed_item_pids.items():
        ann = by_item[item_id]
        if ann.get("presentation_id") != pid:
            raise RuntimeError(f"D5 FIRST annotation identity mismatch {item_id}")
        iid = item_to_e2[item_id]
        state = ann.get("state", "")
        if state not in STATES:
            raise RuntimeError(f"invalid D5 state {item_id}")
        labels[iid] = state
    return labels, source, item_id_by_e2


def _read_p3_d_eval_labels() -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    # Called only after Stage A and learner trajectories are sealed. Read the frozen G1C
    # evaluator rows for D-eval only; D-cal label rows are discarded by the role predicate.
    first_rows = selected_rows(P3_ITEM_EVAL, lambda r: r.get("study_role") == "P3_G1A_D_EVAL")
    first_labels = {r["opaque_image_id"]: r for r in first_rows}
    if len(first_labels) != 80 or len(first_rows) != 80:
        raise RuntimeError(f"P3 G1C D-eval FIRST rows {len(first_rows)}/unique {len(first_labels)}")
    for iid, a in first_labels.items():
        state = a.get("state", "")
        if state not in STATES:
            raise RuntimeError(f"P3 invalid G1C FIRST state {iid}")
    repeat_rows = selected_rows(P3_REPEAT_PAIRS, lambda r: r.get("study_role") == "P3_G1A_D_EVAL")
    repeated = {r["opaque_image_id"]: r for r in repeat_rows}
    if len(repeat_rows) != 6 or len(repeated) != 6:
        raise RuntimeError(f"P3 G1C D-eval blind repeat rows {len(repeat_rows)}/unique {len(repeated)}")
    for iid, pair in repeated.items():
        if iid not in first_labels:
            raise RuntimeError(f"P3 repeat has no D-eval FIRST record: {iid}")
        if pair.get("registered_first_state") != first_labels[iid].get("state"):
            raise RuntimeError(f"P3 repeat/FIRST state mismatch against evaluator: {iid}")
        computed = pair.get("registered_first_state") == pair.get("repeat_state")
        recorded = pair.get("exact_agreement")
        if recorded in {"1", "1.0", "true", "True"} and not computed:
            raise RuntimeError(f"P3 repeat agreement flag mismatch: {iid}")
        if recorded in {"0", "0.0", "false", "False"} and computed:
            raise RuntimeError(f"P3 repeat disagreement flag mismatch: {iid}")
    return first_labels, repeated


def _localization_evaluation() -> dict:
    roi_rows = rows(OUT / "p3_d_eval_label_blind_roi.csv")
    roi_by_id = {r["opaque_image_id"]: r for r in roi_rows}
    first, repeats = _read_p3_d_eval_labels()
    geometries = json.loads((OUT / "p3_d_eval_canonical_geometry.json").read_text(encoding="utf-8"))
    # Reload only the 80 registered valid-patch masks, after the Stage-A ROI is sealed.
    queue, image_map, receipts = _p3_authorized_identities()
    queue_by_id = {r["opaque_image_id"]: r for r in queue}
    product_rows = []
    item_results = []
    repeat_disagreements = {iid for iid, row in repeats.items()
                            if row["registered_first_state"] != row["repeat_state"]}
    state_counts = Counter(row["state"] for row in first.values())
    invalid_coordinates = 0
    present_without_valid_point = 0
    valid_present_points = []
    for iid, ann in first.items():
        roi = roi_by_id[iid]
        q = queue_by_id[iid]
        state = ann["state"]
        x_raw, y_raw = ann.get("point_x_normalized", ""), ann.get("point_y_normalized", "")
        has_point = state == "present" and bool(x_raw and y_raw and ann.get("location_kind", "").lower() == "point")
        point_info = None
        mask = None
        point_error = ""
        if has_point:
            feature_dir = P3A / "dinov2" / "items" / iid
            record = json.loads((feature_dir / "record.json").read_text(encoding="utf-8"))
            spec = record["arrays"]["valid_patch_mask"]
            mask = load_array_verified(feature_dir / spec["file"], spec["file_sha256"], (1024,), "bool")
            if sha256_array(mask) != spec["array_sha256"]:
                raise RuntimeError(f"P3 mask SHA mismatch during localization evaluation: {iid}")
            try:
                point_info = point_to_canonical(float(x_raw), float(y_raw), geometries[iid], mask)
            except Exception as e:
                point_error = str(e)
                invalid_coordinates += 1
        if state == "present" and point_info is not None:
            valid_present_points.append(iid)
            windows = enumerate_windows(mask)
            roi_row, roi_col = int(roi["roi_row"]), int(roi["roi_col"])
            hit = int(roi_row <= point_info["row"] < roi_row + 3 and
                      roi_col <= point_info["col"] < roi_col + 3)
            novelty_distance = point_window_distance(point_info["x_canonical"], point_info["y_canonical"],
                                                      roi_row, roi_col)
            random_prob = window_hit_probability(point_info["row"], point_info["col"], windows)
            random_dist = random_window_expected_distance(point_info["x_canonical"], point_info["y_canonical"], windows)
            include_main = iid not in repeat_disagreements
            item_results.append({
                "opaque_image_id": iid, "opaque_group_id": q["opaque_group_id"], "product": q["product"],
                "candidate_kind": q["candidate_kind"], "state": state,
                "first_repeat_disagreement": iid in repeat_disagreements,
                "include_main": include_main, "roi_row": roi_row, "roi_col": roi_col,
                "point_row": point_info["row"], "point_col": point_info["col"], "point_hit": hit,
                "novelty_center_distance_px": novelty_distance,
                "random_window_hit_probability": random_prob,
                "random_window_expected_center_distance_px": random_dist,
                "hit_gain_over_random": hit - random_prob,
                "distance_gain_over_random_px": random_dist - novelty_distance,
                "valid_window_count": len(windows), "point_x_canonical": point_info["x_canonical"],
                "point_y_canonical": point_info["y_canonical"],
            })
        elif state == "present":
            present_without_valid_point += 1
            item_results.append({"opaque_image_id": iid, "opaque_group_id": q["opaque_group_id"],
                                 "product": q["product"], "candidate_kind": q["candidate_kind"],
                                 "state": state, "first_repeat_disagreement": iid in repeat_disagreements,
                                 "include_main": False, "invalid_coordinate_reason": point_error or "missing_point"})
    for product in sorted({r["product"] for r in first.values()}):
        rows_for_product = [r for r in item_results if r.get("product") == product and "point_hit" in r]
        main = [r for r in rows_for_product if r["include_main"]]
        product_rows.append({"product": product,
                             "present_first_total": sum(1 for r in first.values() if r.get("product") == product and r.get("state") == "present"),
                             "valid_present_point_count": len(rows_for_product),
                             "main_point_count": len(main),
                             "main_point_hit_count": sum(int(r["point_hit"]) for r in main),
                             "main_point_hit_rate": (float(np.mean([r["point_hit"] for r in main])) if main else None),
                             "main_mean_random_hit_probability": (float(np.mean([r["random_window_hit_probability"] for r in main])) if main else None),
                             "main_mean_novelty_distance_px": (float(np.mean([r["novelty_center_distance_px"] for r in main])) if main else None),
                             "main_mean_random_distance_px": (float(np.mean([r["random_window_expected_center_distance_px"] for r in main])) if main else None),
                             "main_registered_group_count": len({r["opaque_group_id"] for r in main}),
                             "known_repeat_disagreement_count": sum(r.get("first_repeat_disagreement", False) for r in rows_for_product)})
    main = [r for r in item_results if r.get("point_hit") is not None and r["include_main"]]
    sensitivity = [r for r in item_results if r.get("point_hit") is not None]
    group_rows = []
    for group in sorted({r["opaque_group_id"] for r in item_results if r.get("point_hit") is not None}):
        group_items = [r for r in item_results if r.get("opaque_group_id") == group and r.get("point_hit") is not None]
        group_rows.append({"opaque_group_id": group, "product": group_items[0]["product"],
                           "point_count": len(group_items),
                           "main_count": sum(r["include_main"] for r in group_items),
                           "main_hits": sum(int(r["point_hit"]) for r in group_items if r["include_main"]),
                           "main_hit_rate": (float(np.mean([r["point_hit"] for r in group_items if r["include_main"]]))
                                             if any(r["include_main"] for r in group_items) else None),
                           "sensitivity_hits": sum(int(r["point_hit"]) for r in group_items),
                           "sensitivity_hit_rate": float(np.mean([r["point_hit"] for r in group_items]))})
    summary = {
        "first_unique_d_eval_count": len(first), "state_counts": dict(state_counts),
        "present_total": int(state_counts["present"]),
        "valid_point_positive_count": len(valid_present_points),
        "invalid_coordinate_count": invalid_coordinates,
        "present_without_valid_point": present_without_valid_point,
        "blind_repeat_pairs_d_eval": len(repeats),
        "blind_repeat_disagreement_count": len(repeat_disagreements),
        "repeat_disagreement_image_ids_private": sorted(repeat_disagreements),
        "main_excluded_disagreement_present_count": sum(iid in repeat_disagreements for iid in valid_present_points),
        "main_point_count": len(main), "main_group_count": len({r["opaque_group_id"] for r in main}),
        "main_point_hit_count": sum(int(r["point_hit"]) for r in main),
        "main_point_hit_rate": float(np.mean([r["point_hit"] for r in main])) if main else None,
        "main_random_window_expected_hit_rate": float(np.mean([r["random_window_hit_probability"] for r in main])) if main else None,
        "main_hit_gain_over_random": (float(np.mean([r["point_hit"] for r in main]) -
                                              np.mean([r["random_window_hit_probability"] for r in main])) if main else None),
        "main_mean_novelty_center_distance_px": float(np.mean([r["novelty_center_distance_px"] for r in main])) if main else None,
        "main_random_window_expected_center_distance_px": float(np.mean([r["random_window_expected_center_distance_px"] for r in main])) if main else None,
        "main_distance_gain_over_random_px": (float(np.mean([r["random_window_expected_center_distance_px"] for r in main]) -
                                                     np.mean([r["novelty_center_distance_px"] for r in main])) if main else None),
        "sensitivity_all_first_present_with_valid_point_count": len(sensitivity),
        "sensitivity_point_hit_count": sum(int(r["point_hit"]) for r in sensitivity),
        "sensitivity_point_hit_rate": float(np.mean([r["point_hit"] for r in sensitivity])) if sensitivity else None,
        "sensitivity_random_expected_hit_rate": float(np.mean([r["random_window_hit_probability"] for r in sensitivity])) if sensitivity else None,
        "sensitivity_mean_center_distance_px": float(np.mean([r["novelty_center_distance_px"] for r in sensitivity])) if sensitivity else None,
        "sensitivity_random_expected_center_distance_px": float(np.mean([r["random_window_expected_center_distance_px"] for r in sensitivity])) if sensitivity else None,
        "metric_definition": "PointHit is whether the selected 3x3 patch window contains the point-mapped valid patch; Random is exact expectation over all fully valid 3x3 windows, uniformly weighted.",
    }
    write_csv_once(OUT / "p3_localization_item_results_private.csv", item_results,
                   ["opaque_image_id", "opaque_group_id", "product", "candidate_kind", "state",
                    "first_repeat_disagreement", "include_main", "roi_row", "roi_col", "point_row", "point_col",
                    "point_hit", "novelty_center_distance_px", "random_window_hit_probability",
                    "random_window_expected_center_distance_px", "hit_gain_over_random", "distance_gain_over_random_px",
                    "valid_window_count", "point_x_canonical", "point_y_canonical", "invalid_coordinate_reason"])
    write_csv_once(OUT / "p3_localization_product_summary.csv", product_rows,
                   ["product", "present_first_total", "valid_present_point_count", "main_point_count",
                    "main_point_hit_count", "main_point_hit_rate", "main_mean_random_hit_probability",
                    "main_mean_novelty_distance_px", "main_mean_random_distance_px",
                    "main_registered_group_count", "known_repeat_disagreement_count"])
    write_csv_once(OUT / "p3_localization_group_summary_private.csv", group_rows,
                   ["opaque_group_id", "product", "point_count", "main_count", "main_hits", "main_hit_rate",
                    "sensitivity_hits", "sensitivity_hit_rate"])
    write_json_once(OUT / "p3_localization_summary.json", summary)
    return summary


def _evaluate_learning() -> dict:
    future_path = OUT / "future_predictions.csv"
    predictions = rows(future_path)
    allowed_future_ids = {r["image_id"] for r in predictions}
    future_labels, d5_source, item_by_e2 = _read_d5_first_states(allowed_future_ids)
    # Seven primary representations plus two extra lambdas for CLS and RC-Diff = 11 configs/protocol.
    expected_prediction_rows = 2 * 13 * 11 * 24
    if len(predictions) != expected_prediction_rows:
        raise RuntimeError(f"future prediction row count {len(predictions)} != {expected_prediction_rows}")
    enriched = []
    for r in predictions:
        iid = r["image_id"]
        if iid not in future_labels:
            raise RuntimeError(f"future prediction lacks evaluator FIRST label {iid}")
        state = future_labels[iid]
        target = binary_target(state)
        enriched.append({**r, "y": target, "attribute_state": state,
                         "source_group_type_evaluator_only": d5_source[iid].get("source_group_type", ""),
                         "candidate_source_type_evaluator_only": d5_source[iid].get("view_anomaly_class_metadata_only", "")})
    # Freeze aggregate future labels only after verifying all prediction receipts.
    write_csv_once(OUT / "future_predictions_with_first_labels_private.csv", enriched,
                   ["protocol", "checkpoint", "representation", "lambda", "image_id", "product", "sample_key", "view",
                    "source_group_type_evaluator_only", "candidate_source_type_evaluator_only", "role", "online_score",
                    "online_prediction", "b0_score", "b0_prediction", "online_state_sha256", "b0_initial_state_sha256",
                    "y", "attribute_state"])
    # Each protocol/representation/lambda shares exactly the same future identities and labels at a checkpoint.
    grouped: dict[tuple[str, str, float, int], list[dict]] = defaultdict(list)
    for r in enriched:
        grouped[(r["protocol"], r["representation"], float(r["lambda"]), int(r["checkpoint"]))].append(r)
    curves, products, groups, item_changes = [], [], [], []
    state_counts_rows = []
    product_state_rows = []
    registered_group_state_rows = []
    by_proto_future_ids = {}
    for protocol in ("W", "X"):
        selected = [r for r in enriched if r["protocol"] == protocol and int(r["checkpoint"]) == 0 and r["representation"] == "Global_CLS" and float(r["lambda"]) == 1.0]
        unique_by_id = {r["image_id"]: r for r in selected}
        if len(unique_by_id) != 24:
            raise RuntimeError(f"{protocol} unique future set count mismatch")
        by_proto_future_ids[protocol] = set(unique_by_id)
        status_counts = Counter(r["attribute_state"] for r in unique_by_id.values())
        state_counts_rows.append({"protocol": protocol, "future_views": 24,
                                  "present": status_counts["present"], "absent_assessable": status_counts["absent_assessable"],
                                  "unobservable_or_uncertain": status_counts["unobservable_or_uncertain"],
                                  "not_applicable": status_counts["not_applicable"],
                                  "binary_evaluable": status_counts["present"] + status_counts["absent_assessable"],
                                  "binary_coverage": (status_counts["present"] + status_counts["absent_assessable"]) / 24})
        by_product = defaultdict(Counter)
        by_group = defaultdict(Counter)
        group_product = {}
        for r in unique_by_id.values():
            by_product[r["product"]][r["attribute_state"]] += 1
            key = (r["product"], r["sample_key"])
            by_group[key][r["attribute_state"]] += 1
            group_product[key] = r["product"]
        for product, counts in sorted(by_product.items()):
            binary_n = counts["present"] + counts["absent_assessable"]
            product_state_rows.append({"protocol": protocol, "product": product,
                "future_views": sum(counts.values()), "present": counts["present"],
                "absent_assessable": counts["absent_assessable"],
                "unobservable_or_uncertain": counts["unobservable_or_uncertain"],
                "not_applicable": counts["not_applicable"], "binary_evaluable": binary_n,
                "binary_coverage": binary_n / sum(counts.values()) if counts else None})
        for key, counts in sorted(by_group.items()):
            binary_n = counts["present"] + counts["absent_assessable"]
            registered_group_state_rows.append({"protocol": protocol, "product": key[0], "sample_key": key[1],
                "future_views": sum(counts.values()), "present": counts["present"],
                "absent_assessable": counts["absent_assessable"],
                "unobservable_or_uncertain": counts["unobservable_or_uncertain"],
                "not_applicable": counts["not_applicable"], "binary_evaluable": binary_n,
                "binary_coverage": binary_n / sum(counts.values()) if counts else None})
    if by_proto_future_ids["W"] != by_proto_future_ids["X"]:
        # W and X may use different candidate sets; keep valid but report this fact.
        same_future_sets = False
    else:
        same_future_sets = True

    for (protocol, rep, reg, cp), group in sorted(grouped.items()):
        binary = [r for r in group if r["y"] is not None]
        if len({r["image_id"] for r in group}) != 24:
            raise RuntimeError("future checkpoint candidate identity mismatch")
        if binary:
            y = np.asarray([r["y"] for r in binary], dtype=np.int64)
            score = np.asarray([float(r["online_score"]) for r in binary])
            pred = np.asarray([int(r["online_prediction"]) for r in binary], dtype=np.int64)
            b0_pred = np.asarray([int(r["b0_prediction"]) for r in binary], dtype=np.int64)
            overall = _metric_values(y, score, pred)
            mprod, p_rows = _macro_product_metrics(binary, "online_score", "online_prediction")
            b0_mprod, _ = _macro_product_metrics(binary, "b0_score", "b0_prediction")
            incorrect0 = b0_pred != y
            incorrect = pred != y
            repair_mask = incorrect0 & ~incorrect
            harm_mask = ~incorrect0 & incorrect
            repair = int(repair_mask.sum())
            harm = int(harm_mask.sum())
            repair_denom = int(incorrect0.sum())
            harm_denom = int((~incorrect0).sum())
            binary_group_keys = [(r["product"], r["sample_key"]) for r in binary]
            repair_groups = {binary_group_keys[i] for i, ok in enumerate(repair_mask) if ok}
            harm_groups = {binary_group_keys[i] for i, ok in enumerate(harm_mask) if ok}
            net = int(np.sum(pred == y) - np.sum(b0_pred == y))
            if repair - harm != net:
                raise RuntimeError(f"repair-harm invariant fails {protocol}/{rep}/{reg}/{cp}")
            coverage = len(binary) / 24
            for pr in p_rows:
                # Product counts by feedback status and per-product paired changes.
                prod_items = [r for r in binary if r["product"] == pr["product"]]
                b0_wrong = sum(int(r["b0_prediction"]) != int(r["y"]) for r in prod_items)
                repaired = sum(int(r["b0_prediction"]) != int(r["y"]) and int(r["online_prediction"]) == int(r["y"]) for r in prod_items)
                harmed = sum(int(r["b0_prediction"]) == int(r["y"]) and int(r["online_prediction"]) != int(r["y"]) for r in prod_items)
                p_groups = {(r["product"], r["sample_key"]) for r in prod_items}
                changed_groups = {(r["product"], r["sample_key"]) for r in prod_items
                                  if int(r["online_prediction"]) != int(r["b0_prediction"])}
                products.append({"protocol": protocol, "checkpoint": cp, "representation": rep, "lambda": reg,
                                 **pr, "repair": repaired, "harm": harmed, "repair_denom": b0_wrong,
                                 "repair_rate": repaired / b0_wrong if b0_wrong else None,
                                 "harm_denom": len(prod_items) - b0_wrong,
                                 "harm_rate": harmed / (len(prod_items) - b0_wrong) if len(prod_items) > b0_wrong else None,
                                 "future_groups": len(p_groups), "changed_groups": len(changed_groups)})
            # Group-level support, BA where both classes exist, and raw paired changes.
            for group_key in sorted(set(binary_group_keys)):
                gitems = [r for r in binary if (r["product"], r["sample_key"]) == group_key]
                gy = np.asarray([r["y"] for r in gitems], dtype=np.int64)
                gp = np.asarray([r["online_prediction"] for r in gitems], dtype=np.int64)
                gscore = np.asarray([r["online_score"] for r in gitems], dtype=np.float64)
                gb0 = np.asarray([r["b0_prediction"] for r in gitems], dtype=np.int64)
                gm = _metric_values(gy, gscore, gp)
                grepair = int(np.sum((gb0 != gy) & (gp == gy)))
                gharm = int(np.sum((gb0 == gy) & (gp != gy)))
                groups.append({"protocol": protocol, "checkpoint": cp, "representation": rep, "lambda": reg,
                               "product": group_key[0], "sample_key": group_key[1], **gm,
                               "repair": grepair, "harm": gharm,
                               "changed_views": int(np.sum(gp != gb0)), "view_count": len(gitems)})
            for r in binary:
                item_changes.append({**r,
                                     "baseline_correct": int(r["b0_prediction"]) == int(r["y"]),
                                     "online_correct": int(r["online_prediction"]) == int(r["y"]),
                                     "repair": int(r["b0_prediction"]) != int(r["y"]) and int(r["online_prediction"]) == int(r["y"]),
                                     "harm": int(r["b0_prediction"]) == int(r["y"]) and int(r["online_prediction"]) != int(r["y"])})
            curves.append({"protocol": protocol, "checkpoint": cp, "representation": rep, "lambda": reg,
                           "binary_future_views": len(binary), "future_total_views": 24,
                           "unknown_or_na_views": 24 - len(binary), "coverage": coverage,
                           "present": overall["present"], "absent": overall["absent"],
                           "tn": overall["tn"], "fp": overall["fp"], "fn": overall["fn"], "tp": overall["tp"],
                           "fnr": overall["fnr"], "fpr": overall["fpr"], "view_ba": overall["ba"],
                           "macro_product_ba": mprod["macro_product_ba"],
                           "macro_product_ap": mprod["macro_product_ap_both_class_products"],
                           "macro_product_auc": mprod["macro_product_auc_both_class_products"],
                           "ba_defined_products": mprod["ba_defined_products"],
                           "ap_defined_products": mprod["ap_defined_both_class_products"],
                           "auc_defined_products": mprod["auc_defined_products"],
                           "b0_macro_product_ba": b0_mprod["macro_product_ba"],
                           "repair": repair, "repair_denom": repair_denom,
                           "repair_rate": repair / repair_denom if repair_denom else None,
                           "harm": harm, "harm_denom": harm_denom,
                           "harm_rate": harm / harm_denom if harm_denom else None,
                           "net_correct_delta": net,
                           "repair_groups": len(repair_groups), "harm_groups": len(harm_groups),
                           "repair_products": len({p for p, _ in repair_groups}),
                           "harm_products": len({p for p, _ in harm_groups})})
        else:
            curves.append({"protocol": protocol, "checkpoint": cp, "representation": rep, "lambda": reg,
                           "future_total_views": 24, "binary_future_views": 0, "coverage": 0.0})

    curve_rows = curves
    write_csv_once(OUT / "learning_curves.csv", curve_rows,
                   ["protocol", "checkpoint", "representation", "lambda", "binary_future_views", "future_total_views",
                    "unknown_or_na_views", "coverage", "present", "absent", "tn", "fp", "fn", "tp", "fnr", "fpr",
                    "view_ba", "macro_product_ba", "macro_product_ap", "macro_product_auc", "ba_defined_products",
                    "ap_defined_products", "auc_defined_products", "b0_macro_product_ba", "repair", "repair_denom",
                    "repair_rate", "harm", "harm_denom", "harm_rate", "net_correct_delta", "repair_groups",
                    "harm_groups", "repair_products", "harm_products"])
    write_csv_once(OUT / "product_metrics.csv", products,
                   ["protocol", "checkpoint", "representation", "lambda", "product", "n", "present", "absent",
                    "tn", "fp", "fn", "tp", "fnr", "fpr", "ba", "ap", "roc_auc", "repair", "harm",
                    "repair_denom", "repair_rate", "harm_denom", "harm_rate", "future_groups", "changed_groups"])
    write_csv_once(OUT / "registered_group_metrics_private.csv", groups,
                   ["protocol", "checkpoint", "representation", "lambda", "product", "sample_key", "n", "present", "absent",
                    "tn", "fp", "fn", "tp", "fnr", "fpr", "ba", "ap", "roc_auc", "repair", "harm",
                    "changed_views", "view_count"])
    write_csv_once(OUT / "per_future_item_results_private.csv", item_changes,
                   ["protocol", "checkpoint", "representation", "lambda", "image_id", "product", "sample_key", "view",
                    "source_group_type_evaluator_only", "candidate_source_type_evaluator_only", "role", "online_score",
                    "online_prediction", "b0_score", "b0_prediction", "online_state_sha256", "b0_initial_state_sha256",
                    "y", "attribute_state", "baseline_correct", "online_correct", "repair", "harm"])
    write_csv_once(OUT / "future_state_counts.csv", state_counts_rows,
                   ["protocol", "future_views", "present", "absent_assessable", "unobservable_or_uncertain",
                    "not_applicable", "binary_evaluable", "binary_coverage"])
    write_csv_once(OUT / "product_state_counts.csv", product_state_rows,
                   ["protocol", "product", "future_views", "present", "absent_assessable",
                    "unobservable_or_uncertain", "not_applicable", "binary_evaluable", "binary_coverage"])
    write_csv_once(OUT / "registered_group_state_counts_private.csv", registered_group_state_rows,
                   ["protocol", "product", "sample_key", "future_views", "present", "absent_assessable",
                    "unobservable_or_uncertain", "not_applicable", "binary_evaluable", "binary_coverage"])

    # Evaluator-only source-category diagnostic; categories are not labels for training.
    diagnostic_registered = verify_e2_manifests()[0]
    dfit_labels, _, _, dfit_detail = load_dfit_labels(diagnostic_registered)
    registered_diag_by_id = {r["image_id"]: r for r in diagnostic_registered}
    source_diag = []
    for iid, y in dfit_labels.items():
        if y is None:
            state = "unknown_or_na"
        else:
            state = "present" if y == 1 else "absent_assessable"
        dfit_item = registered_diag_by_id[iid]
        src_type = dfit_detail["source_type_by_id"].get(iid, "UNKNOWN")
        source_diag.append({"data_role": "D-fit", "product": dfit_item.get("product", ""),
                            "source_type_metadata_only": src_type, "attribute_state": state, "count": 1})
    for iid, state in future_labels.items():
        m = d5_source[iid]
        source_diag.append({"data_role": "D-dev", "product": m.get("product", ""),
                            "source_type_metadata_only": m.get("view_anomaly_class_metadata_only", "UNKNOWN"),
                            "attribute_state": state, "count": 1})
    crosstab = Counter((r["data_role"], r["product"], r["source_type_metadata_only"], r["attribute_state"])
                       for r in source_diag)
    write_csv_once(OUT / "evaluator_source_type_attribute_crosstab_private.csv",
                   [{"data_role": k[0], "product": k[1], "source_type_metadata_only": k[2],
                     "attribute_state": k[3], "count": v} for k, v in sorted(crosstab.items())],
                   ["data_role", "product", "source_type_metadata_only", "attribute_state", "count"])
    return {"curves": curve_rows, "product_metrics": products, "group_metrics": groups,
            "state_counts": state_counts_rows, "same_future_sets_W_X": same_future_sets,
            "dfit_label_counts": {"all": 54, "binary": 52}, "enriched_rows": len(enriched)}


def command_evaluate() -> dict:
    start = time.perf_counter()
    receipt_path = OUT / "trajectory_receipt.json"
    if not receipt_path.is_file():
        raise RuntimeError("no sealed learner trajectory receipt; evaluator cannot read future labels")
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("future_labels_read") is not False:
        raise RuntimeError("trajectory receipt indicates future label access")
    if sha256_file(OUT / "stage_a_feature_seal.json") != receipt["stage_a_seal_sha256"]:
        raise RuntimeError("Stage A seal changed")
    for s in receipt["future_checkpoint_seals"]:
        if sha256_file(OUT / s["file"]) != s["sha256"]:
            raise RuntimeError(f"future checkpoint integrity failure: {s['file']}")
    for s in receipt["query_event_seals"]:
        if sha256_file(OUT / s["pre_reveal_file"]) != s["pre_reveal_sha256"]:
            raise RuntimeError(f"pre-reveal integrity failure: {s['pre_reveal_file']}")
    learning = _evaluate_learning()
    localization = _localization_evaluation()
    resource = {"wall_seconds": time.perf_counter() - start,
                "process_working_set_end_bytes": current_process_working_set_bytes(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "future_labels_read_after_receipt": True,
                "p3_labels_read": "80 D-eval FIRST plus 6 D-eval blind repeats only"}
    write_json_once(OUT / "evaluation_resource_usage.json", resource)
    summary = {"status": "INCONCLUSIVE" if not learning.get("curves") else "DEVELOPMENT_SCREEN_COMPLETE",
               "evaluator_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "stage_a_seal_sha256": sha256_file(OUT / "stage_a_feature_seal.json"),
               "trajectory_receipt_sha256": sha256_file(receipt_path),
               "learning": learning, "p3_localization": localization,
               "mil_status": "NOT_RUN; no exact registered MIL comparison uses the new ROI/context representations, and a new spatial-head fit was outside this screen's minimum recurrence-only comparison.",
               "scientific_scope": "Exploratory development snapshot only; no confirmatory inference or D-conf claim."}
    write_json_once(OUT / "evaluation_summary.json", summary)
    return {"status": summary["status"], "summary": str(summary_path),
            "learning_curve_rows": len(learning["curves"]),
            "p3_point_hit": f"{localization['main_point_hit_count']}/{localization['main_point_count']}",
            "future_labels_read_after_receipt": True}


def command_report() -> None:
    from report_context import write_report
    report_path = write_report(ROOT, OUT)
    print(str(report_path))

def _float_or_none(value):
    if value in (None, "", "NA", "nan"):
        return None
    return float(value)


def _num(value):
    return "NA" if value is None else f"{value:.4f}"


def _pct(value):
    return "NA" if value is None else f"{100.0 * value:.1f}%"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run-learning", "evaluate", "report"])
    args = parser.parse_args()
    if args.command == "prepare":
        result = command_prepare()
    elif args.command == "run-learning":
        result = command_run_learning()
    elif args.command == "evaluate":
        result = command_evaluate()
    else:
        command_report()
        result = {"report": str(ROOT / "docs" / "research_preparation" / "AI_CONTEXTUAL_EVIDENCE_AND_LEARNING_SCREEN.md")}
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
