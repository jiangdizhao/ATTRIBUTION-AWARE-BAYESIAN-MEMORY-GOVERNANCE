"""Freeze the hash-checked white-list and encode only its normal views.

This task-specific bridge reads the M1-W4-R2 private qualification output,
the authorized R2 feature-cache identity hashes, and only the white-listed
training images. It writes private image/feature hashes and FP32 features to
the supplied local-only output directory. It never reads source JSON, test
truth, or protected image bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

PRODUCTS = ("porcelain_doll", "sim_card_set")
SAMPLE_PAT = re.compile(
    r"([a-zA-Z][a-zA-Z0-9_]*_[0-9]{4}_[A-Z][A-Z_]*[A-Z])_C([0-9])_"
)
FEATURE_SHAPE = (784, 4096)
EXPECTED_CHECKPOINT = "36e4deffbaef061a2576705b0c36f93621e2ae20bf6274694821b0b492551b51"
EXPECTED_HUB_TREE = "7dd1641727d0b7b0c58f803906d03da05b8660ba8b72da5b3c5705cb9a1b4b8c"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False,
                         allow_nan=False).encode("utf-8") + b"\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    return hashlib.sha256(payload).hexdigest()


def role_hashes(cache_manifest: dict[str, Any]) -> dict[str, set[str]]:
    if cache_manifest.get("schema") != "abmg.m1w2_r1.feature_cache.v1":
        raise ValueError("Unexpected authorized R2 feature cache schema")
    roles: dict[str, set[str]] = {"support": set(), "c64": set(), "test": set()}
    for item in cache_manifest.get("support_image_hashes", {}).values():
        digest = str(item.get("image_sha256", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Malformed Support image hash receipt")
        roles["support"].add(digest)
    for item in cache_manifest.get("c64_identity", []):
        digest = str(item.get("image_sha256", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Malformed C64 image hash receipt")
        roles["c64"].add(digest)
    for item in cache_manifest.get("test_identity", []):
        digest = str(item.get("image_sha256", "")).lower()
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Malformed authorized test image hash receipt")
        roles["test"].add(digest)
    return roles


def process_rss_bytes() -> int | None:
    try:
        import psutil  # Optional existing runtime dependency; never installed here.
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qualification-private", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--resume-after-whitelist-freeze", action="store_true")
    args = parser.parse_args()
    executable = str(Path(sys.executable).resolve()).replace("\\", "/").lower()
    if executable != "d:/anaconda3/envs/torch/python.exe":
        raise RuntimeError("DINOv2 extraction must run in D:\\anaconda3\\envs\\torch")
    prior_freeze: dict[str, Any] | None = None
    if args.output_root.exists():
        if not args.resume_after_whitelist_freeze:
            raise FileExistsError("Refusing to overwrite local-only feature output")
        freeze_path = args.output_root / "whitelist_freeze.local-only.json"
        if not freeze_path.is_file():
            raise RuntimeError("Resume requires the prior pre-score whitelist freeze receipt")
        prior_freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
        if prior_freeze.get("status") != "FROZEN_PRE_SCORE":
            raise RuntimeError("Resume requires a pre-score, not post-score, whitelist freeze")
        allowed_existing = {"LOCAL_ONLY.txt", "final_calibration_whitelist.local-only.json",
                            "SAFE_QUALIFICATION_SUMMARY.local-only.json", "whitelist_freeze.local-only.json"}
        existing_names = {p.name for p in args.output_root.iterdir()}
        if not existing_names.issubset(allowed_existing):
            raise RuntimeError("Refusing resume because other task outputs already exist")
    else:
        args.output_root.parent.mkdir(parents=True, exist_ok=True)
        args.output_root.mkdir(parents=True, exist_ok=False)
        (args.output_root / "LOCAL_ONLY.txt").write_text(
            "LOCAL_ONLY_DO_NOT_UPLOAD: white-list image identities and frozen features.\n",
            encoding="utf-8")

    qualification_bytes = args.qualification_private.read_bytes()
    qualification = json.loads(qualification_bytes.decode("utf-8"))
    if (qualification.get("schema") != "abmg.m1w4_r2.private_official_sample_key_qualification.v1"
            or qualification.get("privacy") != "local-only"
            or qualification.get("verdict") != "QUALIFIED_FOR_CALIBRATION"):
        raise RuntimeError("Frozen official-key qualification is not eligible for calibration")

    authorized_hashes: dict[str, set[str]] = {"support": set(), "c64": set(), "test": set()}
    cache_manifest_digests: dict[str, str] = {}
    for product in PRODUCTS:
        manifest_path = args.cache_root / product / "feature_cache" / "cache_manifest.local-only.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if manifest.get("product") != product:
            raise RuntimeError("R2 cache product namespace mismatch")
        cache_manifest_digests[product] = hashlib.sha256(manifest_bytes).hexdigest()
        for role, digests in role_hashes(manifest).items():
            authorized_hashes[role].update(digests)

    groups: list[dict[str, Any]] = []
    image_owner: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
    image_pre_hashes: dict[tuple[str, str, int], str] = {}
    all_counts: dict[str, int] = {}
    for product in PRODUCTS:
        product_record = qualification["products"][product]
        source_groups = [g for g in product_record["groups"] if g.get("eligible")]
        all_counts[product] = len(source_groups)
        seen_sample_keys: set[str] = set()
        for group in source_groups:
            sample_key = str(group["sample_key"])
            if sample_key in seen_sample_keys:
                raise RuntimeError("Duplicate official sample key in frozen white-list")
            seen_sample_keys.add(sample_key)
            relative_paths = [str(x).replace("\\", "/") for x in group["relative_paths"]]
            members: list[dict[str, Any]] = []
            for relative in relative_paths:
                pure = PurePosixPath(relative)
                if pure.is_absolute() or ".." in pure.parts or not pure.parts:
                    raise RuntimeError("White-list contains an unsafe relative image path")
                matches = list(SAMPLE_PAT.finditer(pure.name))
                if len(matches) != 1 or matches[0].group(1) != sample_key:
                    raise RuntimeError("Frozen white-list member disagrees with the official sample key")
                camera = int(matches[0].group(2))
                if camera not in range(1, 6):
                    raise RuntimeError("White-list camera token is outside C1-C5")
                image_path = (args.image_root / product / Path(*pure.parts)).resolve()
                if not image_path.is_relative_to(args.image_root.resolve()) or not image_path.is_file():
                    raise FileNotFoundError("A white-listed normal image is missing or outside the authorized root")
                members.append({"camera_id": camera, "relative_path": pure.as_posix(),
                                "image_path": str(image_path)})
            if len(members) != 5 or sorted(m["camera_id"] for m in members) != [1, 2, 3, 4, 5]:
                raise RuntimeError("Frozen white-list no longer maps to exactly C1-C5")
            members.sort(key=lambda m: m["camera_id"])
            group_row = {"product": product, "sample_key": sample_key,
                         "dataset_sample_identity_status": group["dataset_sample_identity_status"],
                         "physical_serial_identity_status": group["physical_serial_identity_status"],
                         "role_statuses": group["role_statuses"], "members": members,
                         "exclusion_reasons": []}
            if group_row["dataset_sample_identity_status"] != "DATASET_SAMPLE_IDENTITY_VERIFIED":
                raise RuntimeError("An eligible white-list group lacks verified dataset sample identity")
            groups.append(group_row)

    # Exact hashes are read only from final white-list images. Protected images
    # are never opened; their existing R2 receipts supply the comparison hashes.
    hash_started = time.perf_counter()
    for group in groups:
        for member in group["members"]:
            token = (group["product"], group["sample_key"], member["camera_id"])
            digest = sha256_file(Path(member["image_path"]))
            image_pre_hashes[token] = digest
            image_owner[digest].append(token)

    invalid_tokens: dict[tuple[str, str], set[str]] = defaultdict(set)
    for digest, owners in image_owner.items():
        if len(set(owners)) > 1:
            for product, sample_key, _ in owners:
                invalid_tokens[(product, sample_key)].add("DUPLICATE_IMAGE_WITHIN_OR_ACROSS_WHITELIST")
    all_protected = set().union(*authorized_hashes.values())
    for product, sample_key, camera in image_pre_hashes:
        if image_pre_hashes[(product, sample_key, camera)] in all_protected:
            invalid_tokens[(product, sample_key)].add("EXACT_HASH_MATCH_TO_AUTHORIZED_EXISTING_ROLE")

    for group in groups:
        key = (group["product"], group["sample_key"])
        group["exclusion_reasons"] = sorted(invalid_tokens.get(key, set()))
        for member in group["members"]:
            member["image_sha256"] = image_pre_hashes[(group["product"], group["sample_key"], member["camera_id"])]
    final_groups = [g for g in groups if not g["exclusion_reasons"]]
    final_counts = {p: sum(g["product"] == p for g in final_groups) for p in PRODUCTS}
    if any(n < 9 for n in final_counts.values()):
        qualification_failure = True
    else:
        qualification_failure = False

    whitelist_payload = {
        "schema": "abmg.m1w4_r2.private_final_calibration_whitelist.v1",
        "privacy": "local-only", "identity_rule": "Real-IAD official sample_key_pat, product-namespaced",
        "qualification_input_sha256": hashlib.sha256(qualification_bytes).hexdigest(),
        "groups": final_groups,
    }
    whitelist_digest = hashlib.sha256(canonical_bytes(whitelist_payload)).hexdigest()
    if prior_freeze is not None:
        prior_payload = json.loads((args.output_root / "final_calibration_whitelist.local-only.json").read_text(encoding="utf-8"))
        prior_digest = hashlib.sha256(canonical_bytes(prior_payload)).hexdigest()
        if (prior_digest != whitelist_digest
                or prior_freeze.get("final_private_whitelist_sha256") != whitelist_digest):
            raise RuntimeError("Recomputed final whitelist differs from the original frozen pre-score whitelist")
    else:
        write_json(args.output_root / "final_calibration_whitelist.local-only.json", whitelist_payload)
    safe_summary = {
        "schema": "abmg.m1w4_r2.safe_qualification_summary.v2",
        "status": "QUALIFIED_FOR_CALIBRATION" if not qualification_failure else "NOT_EVALUABLE",
        "identity_rule": "Real-IAD official sample_key_pat, product-namespaced",
        "physical_serial_identity": "INFERRED_NOT_INDEPENDENTLY_VERIFIED",
        "cross_role_pixel_duplicate_status": (
            "EXACT_HASH_CONFLICTS_FOUND_AND_EXCLUDED"
            if any("EXACT_HASH_MATCH_TO_AUTHORIZED_EXISTING_ROLE" in g["exclusion_reasons"] for g in groups)
            else "UNVERIFIED_RESEARCH_LIMITATION_NO_SPECIFIC_CONFLICT_FOUND"),
        "exact_hash_audit": {
            "white_list_image_count_checked": len(image_pre_hashes),
            "authorized_existing_role_hashes_compared": {k: len(v) for k, v in authorized_hashes.items()},
            "cross_role_or_known_role_hash_conflict_groups": sum(
                "EXACT_HASH_MATCH_TO_AUTHORIZED_EXISTING_ROLE" in g["exclusion_reasons"] for g in groups),
            "within_or_cross_whitelist_duplicate_groups": sum(
                "DUPLICATE_IMAGE_WITHIN_OR_ACROSS_WHITELIST" in g["exclusion_reasons"] for g in groups),
            "protected_image_bytes_opened": 0,
            "protected_images_rehashed": 0,
        },
        "products": {p: {
            "official_key_eligible_before_hash_audit": all_counts[p],
            "final_eligible_normal_sample_count": final_counts[p],
            "excluded_exact_hash_role_conflict_groups": sum(
                g["product"] == p and "EXACT_HASH_MATCH_TO_AUTHORIZED_EXISTING_ROLE" in g["exclusion_reasons"] for g in groups),
            "excluded_duplicate_groups": sum(
                g["product"] == p and "DUPLICATE_IMAGE_WITHIN_OR_ACROSS_WHITELIST" in g["exclusion_reasons"] for g in groups),
            "threshold_rank_k": int(np.ceil((final_counts[p] + 1) * 0.90)),
            "minimum_n9_support_met": final_counts[p] >= 9,
        } for p in PRODUCTS},
    }
    write_json(args.output_root / "SAFE_QUALIFICATION_SUMMARY.local-only.json", safe_summary)
    freeze_receipt = {
        "schema": "abmg.m1w4_r2.whitelist_freeze.v1", "status": "FROZEN_PRE_SCORE",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "qualification_input_sha256": hashlib.sha256(qualification_bytes).hexdigest(),
        "final_private_whitelist_sha256": whitelist_digest,
        "final_group_counts": final_counts,
        "exact_hash_audit_complete": True,
        "feature_or_calibration_score_accessed_before_freeze": False,
        "r2_cache_manifest_sha256": cache_manifest_digests,
        "input_rule": "all eligible official-key groups after exact-hash exclusions; no score-based sampling",
    }
    if prior_freeze is None:
        write_json(args.output_root / "whitelist_freeze.local-only.json", freeze_receipt)
    if qualification_failure:
        raise RuntimeError("At least one product failed the frozen minimum sample support after exact-hash exclusions")

    # Feature preparation begins only after the final whitelist has been frozen.
    repo_root = args.repo_root.resolve()
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts.research_abmg.m1w1 import native_runtime as native
    native.VENDOR = args.vendor_root.resolve()
    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one authorized CUDA GPU")
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 3090 Ti":
        raise RuntimeError("Unexpected GPU for the frozen R2 feature configuration")
    native.verify_pinned_vendor()
    model_artifacts = native.verify_model_artifacts()
    if (model_artifacts["checkpoint_sha256"] != EXPECTED_CHECKPOINT
            or model_artifacts["hub_source_tree_sha256"] != EXPECTED_HUB_TREE):
        raise RuntimeError("DINOv2 checkpoint or source tree differs from R2 frozen configuration")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    model_start = time.perf_counter()
    impl, _, _, backbone = native.load_legacy_modules(torch)
    torch.cuda.synchronize()
    model_seconds = time.perf_counter() - model_start
    torch.cuda.reset_peak_memory_stats(0)
    rss_before = process_rss_bytes()
    gpu_seconds = 0.0
    manifest_products: dict[str, Any] = {}
    run_status = "RUNNING"
    write_json(args.output_root / "feature_preparation_status.local-only.json", {
        "status": run_status, "whitelist_sha256": whitelist_digest,
        "model_artifacts": {"checkpoint_sha256": EXPECTED_CHECKPOINT,
                            "hub_source_tree_sha256": EXPECTED_HUB_TREE},
    })
    try:
        for product in PRODUCTS:
            product_groups = [g for g in final_groups if g["product"] == product]
            product_views = [m for g in product_groups for m in g["members"]]
            product_dir = args.output_root / product / "feature_cache"
            product_dir.mkdir(parents=True, exist_ok=False)
            feature_path = product_dir / "calibration_features.npy"
            features = np.lib.format.open_memmap(
                feature_path, mode="w+", dtype=np.float32,
                shape=(len(product_views), *FEATURE_SHAPE))
            rows: list[dict[str, Any]] = []
            for index, member in enumerate(product_views):
                started = time.perf_counter()
                encoded = native.encode_path(impl, backbone, member["image_path"], torch)
                elapsed = time.perf_counter() - started
                gpu_seconds += elapsed
                feature = encoded["features"][0].numpy()
                if feature.shape != FEATURE_SHAPE or feature.dtype != np.float32:
                    raise RuntimeError("Native DINOv2 output differs from the frozen FP32 feature contract")
                if encoded["image_sha256"] != member["image_sha256"]:
                    raise RuntimeError("Image changed between hash audit and feature extraction")
                features[index] = feature
                rows.append({"index": index, "sample_key": next(
                    g["sample_key"] for g in product_groups if member in g["members"]),
                    "camera_id": member["camera_id"], "relative_path": member["relative_path"],
                    "image_sha256": encoded["image_sha256"],
                    "feature_sha256": encoded["feature_sha256"],
                    "width": int(encoded["image"].size[0]), "height": int(encoded["image"].size[1]),
                    "encoding_wall_seconds": elapsed})
                if (index + 1) % 25 == 0:
                    features.flush()
            features.flush()
            del features
            manifest_products[product] = {
                "schema": "abmg.m1w4_r2.calibration_feature_cache.v1", "storage": "local-only",
                "product": product, "group_count": len(product_groups),
                "view_count": len(product_views), "feature_shape": list(FEATURE_SHAPE),
                "feature_dtype": "float32", "backbone_output_dtype": "float32",
                "features_file": {"name": feature_path.name, "bytes": feature_path.stat().st_size,
                                  "sha256": sha256_file(feature_path)},
                "identity": rows,
            }
            write_json(product_dir / "cache_manifest.local-only.json", manifest_products[product])
            print(json.dumps({"product": product, "group_count": len(product_groups),
                              "view_count": len(product_views), "features_sha256": manifest_products[product]["features_file"]["sha256"]}))
        torch.cuda.synchronize()
        run_status = "FEATURES_SEALED"
    except Exception as exc:
        run_status = "INTERRUPTED"
        write_json(args.output_root / "feature_preparation_status.local-only.json", {
            "status": run_status, "exception_type": type(exc).__name__,
            "exception": str(exc), "whitelist_sha256": whitelist_digest,
            "partial_products": list(manifest_products), "partial_cache_preserved": True,
        })
        raise
    rss_after = process_rss_bytes()
    feature_receipt = {
        "schema": "abmg.m1w4_r2.feature_preparation_receipt.v1", "status": run_status,
        "environment": {"python": sys.executable, "torch": torch.__version__,
                         "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)},
        "model": {"checkpoint_sha256": EXPECTED_CHECKPOINT,
                  "hub_source_tree_sha256": EXPECTED_HUB_TREE,
                  "precision": str(next(backbone.model.parameters()).dtype),
                  "layers": [5, 11, 17, 23], "input_size": 448,
                  "center_crop": 392, "grid": [28, 28], "feature_channels": 4096,
                  "feature_dtype": "float32"},
        "whitelist_sha256": whitelist_digest,
        "product_features": {p: {"group_count": manifest_products[p]["group_count"],
                                  "view_count": manifest_products[p]["view_count"],
                                  "feature_bytes": manifest_products[p]["features_file"]["bytes"],
                                  "features_sha256": manifest_products[p]["features_file"]["sha256"]}
                             for p in PRODUCTS},
        "exact_image_hash_audit_seconds": time.perf_counter() - hash_started,
        "model_load_seconds": model_seconds, "feature_encoding_seconds": gpu_seconds,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
        "process_rss_before_encoding_bytes": rss_before,
        "process_rss_after_encoding_bytes": rss_after,
        "protected_image_bytes_opened": 0, "test_truth_accessed": False,
    }
    write_json(args.output_root / "feature_preparation_receipt.local-only.json", feature_receipt)
    write_json(args.output_root / "feature_preparation_status.local-only.json", {
        "status": run_status, "whitelist_sha256": whitelist_digest,
        "receipt_sha256": sha256_file(args.output_root / "feature_preparation_receipt.local-only.json"),
    })
    print(json.dumps({"status": run_status, "feature_encoding_seconds": gpu_seconds,
                      "gpu_peak_allocated_bytes": feature_receipt["gpu_peak_allocated_bytes"],
                      "protected_image_bytes_opened": 0, "test_truth_accessed": False}, indent=2))


if __name__ == "__main__":
    main()
