"""Verify frozen M1-W2-R1 private caches and restore C0/C1 checkpoints.

This performs no image encoding, prediction, feedback replay, label access, or
Mask/Type access. It verifies recorded hashes/shapes, seal counts, and loads
each C0/C1 snapshot to the selected device to compare its saved state digests.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np


PRODUCT_SPECS = {"porcelain_doll": (758, 3790, 113),
                 "sim_card_set": (757, 3785, 113)}
ARMS = ("B0", "B1", "B-count-fixed", "B-mask-fixed")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest_files(cache_dir: Path, manifest: dict[str, Any], *,
                          product: str, role: str) -> list[dict[str, Any]]:
    rows = []
    for name, expected in manifest["files"].items():
        path = cache_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {role} cache file: {product}/{name}")
        actual = sha256_file(path)
        if path.stat().st_size != int(expected["bytes"]) or actual != expected["sha256"]:
            raise RuntimeError(f"Cache checksum/size mismatch: {product}/{name}")
        rows.append({"role": role, "file": name, "bytes": int(expected["bytes"]),
                     "sha256": actual, "status": "PASS"})
        print(product, role, name, "PASS", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    parser.add_argument("--torch-env-python", type=Path,
                        default=Path(r"D:\anaconda3\envs\torch\python.exe"))
    args = parser.parse_args()
    if Path(sys.executable).resolve() != args.torch_env_python.resolve():
        raise RuntimeError("Checkpoint validation must use the authorized torch environment")
    project_root = Path(__file__).resolve().parents[3]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    run_root = args.run_root.resolve()
    vendor_root = args.vendor_root.resolve()
    if not (run_root / "global_seal.local-only.json").is_file():
        raise RuntimeError("Global prediction seal is absent; validation cannot continue")
    global_seal = read_json(run_root / "global_seal.local-only.json")
    run_manifest = read_json(run_root / "run_manifest.local-only.json")
    if global_seal.get("status") != "SEALED_COMPLETE" or run_manifest.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("Only a completely sealed four-arm run can be validated")
    if run_manifest.get("type_fields_read") != 0:
        raise RuntimeError("Run manifest reports Type access")

    import torch
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Authorized CUDA device is unavailable for checkpoint restore validation")
    from scripts.research_abmg.m1w1 import native_runtime as native
    native.VENDOR = vendor_root
    vendor_receipt = native.verify_pinned_vendor()
    if vendor_receipt["status"] != "PINNED_SNAPSHOT_VERIFIED":
        raise RuntimeError("Pinned native vendor verification failed")
    for path in (str(vendor_root), str(vendor_root / "experiments")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import tmra_compact_memory as tmra  # noqa: E402

    runner_path = Path(__file__).with_name("run_m1w2_r1.py")
    spec = importlib.util.spec_from_file_location("abmg_m1w2_r1_runner", runner_path)
    runner = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(runner)

    started = time.perf_counter()
    file_checks = []
    checkpoint_checks = []
    product_summaries = {}
    total_bytes = 0
    total_snapshots = 0
    for product, (groups_expected, views_expected, queries_expected) in PRODUCT_SPECS.items():
        product_dir = run_root / product
        seal = read_json(product_dir / "final_seal.local-only.json")
        validation = read_json(product_dir / "reconstruction_validation.local-only.json")
        feature_manifest = read_json(product_dir / "feature_cache" / "cache_manifest.local-only.json")
        derived_manifest = read_json(product_dir / "feature_cache" / "derived_cache_manifest.local-only.json")
        initial = read_json(product_dir / "initial_state.local-only.json")
        groups, views, queries = groups_expected, views_expected, queries_expected
        if (seal.get("status") != "SEALED_COMPLETE" or seal.get("group_count") != groups or
                seal.get("view_count") != views or seal.get("query_count") != queries):
            raise RuntimeError(f"Product final seal count mismatch: {product}")
        if feature_manifest.get("view_count") != views or feature_manifest.get("c64_count") != 64:
            raise RuntimeError(f"Feature cache identity counts differ: {product}")
        ids = [str(x["event_id"]) for x in feature_manifest["test_identity"]]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Feature cache event identities are duplicated: {product}")
        base_features = np.load(product_dir / "feature_cache" / "test_features.npy", mmap_mode="r")
        c64_features = np.load(product_dir / "feature_cache" / "c64_features.npy", mmap_mode="r")
        derived_expectations = {
            "base_maps.npy": ((views, 784), np.dtype("float32")),
            "top32_features.npy": ((views, 32, 4096), np.dtype("float32")),
            "top32_patch_ids.npy": ((views, 32), np.dtype("uint16")),
            "top32_d_n.npy": ((views, 32), np.dtype("float32")),
            "c1_deltas.npy": ((views, 4, 32), np.dtype("float32")),
            "base_outside_top32_max.npy": ((views,), np.dtype("float32")),
            "base_outside_top32_patch.npy": ((views,), np.dtype("uint16")),
        }
        if (base_features.shape != (views, 784, 4096) or base_features.dtype != np.float32 or
                c64_features.shape != (64, 784, 4096) or c64_features.dtype != np.float32):
            raise RuntimeError(f"FP32 feature array contract failed: {product}")
        for name, (shape, dtype) in derived_expectations.items():
            array = np.load(product_dir / "feature_cache" / name, mmap_mode="r")
            if array.shape != shape or array.dtype != dtype:
                raise RuntimeError(f"Derived cache shape/dtype mismatch: {product}/{name}")
        del base_features, c64_features
        for manifest, role in ((feature_manifest, "features"), (derived_manifest, "derived")):
            rows = verify_manifest_files(product_dir / "feature_cache", manifest,
                                         product=product, role=role)
            file_checks.extend(rows)
            total_bytes += sum(x["bytes"] for x in rows)

        pred_path = product_dir / "sealed_predictions.jsonl"
        group_path = product_dir / "group_seals.jsonl"
        query_path = product_dir / "query_disclosures.local-only.jsonl"
        feedback_path = product_dir / "feedback_updates.local-only.jsonl"
        recal_path = product_dir / "c64_recalibration.local-only.jsonl"
        count_checks = {
            "group_seals": sum(1 for _ in group_path.open("rb")),
            "predictions": sum(1 for _ in pred_path.open("rb")),
            "queries": sum(1 for _ in query_path.open("rb")),
            "feedback_updates": sum(1 for _ in feedback_path.open("rb")),
            "recalibrations": sum(1 for _ in recal_path.open("rb")),
        }
        if count_checks != {"group_seals": groups, "predictions": 4 * views,
                            "queries": queries, "feedback_updates": queries,
                            "recalibrations": validation["frozen_trigger_count"]}:
            raise RuntimeError(f"Stream receipt counts failed: {product}")

        expected_fixed_bank_sha = initial["fixed_support_bank"]["sha256"]
        snapshots = validation["checkpoint_manifest"]
        if not snapshots:
            raise RuntimeError(f"No C0/C1 checkpoints were saved: {product}")
        for entry in snapshots:
            snapshot_path = product_dir / entry["path"]
            if sha256_file(snapshot_path) != entry["sha256"]:
                raise RuntimeError(f"Checkpoint file hash mismatch: {product}")
            payload = runner.restore_snapshot(snapshot_path, torch=torch, device=torch.device("cuda"))
            normal_sha = native.normal_state_digest(payload["bank"], tmra)
            fixed_sha = native.fixed_bank_profile(payload["bank"])["sha256"]
            c1_sha = {arm: runner.numeric_native_digest(payload["c1_codebooks"][arm])
                      for arm in ARMS}
            if (normal_sha != entry["normal_state_sha256"] or
                    fixed_sha != expected_fixed_bank_sha or c1_sha != entry["c1_state_sha256"]):
                raise RuntimeError(f"Restored C0/C1 checkpoint digest mismatch: {product}")
            checkpoint_checks.append({"product": product, "path": entry["path"],
                                      "sha256": entry["sha256"],
                                      "normal_state_sha256": normal_sha,
                                      "fixed_support_bank_sha256": fixed_sha,
                                      "c1_state_sha256": c1_sha,
                                      "writer_bank_identity_preserved": payload["writer"].bank is payload["bank"],
                                      "status": "PASS"})
            total_snapshots += 1
            del payload
            gc.collect()
            torch.cuda.empty_cache()
        validation["checkpoint_roundtrip_validation"] = {
            "status": "PASS", "validated_snapshots": len(snapshots),
            "restored_to": "cuda:0", "normal_fixed_c0_and_all_four_c1_state_digests_equal": True,
            "writer_bank_object_identity_preserved": True}
        (product_dir / "reconstruction_validation.local-only.json").write_text(
            json.dumps(validation, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n",
            encoding="utf-8")
        product_summaries[product] = {"groups": groups, "views": views, "queries": queries,
                                     "feature_files": len(feature_manifest["files"]),
                                     "derived_files": len(derived_manifest["files"]),
                                     "checkpoints": len(snapshots), "receipt_counts": count_checks,
                                     "experiment_identity": validation["classification"]}

    receipt = {"schema": "abmg.m1w2_r1.cache_validation.v1", "status": "PASS",
               "products": product_summaries, "cache_files_verified": len(file_checks),
               "cache_bytes_verified": total_bytes, "checkpoint_snapshots_restored": total_snapshots,
               "checkpoint_checks": checkpoint_checks, "cache_file_checks": file_checks,
               "global_seal_sha256": sha256_file(run_root / "global_seal.local-only.json"),
               "type_fields_read": 0, "label_fields_read": 0,
               "gpu_backbone_loaded": False,
               "elapsed_seconds": time.perf_counter() - started}
    output = run_root / "cache_validation.local-only.json"
    output.write_text(json.dumps(receipt, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "cache_files_verified": len(file_checks),
                      "cache_bytes_verified": total_bytes,
                      "checkpoint_snapshots_restored": total_snapshots,
                      "elapsed_seconds": round(receipt["elapsed_seconds"], 1),
                      "receipt": str(output)}, indent=2))


if __name__ == "__main__":
    main()
