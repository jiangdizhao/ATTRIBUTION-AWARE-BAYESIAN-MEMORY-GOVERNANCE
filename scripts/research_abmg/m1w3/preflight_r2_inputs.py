"""Read-only R2 identity/cache preflight; does not decode feedback labels."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.research_abmg.m1w2_r1 import run_m1w2_r1 as r2
from scripts.research_abmg.m1w3.replay_bcap import (
    canonical_sha256, read_group_seals, read_json, read_query_schedule,
)


PRODUCTS = ("porcelain_doll", "sim_card_set")
ARRAYS = {
    "base_maps.npy": ((None, 784), np.dtype("float32")),
    "top32_features.npy": ((None, 32, 4096), np.dtype("float32")),
    "top32_patch_ids.npy": ((None, 32), np.dtype("uint16")),
    "top32_d_n.npy": ((None, 32), np.dtype("float32")),
    "c1_deltas.npy": ((None, 4, 32), np.dtype("float32")),
    "base_outside_top32_max.npy": ((None,), np.dtype("float32")),
    "base_outside_top32_patch.npy": ((None,), np.dtype("uint16")),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    r2_root, run_root = args.r2_root.resolve(), args.run_root.resolve()
    validation = read_json(run_root / "r2_cache_validation_summary.local-only.json")
    global_seal = read_json(r2_root / "global_seal.local-only.json")
    run_manifest = read_json(r2_root / "run_manifest.local-only.json")
    if validation.get("status") != "PASS" or global_seal.get("status") != "SEALED_COMPLETE" or run_manifest.get("status") != "SEALED_COMPLETE":
        raise RuntimeError("R2 cache/global seal preconditions failed")
    products: dict[str, Any] = {}
    total_views = total_groups = total_queries = total_full_c64_groups = 0
    for product in PRODUCTS:
        source = r2_root / product
        final = read_json(source / "final_seal.local-only.json")
        feature_manifest = read_json(source / "feature_cache" / "cache_manifest.local-only.json")
        derived_manifest = read_json(source / "feature_cache" / "derived_cache_manifest.local-only.json")
        seals = read_group_seals(source / "group_seals.jsonl")
        identities = feature_manifest["test_identity"]
        expected_groups = int(final["group_count"])
        expected_views = int(final["view_count"])
        if final.get("status") != "SEALED_COMPLETE" or final.get("type_fields_read") != 0:
            raise RuntimeError(f"R2 {product} product seal is invalid")
        if len(seals) != expected_groups or len(identities) != expected_views or expected_views != expected_groups * 5:
            raise RuntimeError(f"R2 {product} sealed group/view counts disagree")
        for fname, key in (("sealed_predictions.jsonl", "prediction_sha256"),
                           ("group_seals.jsonl", "group_seal_sha256"),
                           ("feedback_updates.local-only.jsonl", "feedback_sha256"),
                           ("query_disclosures.local-only.jsonl", "query_disclosure_sha256"),
                           ("feature_cache/cache_manifest.local-only.json", "feature_cache_manifest_sha256"),
                           ("feature_cache/derived_cache_manifest.local-only.json", "derived_cache_manifest_sha256")):
            if sha256_file(source / fname) != final.get(key):
                raise RuntimeError(f"R2 {product} file differs from its final seal: {fname}")
        final_payload = {k: v for k, v in final.items() if k != "seal_sha256"}
        if canonical_sha256(final_payload) != final.get("seal_sha256"):
            raise RuntimeError(f"R2 {product} final seal digest mismatch")
        for index, seal in enumerate(seals):
            seal_payload = {k: v for k, v in seal.items() if k != "group_seal_sha256"}
            if (int(seal["group_index"]) != index or int(seal["view_count"]) != 5 or
                    canonical_sha256(seal_payload) != seal.get("group_seal_sha256")):
                raise RuntimeError(f"R2 {product} group seal check failed at group {index}")
            views = identities[index * 5:(index + 1) * 5]
            if ([int(x["camera_id"]) for x in views] != [1, 2, 3, 4, 5] or
                    any(str(x["group_id"]) != str(seal["group_id"]) for x in views)):
                raise RuntimeError(f"R2 {product} cache rows do not match group/camera identity order")
        schedule = read_query_schedule(source / "feedback_updates.local-only.jsonl", product)
        if len(schedule) != int(final["query_count"]):
            raise RuntimeError(f"R2 {product} query count does not match feedback schedule")
        by_event = {str(x["event_id"]): x for x in identities}
        for index, item in schedule.items():
            view = by_event.get(item["event_id"])
            if (view is None or str(view["group_id"]) != str(seals[index]["group_id"]) or
                    int(view["index"]) // 5 != index or
                    item["position"] != index * 5 + int(view["camera_id"]) - 1):
                raise RuntimeError(f"R2 {product} Binary query identity/order join failed")
            item["group_id"] = str(view["group_id"])
            item["camera_id"] = int(view["camera_id"])
        cache_dir = source / "feature_cache"
        array_shapes = {}
        for filename, (shape_template, dtype) in ARRAYS.items():
            array = np.load(cache_dir / filename, mmap_mode="r")
            expected_shape = (expected_views, *shape_template[1:])
            if array.shape != expected_shape or array.dtype != dtype:
                raise RuntimeError(f"R2 {product} C0 array schema mismatch: {filename}")
            array_shapes[filename] = {"shape": list(array.shape), "dtype": str(array.dtype)}
            del array
        c64 = feature_manifest["c64_identity"]
        c64_groups: dict[str, list[int]] = {}
        for view in c64:
            camera = re.search(r"_C([1-5])_", str(view["relative_path"]))
            if camera is None:
                raise RuntimeError("Registered C64 identity has no valid camera token")
            c64_groups.setdefault(str(view["group_id"]), []).append(int(camera.group(1)))
        eligible_c64 = sum(1 for cameras in c64_groups.values()
                           if sorted(cameras) == [1, 2, 3, 4, 5])
        total_full_c64_groups += eligible_c64
        products[product] = {
            "status": "PASS", "group_count": expected_groups,
            "view_count": expected_views, "query_count": len(schedule),
            "test_cache_identity_order": "PASS",
            "query_event_identity_order": "PASS",
            "group_prediction_seal_hashes": "PASS",
            "r2_product_file_hashes": "PASS",
            "c0_array_schemas": array_shapes,
            "c64_view_count": len(c64),
            "c64_distinct_group_count": len(c64_groups),
            "c64_eligible_full_five_view_groups": eligible_c64,
        }
        total_views += expected_views
        total_groups += expected_groups
        total_queries += len(schedule)
    result = {
        "schema": "abmg.m1w3.r2_preflight.v1", "storage": "local-only",
        "status": "PASS", "products": products,
        "total_groups": total_groups, "total_views": total_views,
        "total_queries": total_queries,
        "c64_eligible_full_five_view_groups_total": total_full_c64_groups,
        "labels_decoded": 0, "mask_fields_decoded": 0, "type_fields_decoded": 0,
        "other_arm_prediction_scores_decoded": 0,
        "backbone_loaded": False, "feature_reencoding": 0,
    }
    path = run_root / "replay_preflight.local-only.json"
    path.write_text(json.dumps(result, sort_keys=True, ensure_ascii=False,
                               separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "products"},
                     ensure_ascii=False, indent=2))
    for product, row in products.items():
        print(product, {k: v for k, v in row.items() if k != "c0_array_schemas"})


if __name__ == "__main__":
    main()
