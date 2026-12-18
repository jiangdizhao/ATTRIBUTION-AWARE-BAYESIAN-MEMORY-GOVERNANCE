"""Create safe, row-free research aggregates for the M1-W3 public archive."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
from typing import Any


FORBIDDEN_KEYS = {"event_id", "group_id", "relative_path", "image_sha256",
                  "feature_sha256", "state_sha256", "seal_sha256",
                  "prediction_sha256", "group_seal_sha256", "source_path",
                  "validation_view", "group_start_index", "group_end_index"}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def strip_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: strip_fields(item) for key, item in value.items()
                if key not in FORBIDDEN_KEYS}
    if isinstance(value, list):
        return [strip_fields(item) for item in value]
    return value


def assert_safe(value: Any) -> None:
    def visit(item: Any):
        if isinstance(item, dict):
            if FORBIDDEN_KEYS.intersection(item):
                raise RuntimeError("Safe aggregate still contains a protected identity/hash key")
            for nested in item.values():
                visit(nested)
        elif isinstance(item, list):
            for nested in item:
                visit(nested)
        elif isinstance(item, str) and re.fullmatch(r"[0-9a-fA-F]{64}", item):
            raise RuntimeError("Safe aggregate contains a 64-character private digest")
    visit(value)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False) + "\n",
                    encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True)
    args = parser.parse_args()
    run_root, archive_dir = args.run_root.resolve(), args.archive_dir.resolve()
    offline = read_json(run_root / "offline_fpr_cap_results.local-only.json")
    write = read_json(run_root / "write_mechanism_summary.local-only.json")
    cache = read_json(run_root / "r2_cache_validation_summary.local-only.json")
    preflight = read_json(run_root / "replay_preflight.local-only.json")
    replay = read_json(run_root / "run_manifest.local-only.json")
    global_seal = read_json(run_root / "global_seal.local-only.json")

    safe_offline = strip_fields(offline)
    safe_offline["archive_data_policy"] = "aggregate only; no row labels, IDs, feature values, per-event receipts, or private hashes"
    # Chronological block numbers are retained; group ordinal boundaries are not.
    assert_safe(safe_offline)

    safe_write = strip_fields(write)
    safe_write["archive_data_policy"] = "aggregate only; C1 state hashes and row identities removed"
    assert_safe(safe_write)

    validation_summary = {
        "status": cache["status"],
        "method": cache["validation_method"],
        "cache_files_verified": cache["cache_files_verified"],
        "cache_bytes_verified": cache["cache_bytes_verified"],
        "checkpoint_snapshots_restored": cache["checkpoint_snapshots_restored"],
        "validation_elapsed_seconds": cache["elapsed_seconds"],
        "original_r2_validation_receipts_unchanged": cache["original_r2_validation_receipts_unchanged"],
        "labels_read": cache["label_fields_read"], "type_fields_read": cache["type_fields_read"],
        "backbone_loaded": cache["gpu_backbone_loaded"],
        "r2_identity_alignment": {
            "group_count": preflight["total_groups"],
            "view_count": preflight["total_views"],
            "query_count": preflight["total_queries"],
            "c64_complete_independent_five_view_groups": preflight["c64_eligible_full_five_view_groups_total"],
            "other_arm_prediction_scores_read_during_replay": 0,
        },
        "bcap_replay": {
            "status": replay["status"], "new_arm_count": len(replay["new_arms"]),
            "positive_candidate_cap": replay["K_positive"],
            "elapsed_wall_seconds": replay["elapsed_wall_seconds"],
            "gpu_synchronized_wall_seconds": replay["gpu_synchronized_wall_seconds"],
            "cpu_process_seconds": {
                product: read_json(run_root / product / "final_seal.local-only.json")["timing"]["cpu_process_seconds"]
                for product in ("porcelain_doll", "sim_card_set")},
            "feature_reencoding": replay["feature_reencoding"],
            "backbone_loaded": replay["backbone_loaded"],
            "mask_fields_decoded": replay["mask_fields_decoded"],
            "type_fields_decoded": replay["type_fields_decoded"],
            "future_binary_labels_decoded": global_seal["future_binary_labels_decoded"],
        },
    }
    assert_safe(validation_summary)
    write_json(archive_dir / "OFFLINE_FPR_CAP_RESULTS.json", safe_offline)
    write_json(archive_dir / "WRITE_MECHANISM_SUMMARY.json", safe_write)
    write_json(archive_dir / "CACHE_VALIDATION_SUMMARY.json", validation_summary)
    print(json.dumps({"status": "PASS", "files": [
        str(archive_dir / "OFFLINE_FPR_CAP_RESULTS.json"),
        str(archive_dir / "WRITE_MECHANISM_SUMMARY.json"),
        str(archive_dir / "CACHE_VALIDATION_SUMMARY.json")],
        "row_ids_or_private_hashes": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
