"""Run the committed R2 validator against a no-write hard-link input view."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


PRODUCTS = ("porcelain_doll", "sim_card_set")
TOP_FILES = ("global_seal.local-only.json", "run_manifest.local-only.json")
PRODUCT_FILES = (
    "final_seal.local-only.json", "reconstruction_validation.local-only.json",
    "initial_state.local-only.json", "sealed_predictions.jsonl", "group_seals.jsonl",
    "query_disclosures.local-only.jsonl", "feedback_updates.local-only.jsonl",
    "c64_recalibration.local-only.jsonl",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hardlink_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    os.link(source, target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2-root", type=Path, required=True)
    parser.add_argument("--mirror-root", type=Path, required=True)
    parser.add_argument("--vendor-root", type=Path, required=True)
    args = parser.parse_args()
    r2_root = args.r2_root.resolve()
    mirror_root = args.mirror_root.resolve()
    vendor_root = args.vendor_root.resolve()
    if mirror_root.exists():
        raise FileExistsError("Refusing to overwrite a prior validation mirror")
    mirror_root.mkdir(parents=True, exist_ok=False)

    protected = [r2_root / name for name in TOP_FILES]
    protected.append(r2_root / "cache_validation.local-only.json")
    for product in PRODUCTS:
        protected.append(r2_root / product / "reconstruction_validation.local-only.json")
    before = {str(path): sha256_file(path) for path in protected}

    for name in TOP_FILES:
        hardlink_file(r2_root / name, mirror_root / name)
    for product in PRODUCTS:
        source_dir = r2_root / product
        target_dir = mirror_root / product
        target_dir.mkdir(parents=True, exist_ok=False)
        for name in PRODUCT_FILES:
            source = source_dir / name
            target = target_dir / name
            if name == "reconstruction_validation.local-only.json":
                target.write_bytes(source.read_bytes())
            else:
                hardlink_file(source, target)
        for dirname in ("feature_cache", "checkpoints"):
            src = source_dir / dirname
            dst = target_dir / dirname
            dst.mkdir()
            for item in src.iterdir():
                if item.is_file():
                    hardlink_file(item, dst / item.name)

    validator = (Path(__file__).resolve().parents[1] / "m1w2_r1" /
                 "validate_m1w2_r1_cache.py")
    subprocess.run([
        sys.executable, str(validator), "--run-root", str(mirror_root),
        "--vendor-root", str(vendor_root), "--torch-env-python", sys.executable,
    ], check=True)
    after = {str(path): sha256_file(path) for path in protected}
    if before != after:
        raise RuntimeError("The original sealed R2 receipts changed during validation")

    validated = json.loads((mirror_root / "cache_validation.local-only.json").read_text(
        encoding="utf-8"))
    if validated.get("status") != "PASS":
        raise RuntimeError("Committed R2 cache validator did not PASS")
    summary = {
        "schema": "abmg.m1w3.r2_cache_validation.v1",
        "status": "PASS",
        "validation_method": "committed M1-W2 validator on isolated hard-link view",
        "cache_files_verified": int(validated["cache_files_verified"]),
        "cache_bytes_verified": int(validated["cache_bytes_verified"]),
        "checkpoint_snapshots_restored": int(validated["checkpoint_snapshots_restored"]),
        "elapsed_seconds": float(validated["elapsed_seconds"]),
        "label_fields_read": int(validated["label_fields_read"]),
        "type_fields_read": int(validated["type_fields_read"]),
        "gpu_backbone_loaded": bool(validated["gpu_backbone_loaded"]),
        "original_r2_validation_receipts_unchanged": True,
        "validation_view": str(mirror_root),
    }
    output = mirror_root.parent / "r2_cache_validation_summary.local-only.json"
    output.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True,
                                  separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "validation_view"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
