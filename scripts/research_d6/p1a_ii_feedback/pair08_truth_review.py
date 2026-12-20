"""Pre-score pair-08 truth review evidence builder; never loads predictions or model state."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

import feedback_core as core
import features
from synthetic_fixture import build_fixture

ROOT = Path(__file__).resolve().parents[3]
R0_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback/run_20261218_01"
R1_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01"
ALLOWED_R0_FILES = {
    "synthetic_input_manifest.json", "synthetic_truth_local.json", "run_configuration.json",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite sealed review input: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _draw_canonical_review(tensor: np.ndarray, point: dict[str, Any], target: np.ndarray,
                           label: str, out: Path) -> None:
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    rgb = np.clip((tensor * std + mean).transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    image = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(image)
    rows, cols = np.where(target)
    if not len(rows):
        raise ValueError("pair-08 target region is empty")
    box = (int(cols.min() * 14), int(rows.min() * 14),
           int((cols.max() + 1) * 14 - 1), int((rows.max() + 1) * 14 - 1))
    draw.rectangle(box, outline=(255, 30, 30), width=2)
    x = float(point["canonical_x"])
    y = float(point["canonical_y"])
    draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=(255, 255, 0), width=2)
    draw.text((7, 7), label, fill=(255, 0, 255), stroke_width=2, stroke_fill=(255, 255, 255))
    out.parent.mkdir(parents=True, exist_ok=True)
    image.save(out, format="PNG", optimize=False)


def build_review_evidence(old_run: Path, new_run: Path) -> dict[str, Any]:
    # Explicitly constrain the reads: no prediction files, seals or model state are opened here.
    for name in ALLOWED_R0_FILES:
        if not (old_run / name).is_file():
            raise FileNotFoundError(old_run / name)
    manifest_path = old_run / "synthetic_input_manifest.json"
    truth_path = old_run / "synthetic_truth_local.json"
    run_cfg_path = old_run / "run_configuration.json"
    manifest = core.read_json(manifest_path)
    truth = core.read_json(truth_path)
    run_cfg = core.read_json(run_cfg_path)
    pairs = [row for row in manifest["pairs"] if row["pair_id"] == "pair-08"]
    if len(pairs) != 1:
        raise ValueError("pair-08 is not unique in the R0 manifest")
    pair = pairs[0]

    # Rebuild only the deterministic synthetic fixture in memory to verify the raw source definitions.
    items, generated_pairs, generated_truth = build_fixture(int(manifest["seed"]))
    generated_pair = next(row for row in generated_pairs if row.pair_id == "pair-08")
    if (generated_pair.left_item_id, generated_pair.right_item_id, generated_pair.comparison) != (
            pair["left_item_id"], pair["right_item_id"], truth["comparisons"]["pair-08"]):
        raise ValueError("R0 generated display mapping does not match the frozen run records")
    if generated_truth["comparisons"]["pair-08"] != truth["comparisons"]["pair-08"]:
        raise ValueError("R0 generated comparison differs from the local truth record")

    item_rows = {row["item_id"]: row for row in manifest["items"]}
    review_dir = new_run / "pair08_review"
    sides: list[dict[str, Any]] = []
    for side in ("left", "right"):
        item_id = pair[f"{side}_item_id"]
        row = item_rows[item_id]
        src = old_run / "synthetic_images" / f"{item_id}.png"
        image = Image.open(src).convert("RGB")
        source_sha = sha(src)
        generated = items[item_id]
        generated_buffer = __import__("io").BytesIO()
        generated.image.save(generated_buffer, format="PNG", optimize=False)
        if hashlib.sha256(generated_buffer.getvalue()).hexdigest() != source_sha:
            raise ValueError(f"regenerated synthetic source differs for {item_id}")
        if source_sha != row["image_sha256"]:
            raise ValueError(f"manifest image identity differs for {item_id}")
        tensor, metadata = features.preprocess_image(image)
        geometry = core.canonical_geometry(int(row["width"]), int(row["height"]))
        point = core.point_record(int(row["point_x_px"]), int(row["point_y_px"]), geometry)
        target, context, region_info = core.region_masks(point, metadata["valid_patch_mask_grid"])
        if not region_info.get("valid") or not target.any() or not context.any():
            raise ValueError(f"pair-08 side {side} has an invalid target/context mapping")
        name = f"canonical_{side}_{item_id}.png"
        path = review_dir / name
        _draw_canonical_review(tensor, point, target, f"synthetic {side}", path)
        tensor_path = review_dir / f"canonical_tensor_{item_id}.npy"
        if not tensor_path.exists():
            np.save(tensor_path, tensor, allow_pickle=False)
        sides.append({
            "display_side": side, "synthetic_item_id": item_id,
            "object_group_id": pair[f"{side}_object_group_id"],
            "image_sha256": source_sha, "source_size": [image.width, image.height],
            "cue": generated.cue, "generator_strength_parameter": generated.disruption_strength,
            "reference_texture_visible_record": row["reference_texture_visible"],
            "point_patch_row_col": [point["patch_row"], point["patch_col"]],
            "point_patch_valid": point["patch_valid"],
            "target_window_row_col": np.argwhere(target).min(axis=0).tolist(),
            "target_patch_count": int(target.sum()), "context_patch_count": int(context.sum()),
            "target_context_overlap": int((target & context).sum()),
            "canonical_tensor_shape": list(tensor.shape),
            "canonical_tensor_sha256": sha(tensor_path),
            "canonical_visual_sha256": sha(path),
        })

    as_run_feature_sha = run_cfg.get("source_sha256", {}).get("features.py")
    current_feature_sha = sha(Path(features.__file__))
    evidence = {
        "schema": "a_ii_0_r1.pair08_pre_prediction_evidence.v1",
        "pair_id": "pair-08", "presentation_order": pair["presentation_order"],
        "study_role": pair["study_role"], "displayed_comparison": truth["comparisons"]["pair-08"],
        "displayed_order": [pair["left_item_id"], pair["right_item_id"]],
        "source_definition_order_from_fixture": ["syn-015", "syn-016", "right_stronger"],
        "seed": manifest["seed"], "manifest_sha256": sha(manifest_path),
        "truth_file_sha256": sha(truth_path), "fixture_code_sha256": sha(Path(__file__).with_name("synthetic_fixture.py")),
        "features_as_run_sha256": as_run_feature_sha,
        "features_current_sha256": current_feature_sha,
        "features_source_identity_match": as_run_feature_sha == current_feature_sha,
        "sides": sides,
        "prediction_or_scorer_state_accessed": False,
        "visual_verdict": "AWAITING_REVIEWER_SEAL",
    }
    write_once(review_dir / "pair08_pre_prediction_evidence.json", evidence)
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-run-dir", type=Path, default=R0_RUN)
    parser.add_argument("--new-run-dir", type=Path, default=R1_RUN)
    args = parser.parse_args()
    old_run, new_run = args.old_run_dir.resolve(), args.new_run_dir.resolve()
    if new_run == old_run or old_run in new_run.parents:
        raise ValueError("R1 output must be separate from and not nested under the R0 run")
    result = build_review_evidence(old_run, new_run)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
