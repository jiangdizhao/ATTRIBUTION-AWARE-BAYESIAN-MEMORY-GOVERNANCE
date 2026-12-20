"""Versioned, exactly four-image P/D control and pre-score input seal."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

import feedback_core as core
import features

CONTRACT_SHA256 = "b9a84ba59d91025d996658e98771ca0396fbfa9f99de8fd7ea11a3d096581e3a"
RUN_ID = "run_20261220_01"
ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback_r1" / RUN_ID
SIZE = 448
POINT = (223, 223)
MASK_BBOX = (214, 214, 234, 234)
MASK_CENTER = (224.0, 224.0)
MASK_RADIUS = 10.0
BACKGROUND_SEEDS = {"background_a": 4101, "background_b": 4102}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_once(path: Path, payload: bytes) -> None:
    if path.exists():
        if _sha(path) != hashlib.sha256(payload).hexdigest():
            raise FileExistsError(f"refusing to overwrite frozen R1 input: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def _json_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"


def intervention_mask() -> np.ndarray:
    y, x = np.mgrid[:SIZE, :SIZE]
    # Pixel centers ensure the realized support is exactly the contracted half-open bbox.
    xc, yc = x + 0.5, y + 0.5
    mask = (((xc - MASK_CENTER[0]) / MASK_RADIUS) ** 2
            + ((yc - MASK_CENTER[1]) / MASK_RADIUS) ** 2) < 1.0
    expected = np.zeros((SIZE, SIZE), dtype=bool)
    x0, y0, x1, y1 = MASK_BBOX
    expected[y0:y1, x0:x1] = True
    if np.any(mask & ~expected) or not mask.any():
        raise AssertionError("central intervention mask escaped its frozen bbox")
    return mask


def make_pair(background_id: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    base = np.empty((SIZE, SIZE, 3), dtype=np.float64)
    base[:] = np.array([206.0, 205.0, 201.0], dtype=np.float64)
    noise = rng.normal(0.0, 2.0, size=base.shape)
    stripe = np.zeros_like(base)
    for y in range(8, SIZE, 18):
        stripe[y:min(SIZE, y + 3), :, :] = np.array([115.0, 119.0, 119.0]) - base[y:y + 1, :1, :]
        if y + 3 < SIZE:
            stripe[y + 3:y + 4, :, :] = np.array([232.0, 231.0, 226.0]) - base[y:y + 1, :1, :]
    mask = intervention_mask()
    preserved = base + noise + stripe
    disrupted = base + noise + stripe
    disrupted[mask] = (base + noise)[mask]
    p = np.clip(np.rint(preserved), 0, 255).astype(np.uint8)
    d = np.clip(np.rint(disrupted), 0, 255).astype(np.uint8)
    # The same outer trace is drawn after the central intervention on both versions.
    bbox = (188, 211, 260, 237)
    for arr in (p, d):
        im = Image.fromarray(arr, "RGB")
        ImageDraw.Draw(im).ellipse(bbox, outline=(90, 91, 90), width=1)
        arr[:] = np.asarray(im, dtype=np.uint8)
    return p, d, mask


def _gray(image: np.ndarray) -> np.ndarray:
    x = np.asarray(image, dtype=np.float64)
    return 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]


def central_texture_energy(image: np.ndarray, mask: np.ndarray) -> float:
    gray = _gray(image)
    inside = mask[:-1, :] & mask[1:, :]
    diffs = np.abs(gray[1:, :] - gray[:-1, :])[inside]
    return float(np.mean(diffs)) if diffs.size else 0.0


def flank_visible(image: np.ndarray, y0: int, y1: int) -> bool:
    gray = _gray(image)
    vertical = np.abs(gray[y0 + 1:y1, 220:229] - gray[y0:y1 - 1, 220:229])
    return int(np.sum(vertical > 25.0)) >= 2


def _png_bytes(array: np.ndarray) -> bytes:
    from io import BytesIO
    buff = BytesIO()
    Image.fromarray(array, "RGB").save(buff, format="PNG", optimize=False)
    return buff.getvalue()


def prepare_inputs(run_dir: Path = DEFAULT_RUN) -> dict[str, Any]:
    contract_path = ROOT / "docs/research_preparation/p1a_ii_feedback_r1/A_II_0_R1_IMPLEMENTATION_CONTRACT.md"
    if _sha(contract_path) != CONTRACT_SHA256:
        raise RuntimeError("R1 contract hash changed after freeze")
    rel = run_dir.resolve().relative_to(ROOT.resolve()).as_posix()
    if __import__("subprocess").run(["git", "check-ignore", "--quiet", rel], cwd=ROOT).returncode:
        raise RuntimeError("R1 outputs must remain under Git-ignore")
    if (run_dir / "controlled_input_seal.json").exists():
        return core.read_json(run_dir / "controlled_input_seal.json")
    image_dir = run_dir / "controlled_images"
    input_dir = run_dir / "canonical_inputs"
    mask = intervention_mask()
    rows: list[dict[str, Any]] = []
    validations: dict[str, Any] = {}
    for background_id, seed in BACKGROUND_SEEDS.items():
        p, d, mask2 = make_pair(background_id, seed)
        if not np.array_equal(mask, mask2):
            raise AssertionError("P/D mask mismatch")
        p_name, d_name = f"{background_id}_P.png", f"{background_id}_D.png"
        p_path, d_path = image_dir / p_name, image_dir / d_name
        _write_once(p_path, _png_bytes(p))
        _write_once(d_path, _png_bytes(d))
        # Reload the actual saved bytes, so all acceptance checks bind to frozen files.
        p_saved = np.asarray(Image.open(p_path).convert("RGB"), dtype=np.uint8)
        d_saved = np.asarray(Image.open(d_path).convert("RGB"), dtype=np.uint8)
        outside_equal = bool(np.array_equal(p_saved[~mask], d_saved[~mask]))
        if not outside_equal:
            raise AssertionError(f"pixels outside the intervention differ for {background_id}")
        energy_p = central_texture_energy(p_saved, mask)
        energy_d = central_texture_energy(d_saved, mask)
        energy_gap = energy_p - energy_d
        if energy_gap < 5.0:
            raise AssertionError(f"central texture energy gap is below contract for {background_id}")
        flank_top = flank_visible(p_saved, 170, 196) and flank_visible(d_saved, 170, 196)
        flank_bottom = flank_visible(p_saved, 252, 278) and flank_visible(d_saved, 252, 278)
        if not flank_top or not flank_bottom:
            raise AssertionError(f"reference flanks are not visible for {background_id}")

        tensor_p, meta_p = features.preprocess_image(Image.fromarray(p_saved, "RGB"))
        tensor_d, meta_d = features.preprocess_image(Image.fromarray(d_saved, "RGB"))
        mean_input_gap = float(np.mean(np.abs(tensor_p[:, mask] - tensor_d[:, mask])))
        if mean_input_gap < 0.02:
            raise AssertionError(f"preprocessed input difference is below contract for {background_id}")
        geom = core.canonical_geometry(SIZE, SIZE)
        point = core.point_record(*POINT, geom)
        r_p, c_p, info_p = core.region_masks(point, meta_p["valid_patch_mask_grid"])
        r_d, c_d, info_d = core.region_masks(point, meta_d["valid_patch_mask_grid"])
        if not info_p["valid"] or not info_d["valid"] or not np.array_equal(r_p, r_d):
            raise AssertionError(f"target region invalid or different for {background_id}")
        mask_grid = np.zeros((32, 32), dtype=bool)
        x0, y0, x1, y1 = MASK_BBOX
        # Patch cells with nonzero changed pixels; require each to lie in the actual R.
        for row in range(32):
            for col in range(32):
                yy0, yy1 = row * 14, (row + 1) * 14
                xx0, xx1 = col * 14, (col + 1) * 14
                if np.any(mask[yy0:yy1, xx0:xx1]):
                    mask_grid[row, col] = True
        if np.any(mask_grid & ~r_p):
            raise AssertionError(f"intervention mask not fully covered by R for {background_id}")
        # Exact normalized E2-A1 tensors are local-only and are never learner labels.
        for tag, tensor in (("P", tensor_p), ("D", tensor_d)):
            path = input_dir / f"{background_id}_{tag}.npy"
            payload = __import__("io").BytesIO()
            np.save(payload, tensor, allow_pickle=False)
            _write_once(path, payload.getvalue())
        row = {
            "background": background_id, "seed": seed,
            "P_image_sha256": _sha(p_path), "D_image_sha256": _sha(d_path),
            "P_input_sha256": _sha(input_dir / f"{background_id}_P.npy"),
            "D_input_sha256": _sha(input_dir / f"{background_id}_D.npy"),
            "size": [SIZE, SIZE], "point_pixel": list(POINT),
            "mask_bbox_half_open": list(MASK_BBOX),
            "target_origin_row_col": list(info_p["target_origin"]),
            "target_patch_count": info_p["target_patch_count"],
            "context_patch_count": info_p["context_patch_count"],
        }
        rows.append(row)
        validations[background_id] = {
            "outside_mask_pixels_exactly_equal": outside_equal,
            "central_energy_P": energy_p, "central_energy_D": energy_d,
            "central_energy_gap_P_minus_D": energy_gap,
            "central_energy_gap_meets_5": energy_gap >= 5.0,
            "canonical_input_mean_abs_gap": mean_input_gap,
            "canonical_input_gap_meets_0_02": mean_input_gap >= 0.02,
            "intervention_mask_inside_actual_R": bool(np.all(~mask_grid | r_p)),
            "point_patch_valid": point["patch_valid"],
            "target_context_overlap": int(np.sum(r_p & c_p)),
            "top_reference_visible_both": flank_top,
            "bottom_reference_visible_both": flank_bottom,
            "P_preprocess_shape": list(tensor_p.shape),
            "D_preprocess_shape": list(tensor_d.shape),
        }
    # One manifest row represents one matched background pair, hence two rows
    # describe the four images. Keep that distinction explicit in the check.
    if len(rows) != 2 or len({row["P_image_sha256"] for row in rows} | {row["D_image_sha256"] for row in rows}) != 4:
        raise AssertionError("R1 must contain exactly four distinct generated images")
    manifest = {
        "schema": "a_ii_0_r1.controlled_manifest.v1", "contract_sha256": CONTRACT_SHA256,
        "run_id": RUN_ID, "comparison_count": 2, "images": rows,
        "roles": "P and D are diagnostic controls only; neither supplies learner feedback",
    }
    validation = {
        "schema": "a_ii_0_r1.controlled_input_validation.v1", "contract_sha256": CONTRACT_SHA256,
        "all_checks_passed": True, "checks": validations,
    }
    manifest_path = run_dir / "controlled_manifest.json"
    validation_path = run_dir / "controlled_input_validation.json"
    _write_once(manifest_path, _json_bytes(manifest))
    _write_once(validation_path, _json_bytes(validation))
    seal = {
        "schema": "a_ii_0_r1.controlled_input_seal.v1", "contract_sha256": CONTRACT_SHA256,
        "run_id": RUN_ID, "controlled_manifest_sha256": _sha(manifest_path),
        "input_validation_sha256": _sha(validation_path),
        "image_count": 4, "pair_count": 2, "score_or_weight_read": False,
        "sealed_before_visual_response_scoring": True,
    }
    _write_once(run_dir / "controlled_input_seal.json", _json_bytes(seal))
    return seal


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    print(json.dumps(prepare_inputs(args.run_dir.resolve()), ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
