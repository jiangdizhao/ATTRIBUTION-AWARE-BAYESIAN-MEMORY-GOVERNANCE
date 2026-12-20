"""Score only the four sealed P/D synthetic images with the frozen DINOv2 readout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import feedback_core as core
import features
from r1_controlled_fixture import CONTRACT_SHA256, DEFAULT_RUN, _sha

ROOT = Path(__file__).resolve().parents[3]


def _write_once(path: Path, value: dict[str, Any]) -> str:
    payload = core.stable_json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to replace controlled response artifact: {path}")
        return core.sha256_file(path)
    return core.write_once(path, payload)


def _relation_components(tokens: np.ndarray, valid: np.ndarray, point: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    target, context, details = core.region_masks(point, valid)
    if not details["valid"]:
        raise ValueError(f"controlled Point region invalid: {details}")
    r = core.unit(tokens[target.reshape(-1)].mean(axis=0))
    c = core.unit(tokens[context.reshape(-1)].mean(axis=0))
    z = np.asarray(r.astype(np.float64) - c.astype(np.float64), dtype=np.float64)
    return r, c, z, details


def run(run_dir: Path = DEFAULT_RUN, *, source_run: Path,
        device: str = "cuda:0") -> dict[str, Any]:
    run_dir, source_run = run_dir.resolve(), source_run.resolve()
    contract = ROOT / "docs/research_preparation/p1a_ii_feedback_r1/A_II_0_R1_IMPLEMENTATION_CONTRACT.md"
    if _sha(contract) != CONTRACT_SHA256:
        raise RuntimeError("frozen R1 contract changed")
    input_seal_path = run_dir / "controlled_input_seal.json"
    manifest_path = run_dir / "controlled_manifest.json"
    validation_path = run_dir / "controlled_input_validation.json"
    seal = core.read_json(input_seal_path)
    if (seal.get("contract_sha256") != CONTRACT_SHA256
            or seal.get("score_or_weight_read") is not False
            or seal.get("image_count") != 4 or seal.get("pair_count") != 2):
        raise RuntimeError("controlled visual input seal does not authorize scoring")
    if core.sha256_file(manifest_path) != seal["controlled_manifest_sha256"]:
        raise RuntimeError("controlled image manifest changed after seal")
    if core.sha256_file(validation_path) != seal["input_validation_sha256"]:
        raise RuntimeError("controlled visual input checks changed after seal")
    validation = core.read_json(validation_path)
    if not validation.get("all_checks_passed"):
        raise RuntimeError("controlled input validation did not pass")
    manifest = core.read_json(manifest_path)
    if manifest.get("contract_sha256") != CONTRACT_SHA256 or len(manifest.get("images", [])) != 2:
        raise RuntimeError("controlled manifest schema/cardinality mismatch")
    state, pointer = core.load_current_state(run_dir)
    r0_pointer_path = source_run / "model_states" / "current_state.json"
    r0_pointer = core.read_json(r0_pointer_path)
    if state.digest() != r0_pointer.get("state_digest"):
        raise RuntimeError("R1 reconstructed state differs from the preserved R0 persistent state")

    extractor = features.FrozenDinoExtractor(device=device)
    feature_rows: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    try:
        identity = extractor.identity
        for pair in manifest["images"]:
            local_components = {}
            for tag in ("P", "D"):
                key = f"{tag}_image_sha256"
                image_path = run_dir / "controlled_images" / f"{pair['background']}_{tag}.png"
                if _sha(image_path) != pair[key]:
                    raise RuntimeError(f"controlled image SHA mismatch: {image_path.name}")
                saved_input = np.load(run_dir / "canonical_inputs" / f"{pair['background']}_{tag}.npy",
                                      allow_pickle=False)
                if _sha(run_dir / "canonical_inputs" / f"{pair['background']}_{tag}.npy") != pair[f"{tag}_input_sha256"]:
                    raise RuntimeError("sealed canonical input SHA mismatch")
                with Image.open(image_path) as image:
                    tokens, meta = extractor.extract(image)
                with Image.open(image_path) as image:
                    tensor, _ = features.preprocess_image(image)
                if not np.array_equal(tensor, saved_input):
                    raise RuntimeError("DINO extractor input differs from the sealed canonical tensor")
                valid = np.asarray(meta["valid_patch_mask_grid"], dtype=bool).reshape(32, 32)
                geometry = core.canonical_geometry(448, 448)
                point = core.point_record(223, 223, geometry)
                r, c, z, detail = _relation_components(tokens, valid, point)
                local_components[tag] = {"r": r, "c": c, "z": z,
                                         "valid_mask": valid, "tokens": tokens,
                                         "details": detail, "token_norm_error": meta["token_norm_max_error"]}
                bundle = run_dir / "controlled_features" / f"{pair['background']}_{tag}.npz"
                row = features.save_feature_bundle(bundle, f"{pair['background']}_{tag}",
                                                   pair[key], tokens, valid, identity)
                feature_rows.append(row)
            w = state.weights()
            a_p = float(w @ local_components["P"]["z"])
            a_d = float(w @ local_components["D"]["z"])
            delta = a_d - a_p
            eps = 1e-8
            score_rows.append({
                "background": pair["background"], "seed": pair["seed"],
                "a_preserved": a_p, "a_disrupted": a_d, "delta_a_disrupted_minus_preserved": delta,
                "delta_sign_with_1e_8_zero_tolerance": "positive" if delta > eps else "negative" if delta < -eps else "zero",
                "r_norm_difference": float(np.linalg.norm(local_components["D"]["r"] - local_components["P"]["r"])),
                "c_norm_difference": float(np.linalg.norm(local_components["D"]["c"] - local_components["P"]["c"])),
                "z_norm_difference": float(np.linalg.norm(local_components["D"]["z"] - local_components["P"]["z"])),
                "feature_token_norm_max_error": max(float(local_components[t]["token_norm_error"]) for t in ("P", "D")),
                "target_patch_count": local_components["P"]["details"]["target_patch_count"],
                "context_patch_count": local_components["P"]["details"]["context_patch_count"],
            })
    finally:
        extractor.close()
    feature_manifest = {"schema": "a_ii_0_r1.controlled_feature_manifest.v1",
                        "contract_sha256": CONTRACT_SHA256, "feature_identity": identity,
                        "items": feature_rows}
    feature_manifest_path = run_dir / "controlled_feature_manifest.json"
    feature_manifest_sha = _write_once(feature_manifest_path, feature_manifest)
    response = {
        "schema": "a_ii_0_r1.controlled_visual_response.v1", "contract_sha256": CONTRACT_SHA256,
        "controlled_input_seal_sha256": _sha(input_seal_path),
        "controlled_manifest_sha256": _sha(manifest_path),
        "controlled_feature_manifest_sha256": feature_manifest_sha,
        "model_state_digest": state.digest(), "model_state_file_sha256": pointer["state_sha256"],
        "r0_persistent_state_digest_match": state.digest() == r0_pointer["state_digest"],
        "feature_identity": identity, "pair_count": len(score_rows), "images_scored": len(feature_rows),
        "scores": score_rows,
        "interpretation": "two fixed diagnostic synthetic controls; no statistical or real-data generalization claim",
    }
    response_path = run_dir / "controlled_visual_response.json"
    response_sha = _write_once(response_path, response)
    response_seal = {"schema": "a_ii_0_r1.controlled_response_seal.v1",
                     "response_sha256": response_sha,
                     "controlled_input_seal_sha256": _sha(input_seal_path),
                     "labels_read": False, "new_images_scored": 4}
    _write_once(run_dir / "controlled_visual_response_seal.json", response_seal)
    return response


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--source-run", type=Path, required=True,
                        help="path to the preserved local R0 synthetic-only run")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(run(args.run_dir, source_run=args.source_run,
                         device=args.device), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
