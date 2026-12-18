from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

import feedback_core as core
import features
import synthetic_fixture as fixture
from annotator import launch_app, load_visible_fixture

ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = ROOT / "docs" / "research_preparation" / "p1a_ii_feedback" / "A_II_0_IMPLEMENTATION_CONTRACT.md"
CONTRACT_SHA256 = "0f99c9abdb80b6ea8a6067d63af137fdc6765a203a85f59269092b7771aed592"
DEFAULT_GUI_RUN = ROOT / "outputs" / "research_d6" / "p1a_ii_feedback" / "interactive_demo_20261218_01"
DEFAULT_ACCEPTANCE_RUN = ROOT / "outputs" / "research_d6" / "p1a_ii_feedback" / "run_20261218_01"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_path(value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _require_ignored(path: Path) -> None:
    relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
    result = subprocess.run(["git", "check-ignore", "--quiet", relative], cwd=ROOT, check=False)
    if result.returncode != 0:
        raise RuntimeError("synthetic outputs must remain under an ignored path; refusing to write")


def _write_once_or_compare(path: Path, value: Any) -> str:
    payload = core.stable_json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"write-once output differs: {path.name}")
        return core.sha256_file(path)
    return core.write_once(path, payload)


def _check_contract() -> None:
    if core.sha256_file(CONTRACT_PATH) != CONTRACT_SHA256:
        raise RuntimeError("frozen implementation contract hash differs; stop before evaluation")


def _load_cached_features(run_dir: Path, item_ids: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    manifest = core.read_json(run_dir / "feature_manifest.json")
    rows = {row["item_id"]: row for row in manifest["items"]}
    if set(rows) != set(item_ids):
        raise ValueError("synthetic feature manifest does not cover the frozen item set")
    tokens: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    for item_id in item_ids:
        row = rows[item_id]
        path = run_dir / "features" / f"{item_id}.npz"
        if core.sha256_file(path) != row["feature_sha256"]:
            raise ValueError(f"synthetic feature SHA mismatch for {item_id}")
        with np.load(path, allow_pickle=False) as data:
            tokens[item_id] = np.asarray(data["tokens"], dtype=np.float32)
            masks[item_id] = np.asarray(data["valid_mask"], dtype=bool)
        if tokens[item_id].shape != (1024, 1024) or masks[item_id].shape != (32, 32):
            raise ValueError("cached synthetic DINO feature shape mismatch")
    return tokens, masks


def prepare(run_dir: Path, *, extract_features: bool = True) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    _check_contract()
    _require_ignored(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    fixture.save_fixture(run_dir)
    items, _pairs = load_visible_fixture(run_dir / "synthetic_input_manifest.json")
    item_ids = sorted(items)
    feature_dir = run_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "feature_manifest.json"
    identity_path = run_dir / "feature_identity.json"
    if manifest_path.exists():
        identity = core.read_json(identity_path)
        tokens, masks = _load_cached_features(run_dir, item_ids)
        return identity, tokens, masks
    if not extract_features:
        raise RuntimeError("feature extraction is needed for this run; deterministic adapter is tests-only")
    extractor = features.FrozenDinoExtractor(device="cuda:0")
    feature_identity = extractor.identity
    rows = []
    try:
        for item_id in item_ids:
            item = items[item_id]
            token_array, meta = extractor.extract(item.image)
            bundle_path = feature_dir / f"{item_id}.npz"
            record = features.save_feature_bundle(
                bundle_path, item_id, item.image_sha256, token_array,
                meta["valid_patch_mask_grid"], feature_identity,
            )
            rows.append(record)
    finally:
        extractor.close()
    manifest_value = {
        "schema": "a_ii_0.synthetic_feature_manifest.v1",
        "feature_identity": feature_identity, "contract_sha256": CONTRACT_SHA256,
        "items": rows, "created_utc": _utc_now(),
    }
    _write_once_or_compare(identity_path, feature_identity)
    _write_once_or_compare(manifest_path, manifest_value)
    run_configuration = {
        "schema": "a_ii_0.run_configuration.v1", "mode": "synthetic_only",
        "contract_sha256": CONTRACT_SHA256, "seed": fixture.SEED,
        "synthetic_item_count": len(item_ids), "synthetic_pair_count": 8,
        "single_labels_used_by_scorer": False, "held_out_labels_used_by_scorer": False,
        "model_backbone_trainable": False, "lambda": 1.0, "intercept": False,
        "feature_identity": feature_identity, "feature_manifest_sha256": core.sha256_file(manifest_path),
        "source_sha256": {
            "feedback_core.py": core.sha256_file(Path(__file__).with_name("feedback_core.py")),
            "features.py": core.sha256_file(Path(__file__).with_name("features.py")),
            "synthetic_fixture.py": core.sha256_file(Path(__file__).with_name("synthetic_fixture.py")),
            "annotator.py": core.sha256_file(Path(__file__).with_name("annotator.py")),
            "demo.py": core.sha256_file(Path(__file__).resolve()),
        },
        "created_utc": _utc_now(),
    }
    _write_once_or_compare(run_dir / "run_configuration.json", run_configuration)
    pointer = core.load_current_state(run_dir)[1]
    tokens, masks = _load_cached_features(run_dir, item_ids)
    return feature_identity, tokens, masks


def _manifest_items(run_dir: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    value = core.read_json(run_dir / "synthetic_input_manifest.json")
    return {row["item_id"]: row for row in value["items"]}, list(value["pairs"])


def _relation(item_id: str, item_row: dict[str, Any], tokens: dict[str, np.ndarray],
              masks: dict[str, np.ndarray]) -> tuple[np.ndarray | None, dict[str, Any]]:
    geometry = core.canonical_geometry(int(item_row["width"]), int(item_row["height"]))
    point = core.point_record(int(item_row["point_x_px"]), int(item_row["point_y_px"]), geometry)
    return core.relation_from_tokens(tokens[item_id], point, masks[item_id])


def _pair_input(pair: dict[str, Any], items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    left, right = items[pair["left_item_id"]], items[pair["right_item_id"]]
    left_geometry = core.canonical_geometry(int(left["width"]), int(left["height"]))
    right_geometry = core.canonical_geometry(int(right["width"]), int(right["height"]))
    left_point = core.point_record(int(left["point_x_px"]), int(left["point_y_px"]), left_geometry)
    right_point = core.point_record(int(right["point_x_px"]), int(right["point_y_px"]), right_geometry)
    return {
        "schema": "a_ii_0.pair_input.v1", "pair_id": pair["pair_id"], "revision": 0,
        "presentation_order": int(pair["presentation_order"]), "presentation_kind": "FIRST",
        "left_item_id": left["item_id"], "right_item_id": right["item_id"],
        "left_object_group_id": left["object_group_id"], "right_object_group_id": right["object_group_id"],
        "left_image_sha256": left["image_sha256"], "right_image_sha256": right["image_sha256"],
        "left_source_width": int(left["width"]), "left_source_height": int(left["height"]),
        "right_source_width": int(right["width"]), "right_source_height": int(right["height"]),
        "left_point_xy_px": [int(left["point_x_px"]), int(left["point_y_px"])],
        "right_point_xy_px": [int(right["point_x_px"]), int(right["point_y_px"])],
        "left_point": left_point, "right_point": right_point,
        "left_reference_texture_visible": left["reference_texture_visible"],
        "right_reference_texture_visible": right["reference_texture_visible"],
        "cue_id": core.CUE_ID, "elapsed_seconds_before_seal": 0.0,
    }


def _seal_for_pair(run_dir: Path, pair: dict[str, Any], item_rows: dict[str, dict[str, Any]],
                   tokens: dict[str, np.ndarray], masks: dict[str, np.ndarray]) -> dict[str, Any]:
    pair_input = _pair_input(pair, item_rows)
    zl, left_info = _relation(pair["left_item_id"], item_rows[pair["left_item_id"]], tokens, masks)
    zr, right_info = _relation(pair["right_item_id"], item_rows[pair["right_item_id"]], tokens, masks)
    return core.seal_prediction(run_dir, pair_input, zl, zr,
                                bool(left_info["valid"]), bool(right_info["valid"]))


def summarize_existing(run_dir: Path) -> dict[str, Any]:
    """Aggregate already sealed synthetic outputs without rerunning feature or learner steps."""
    seal_path = run_dir / "stage_a_heldout_seal.json"
    evaluation_path = run_dir / "synthetic_evaluation.json"
    reload_path = run_dir / "fresh_process_reload.json"
    if not all(path.is_file() for path in (seal_path, evaluation_path, reload_path)):
        raise RuntimeError("existing run is incomplete; refusing to replay or infer missing outputs")
    feature_identity = core.read_json(run_dir / "feature_identity.json")
    manifest = core.read_json(run_dir / "synthetic_input_manifest.json")
    truth = core.read_json(run_dir / "synthetic_truth_local.json")
    pair01 = next(row for row in manifest["pairs"] if row["pair_id"] == "pair-01")
    conflict_receipt = core.read_json(run_dir / "feedback" / "pair-01_r00.json")
    conflict = {
        "pair_id": "pair-01", "comparison": conflict_receipt["comparison"],
        "q": conflict_receipt["q"],
        "left_single_state": truth["single_states"][pair01["left_item_id"]],
        "right_single_state": truth["single_states"][pair01["right_item_id"]],
        "labels_opposed_to_comparison": (
            truth["single_states"][pair01["left_item_id"]] == "absent_assessable"
            and truth["single_states"][pair01["right_item_id"]] == "present"
            and conflict_receipt["comparison"] == "left_stronger"
            and conflict_receipt["q"] == 1
        ),
    }
    receipts = [core.read_json(path) for path in sorted((run_dir / "feedback").glob("*.json"))]
    active = [row for row in receipts if row["accepted"]]
    skips = [row for row in receipts if not row["accepted"]]
    evaluation = core.read_json(evaluation_path)
    model, _pointer = core.load_current_state(run_dir)
    summary = {
        "schema": "a_ii_0.synthetic_acceptance_summary.v1",
        "status": "synthetic_only_completed", "contract_sha256": CONTRACT_SHA256,
        "feature_identity": feature_identity, "synthetic_images": len(manifest["items"]),
        "pair_events": len(manifest["pairs"]), "development_feedback_candidates": 6,
        "valid_feedback_count": len(active), "q_plus": sum(row["q"] == 1 for row in active),
        "q_minus": sum(row["q"] == -1 for row in active), "q_zero": sum(row["q"] == 0 for row in active),
        "skipped_feedback_count": len(skips), "skip_reasons": [row["skip_reason"] for row in skips],
        "conflict_check": conflict, "accepted_event_ids": [row["pair_id"] for row in active],
        "held_out_pair_count": len(evaluation["outcomes"]),
        "held_out_ordering_accuracy": evaluation["ordering_accuracy"],
        "model_state_event_count": len(model.event_ids),
        "fresh_process_reload": core.read_json(reload_path),
        "stage_a_seal_sha256": core.sha256_file(seal_path),
        "created_utc": _utc_now(),
        "interpretation_limit": "synthetic software-path evidence only; not real visual validity or transfer evidence",
    }
    _write_once_or_compare(run_dir / "acceptance_summary.json", summary)
    return summary


def run_acceptance(run_dir: Path) -> dict[str, Any]:
    feature_identity, tokens, masks = prepare(run_dir)
    item_rows, pair_rows = _manifest_items(run_dir)
    if len(pair_rows) != 8 or len(item_rows) != 16:
        raise RuntimeError("frozen synthetic fixture cardinality changed")
    existing_summary = run_dir / "acceptance_summary.json"
    if existing_summary.exists():
        return core.read_json(existing_summary)
    if (run_dir / "stage_a_heldout_seal.json").exists():
        return summarize_existing(run_dir)
    pair_rows.sort(key=lambda row: int(row["presentation_order"]))
    dev = [row for row in pair_rows if row["study_role"] == "development"]
    held = [row for row in pair_rows if row["study_role"] == "held_out"]
    model, _ = core.load_current_state(run_dir)
    if model.event_ids:
        raise RuntimeError("acceptance run already consumed feedback; choose a new ignored output directory")
    feedback_receipts = []
    conflict = None
    for pair in dev:
        pair_input = _pair_input(pair, item_rows)
        zl, left_info = _relation(pair["left_item_id"], item_rows[pair["left_item_id"]], tokens, masks)
        zr, right_info = _relation(pair["right_item_id"], item_rows[pair["right_item_id"]], tokens, masks)
        seal = core.seal_prediction(run_dir, pair_input, zl, zr,
                                    bool(left_info["valid"]), bool(right_info["valid"]))
        # The answer source is intentionally opened only after this event's write-once Stage A seal exists.
        seal_path = run_dir / "predictions" / f"{pair['pair_id']}_r00.json"
        if not seal_path.is_file() or core.sha256_file(seal_path) == "":
            raise RuntimeError("prediction seal missing before synthetic feedback reveal")
        if any(key in seal for key in ("comparison", "q", "single_state")):
            raise RuntimeError("prediction seal leaked feedback or single state")
        truth = core.read_json(run_dir / "synthetic_truth_local.json")
        comparison = truth["comparisons"][pair["pair_id"]]
        receipt, pointer = core.save_feedback(
            run_dir, pair_input, comparison, "high",
            "固定的合成示例比较；此原话未进入属性学习器。",
        )
        feedback_receipts.append(receipt)
        if pair["pair_id"] == "pair-01":
            states = truth["single_states"]
            conflict = {
                "pair_id": "pair-01", "comparison": comparison, "q": receipt["q"],
                "left_single_state": states[pair["left_item_id"]],
                "right_single_state": states[pair["right_item_id"]],
                "labels_opposed_to_comparison": (
                    states[pair["left_item_id"]] == "absent_assessable"
                    and states[pair["right_item_id"]] == "present"
                    and comparison == "left_stronger" and receipt["q"] == 1
                ),
            }
    # All held-out predictions are sealed after the complete development feedback prefix; no truth is read here.
    model, state_pointer = core.load_current_state(run_dir)
    heldout_rows = []
    for pair in held:
        seal = _seal_for_pair(run_dir, pair, item_rows, tokens, masks)
        heldout_rows.append({
            "pair_id": pair["pair_id"], "event_index": pair["presentation_order"],
            "a_left": seal["a_left"], "a_right": seal["a_right"],
            "delta": seal["predicted_delta_left_minus_right"],
            "prediction_seal_sha256": core.sha256_file(run_dir / "predictions" / f"{pair['pair_id']}_r00.json"),
        })
    prediction_payload = core.stable_json_bytes({
        "schema": "a_ii_0.heldout_predictions.v1", "state_digest": state_pointer["state_digest"],
        "predictions": heldout_rows,
    })
    prediction_path = run_dir / "stage_a_heldout_predictions.json"
    if not prediction_path.exists():
        core.write_once(prediction_path, prediction_payload)
    elif prediction_path.read_bytes() != prediction_payload:
        raise FileExistsError("held-out Stage A predictions are sealed and cannot be overwritten")
    seal_value = {
        "schema": "a_ii_0.stage_a_seal.v1", "prediction_file": prediction_path.name,
        "prediction_sha256": core.sha256_file(prediction_path),
        "held_out_pair_count": len(heldout_rows), "state_digest": state_pointer["state_digest"],
        "truth_read_before_seal": False,
    }
    _write_once_or_compare(run_dir / "stage_a_heldout_seal.json", seal_value)
    reload_cmd = [sys.executable, str(Path(__file__).resolve()), "--verify-reload", "--run-dir", str(run_dir)]
    subprocess.run(reload_cmd, check=True)
    eval_cmd = [sys.executable, str(Path(__file__).resolve()), "--evaluate", "--run-dir", str(run_dir)]
    subprocess.run(eval_cmd, check=True)
    eval_result = core.read_json(run_dir / "synthetic_evaluation.json")
    active = [row for row in feedback_receipts if row["accepted"]]
    skips = [row for row in feedback_receipts if not row["accepted"]]
    summary = {
        "schema": "a_ii_0.synthetic_acceptance_summary.v1",
        "status": "synthetic_only_completed", "contract_sha256": CONTRACT_SHA256,
        "feature_identity": feature_identity, "synthetic_images": len(item_rows),
        "pair_events": len(pair_rows), "development_feedback_candidates": len(dev),
        "valid_feedback_count": len(active), "q_plus": sum(row["q"] == 1 for row in active),
        "q_minus": sum(row["q"] == -1 for row in active), "q_zero": sum(row["q"] == 0 for row in active),
        "skipped_feedback_count": len(skips), "skip_reasons": [row["skip_reason"] for row in skips],
        "conflict_check": conflict, "accepted_event_ids": [row["pair_id"] for row in active],
        "held_out_pair_count": len(held), "held_out_ordering_accuracy": eval_result["ordering_accuracy"],
        "model_state_event_count": core.load_current_state(run_dir)[0].event_ids.__len__(),
        "fresh_process_reload": core.read_json(run_dir / "fresh_process_reload.json"),
        "stage_a_seal_sha256": core.sha256_file(run_dir / "stage_a_heldout_seal.json"),
        "created_utc": _utc_now(),
        "interpretation_limit": "synthetic software-path evidence only; not real visual validity or transfer evidence",
    }
    _write_once_or_compare(existing_summary, summary)
    return summary


def verify_reload(run_dir: Path) -> dict[str, Any]:
    seal_path = run_dir / "stage_a_heldout_seal.json"
    seal = core.read_json(seal_path)
    pred_path = run_dir / seal["prediction_file"]
    if core.sha256_file(pred_path) != seal["prediction_sha256"]:
        raise RuntimeError("Stage A prediction seal SHA mismatch before fresh-process read")
    pred = core.read_json(pred_path)
    scores = []
    model, pointer = core.load_current_state(run_dir)
    for row in pred["predictions"]:
        path = run_dir / "predictions" / f"{row['pair_id']}_r00.json"
        fresh = core.fresh_score(run_dir, path)
        if not np.allclose(
            [fresh["a_left"], fresh["a_right"], fresh["delta"]],
            [row["a_left"], row["a_right"], row["delta"]], atol=1e-10, rtol=0.0,
        ):
            raise RuntimeError("fresh-process prediction differs from sealed Stage A score")
        scores.append({"pair_id": row["pair_id"], "max_abs_difference": float(max(
            abs(fresh["a_left"] - row["a_left"]), abs(fresh["a_right"] - row["a_right"]),
            abs(fresh["delta"] - row["delta"]),
        ))})
    record = {
        "schema": "a_ii_0.fresh_process_reload.v1", "fresh_process": True,
        "state_digest": model.digest(), "current_state_digest": pointer["state_digest"],
        "prediction_file_sha256_before": core.sha256_file(pred_path),
        "prediction_file_sha256_after": core.sha256_file(pred_path),
        "predictions": scores, "all_scores_match_atol_1e-10": True,
    }
    _write_once_or_compare(run_dir / "fresh_process_reload.json", record)
    return record


def evaluate_heldout(run_dir: Path) -> dict[str, Any]:
    seal_path = run_dir / "stage_a_heldout_seal.json"
    seal = core.read_json(seal_path)
    prediction_path = run_dir / seal["prediction_file"]
    if core.sha256_file(prediction_path) != seal["prediction_sha256"]:
        raise RuntimeError("Stage A prediction file changed before evaluator access")
    prediction_value = core.read_json(prediction_path)
    if any(key in row for row in prediction_value["predictions"] for key in ("comparison", "q", "y")):
        raise RuntimeError("Stage A prediction file contains evaluator truth")
    truth = core.read_json(run_dir / "synthetic_truth_local.json")
    pairs = core.read_json(run_dir / "synthetic_input_manifest.json")["pairs"]
    held = {row["pair_id"]: row for row in pairs if row["study_role"] == "held_out"}
    outcomes = []
    for row in prediction_value["predictions"]:
        comparison = truth["comparisons"][row["pair_id"]]
        target = core.COMPARISON_Q[comparison]
        predicted = 1 if row["delta"] > 0 else (-1 if row["delta"] < 0 else 0)
        outcomes.append({
            "pair_id": row["pair_id"], "event_index": row["event_index"],
            "target_direction": target, "predicted_direction": predicted,
            "correct": predicted == target, "target_type": "synthetic evaluator only",
            "object_group_pair": [held[row["pair_id"]]["left_object_group_id"],
                                  held[row["pair_id"]]["right_object_group_id"]],
        })
    non_tie = [row for row in outcomes if row["target_direction"] in (-1, 1)]
    summary = {
        "schema": "a_ii_0.synthetic_evaluation.v1", "held_out_pairs": len(outcomes),
        "directional_pairs": len(non_tie),
        "correct_directional_pairs": sum(row["correct"] for row in non_tie),
        "ordering_accuracy": (sum(row["correct"] for row in non_tie) / len(non_tie)) if non_tie else None,
        "similar_pairs": sum(row["target_direction"] == 0 for row in outcomes),
        "outcomes": outcomes, "prediction_seal_sha256": core.sha256_file(prediction_path),
        "scope": "exploratory synthetic ordering description; not industrial evidence",
    }
    _write_once_or_compare(run_dir / "synthetic_evaluation.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LP-A-II-0 synthetic-only feedback demo")
    parser.add_argument("--gui", action="store_true", help="open the synthetic-only annotation GUI")
    parser.add_argument("--acceptance", action="store_true", help="run the frozen synthetic closed-loop acceptance")
    parser.add_argument("--verify-reload", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--evaluate", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    if sum((args.gui, args.acceptance, args.verify_reload, args.evaluate)) != 1:
        parser.error("choose exactly one operation")
    if args.gui:
        run_dir = _resolve_path(args.run_dir or DEFAULT_GUI_RUN)
        _identity, tokens, masks = prepare(run_dir)
        items, pairs = load_visible_fixture(run_dir / "synthetic_input_manifest.json")
        launch_app(run_dir, items, pairs, tokens, masks)
        return 0
    if args.acceptance:
        run_dir = _resolve_path(args.run_dir or DEFAULT_ACCEPTANCE_RUN)
        print(json.dumps(run_acceptance(run_dir), ensure_ascii=False, indent=2))
        return 0
    run_dir = _resolve_path(args.run_dir or DEFAULT_ACCEPTANCE_RUN)
    if args.verify_reload:
        print(json.dumps(verify_reload(run_dir), ensure_ascii=False, indent=2))
        return 0
    if args.evaluate:
        print(json.dumps(evaluate_heldout(run_dir), ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
