"""R1 synthetic learner process: consumes one answer only after each seal."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import feedback_core as core

ROOT = Path(__file__).resolve().parents[3]
CONTRACT_SHA256 = "b9a84ba59d91025d996658e98771ca0396fbfa9f99de8fd7ea11a3d096581e3a"
DEFAULT_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01"
GATEWAY_SCRIPT = Path(__file__).with_name("r1_answer_gateway.py")


def _write_once(path: Path, value: Any) -> str:
    payload = core.stable_json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to replace R1 event receipt: {path}")
        return core.sha256_file(path)
    return core.write_once(path, payload)


def _manifest(source_run: Path) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    value = core.read_json(source_run / "synthetic_input_manifest.json")
    items = {row["item_id"]: row for row in value["items"]}
    pairs = sorted(value["pairs"], key=lambda row: int(row["presentation_order"]))
    if len(items) != 16 or len(pairs) != 8:
        raise ValueError("authorized R0 synthetic manifest cardinality changed")
    return items, pairs


def _pair_input(pair: dict[str, Any], items: dict[str, dict[str, Any]]) -> dict[str, Any]:
    left, right = items[pair["left_item_id"]], items[pair["right_item_id"]]
    lg = core.canonical_geometry(int(left["width"]), int(left["height"]))
    rg = core.canonical_geometry(int(right["width"]), int(right["height"]))
    lp = core.point_record(int(left["point_x_px"]), int(left["point_y_px"]), lg)
    rp = core.point_record(int(right["point_x_px"]), int(right["point_y_px"]), rg)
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
        "left_point": lp, "right_point": rp,
        "left_reference_texture_visible": left["reference_texture_visible"],
        "right_reference_texture_visible": right["reference_texture_visible"],
        "cue_id": core.CUE_ID, "elapsed_seconds_before_seal": 0.0,
    }


def _features(source_run: Path, pair_id: str) -> tuple[np.ndarray, np.ndarray, str]:
    stem = f"{pair_id}_r00"
    source_seal = core.read_json(source_run / "predictions" / f"{stem}.json")
    feature_path = source_run / "pair_features" / f"{stem}.npz"
    feature_sha = core.sha256_file(feature_path)
    if feature_sha != source_seal.get("feature_bundle_sha256"):
        raise ValueError(f"R0 cached feature identity mismatch for {pair_id}")
    with np.load(feature_path, allow_pickle=False) as data:
        left = np.asarray(data["z_left"], dtype=np.float64)
        right = np.asarray(data["z_right"], dtype=np.float64)
    if left.shape != (core.DIM,) or right.shape != (core.DIM,) or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError(f"R0 relation feature shape/value mismatch for {pair_id}")
    return left, right, feature_sha


def _rpc(run_dir: Path, request: dict[str, Any]) -> dict[str, Any]:
    command = [sys.executable, str(GATEWAY_SCRIPT), "--run-dir", str(run_dir), "--rpc"]
    completed = subprocess.run(command, input=json.dumps(request), text=True,
                               capture_output=True, check=False, timeout=30)
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"answer gateway did not return JSON: {completed.stderr}") from exc
    return response


def _save_state_with_failpoint(run_dir: Path, model: core.PairwiseRidge, failpoint: str | None,
                               event_id: str) -> dict[str, Any]:
    arrays = {"D": model.D, "q": model.q, "w": model.weights(),
              "event_ids": np.asarray(model.event_ids, dtype="U"),
              "lambda": np.asarray([model.regularization], dtype=np.float64)}
    payload = core.npz_bytes(**arrays)
    digest = core.sha256_bytes(payload)
    filename = f"state_{len(model.targets):04d}_{digest[:16]}.npz"
    path = run_dir / "model_states" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if core.sha256_file(path) != digest:
            raise FileExistsError("immutable R1 state path collision")
    else:
        core.write_once(path, payload)
    if failpoint == f"{event_id}:during_state_pointer_commit":
        raise RuntimeError("injected failpoint after immutable state write, before atomic pointer commit")
    pointer = {
        "schema": "a_ii_0.model_pointer.v1", "state_file": filename,
        "state_sha256": digest, "state_digest": model.digest(),
        "event_count": len(model.targets), "dimension": model.dimension,
        "lambda": model.regularization,
    }
    core.atomic_json(run_dir / "model_states" / "current_state.json", pointer)
    return pointer


def _event_receipt(run_dir: Path, event_id: str) -> Path:
    return run_dir / "commit_receipts" / f"{event_id}.json"


def _ack(run_dir: Path, event_id: str, seal_sha: str, receipt_path: Path) -> dict[str, Any]:
    response = _rpc(run_dir, {"op": "Ack", "event_id": event_id,
                              "prediction_seal": seal_sha,
                              "commit_receipt_sha256": core.sha256_file(receipt_path)})
    if not response.get("ok"):
        raise RuntimeError(f"answer gateway rejected commit acknowledgement: {response}")
    return response


def _process_event(run_dir: Path, source_run: Path, pair: dict[str, Any], items: dict[str, dict[str, Any]],
                   failpoint: str | None) -> dict[str, Any]:
    pair_id = str(pair["pair_id"])
    event_id = f"{pair_id}_r00"
    receipt_path = _event_receipt(run_dir, event_id)
    if receipt_path.exists():
        receipt = core.read_json(receipt_path)
        seal_path = run_dir / "predictions" / f"{event_id}.json"
        if (not seal_path.is_file()
                or core.sha256_file(seal_path) != receipt.get("prediction_seal_sha256")):
            raise ValueError("committed event receipt no longer matches its prediction seal")
        _ack(run_dir, event_id, receipt["prediction_seal_sha256"], receipt_path)
        return receipt
    event_input = _pair_input(pair, items)
    left, right, source_feature_sha = _features(source_run, pair_id)
    model, pointer = core.load_current_state(run_dir)
    already_consumed = event_id in model.event_ids
    if not already_consumed:
        seal = core.seal_prediction(run_dir, event_input, left, right, True, True, model_override=model)
        if failpoint == f"{event_id}:after_seal":
            raise RuntimeError("injected failpoint immediately after prediction seal")
    else:
        seal_path = run_dir / "predictions" / f"{event_id}.json"
        seal = core.read_json(seal_path)
        if seal["pair_input_sha256"] != core.sha256_bytes(core.stable_json_bytes(event_input)):
            raise ValueError("consumed-event prediction input identity mismatch")
    seal_path = run_dir / "predictions" / f"{event_id}.json"
    seal_sha = core.sha256_file(seal_path)
    response = _rpc(run_dir, {"op": "Reveal", "event_id": event_id, "prediction_seal": seal_sha})
    if not response.get("ok") or response.get("status") != "revealed":
        raise RuntimeError(f"current event answer was not revealed: {response}")
    comparison = str(response["comparison"])
    accepted, q_value, skip_reason = core.valid_feedback(
        comparison, str(event_input["left_reference_texture_visible"]),
        str(event_input["right_reference_texture_visible"]),
        bool(seal["left_region_valid"]), bool(seal["right_region_valid"]),
    )
    reveal_path = run_dir / "reveal_receipts" / f"{event_id}.json"
    reveal_value = {
        "schema": "a_ii_0_r1.reveal_receipt.v1", "event_id": event_id,
        "prediction_seal_sha256": seal_sha, "comparison": comparison,
        "accepted": accepted, "q": q_value, "skip_reason": skip_reason,
        "weighting": "unit", "single_image_states_or_notes_used": False,
    }
    _write_once(reveal_path, reveal_value)
    if failpoint == f"{event_id}:after_reveal":
        raise RuntimeError("injected failpoint after reveal receipt, before learner update")

    model, pointer = core.load_current_state(run_dir)
    if accepted:
        if event_id in model.event_ids:
            observed_q = model.targets[model.event_ids.index(event_id)]
            if int(observed_q) != int(q_value):
                raise ValueError("persisted event q differs from the idempotent reveal")
        else:
            model.observe(event_id, left - right, int(q_value))
            pointer = _save_state_with_failpoint(run_dir, model, failpoint, event_id)
    state_digest = model.digest()
    commit_value = {
        "schema": "a_ii_0_r1.event_commit_receipt.v1", "event_id": event_id,
        "prediction_seal_sha256": seal_sha,
        "source_pair_feature_sha256": source_feature_sha,
        "accepted": accepted, "q": q_value, "skip_reason": skip_reason,
        "state_digest": state_digest,
        "state_file": pointer["state_file"],
    }
    _write_once(receipt_path, commit_value)
    _ack(run_dir, event_id, seal_sha, receipt_path)
    return commit_value


def _seal_heldout(run_dir: Path, source_run: Path, pairs: list[dict[str, Any]],
                  items: dict[str, dict[str, Any]], model: core.PairwiseRidge) -> dict[str, Any]:
    rows = []
    for pair in pairs:
        pair_id = str(pair["pair_id"])
        inp = _pair_input(pair, items)
        left, right, source_sha = _features(source_run, pair_id)
        seal = core.seal_prediction(run_dir, inp, left, right, True, True, model_override=model)
        path = run_dir / "predictions" / f"{pair_id}_r00.json"
        rows.append({"pair_id": pair_id, "prediction_seal_sha256": core.sha256_file(path),
                     "delta": seal["predicted_delta_left_minus_right"],
                     "source_feature_sha256": source_sha})
    value = {"schema": "a_ii_0_r1.stage_a_predictions.v1",
             "contract_sha256": CONTRACT_SHA256, "state_digest": model.digest(),
             "heldout_count": len(rows), "predictions": rows,
             "truth_read_before_seal": False}
    path = run_dir / "stage_a_predictions.json"
    digest = _write_once(path, value)
    seal = {"schema": "a_ii_0_r1.stage_a_seal.v1", "prediction_file": path.name,
            "prediction_sha256": digest, "state_digest": model.digest(),
            "heldout_count": len(rows), "truth_read_before_seal": False}
    _write_once(run_dir / "stage_a_prediction_seal.json", seal)
    return seal


def replay(source_run: Path, run_dir: Path, *, failpoint: str | None = None,
           max_events: int | None = None) -> dict[str, Any]:
    source_run, run_dir = source_run.resolve(), run_dir.resolve()
    contract_path = ROOT / "docs/research_preparation/p1a_ii_feedback_r1/A_II_0_R1_IMPLEMENTATION_CONTRACT.md"
    if core.sha256_file(contract_path) != CONTRACT_SHA256:
        raise RuntimeError("R1 frozen contract hash mismatch")
    rel = run_dir.relative_to(ROOT.resolve()).as_posix()
    if subprocess.run(["git", "check-ignore", "--quiet", rel], cwd=ROOT).returncode:
        raise RuntimeError("R1 private output path is not ignored")
    run_dir.mkdir(parents=True, exist_ok=True)
    items, pairs = _manifest(source_run)
    dev = [p for p in pairs if p["study_role"] == "development"]
    held = [p for p in pairs if p["study_role"] == "held_out"]
    limit = len(dev) if max_events is None else min(int(max_events), len(dev))
    receipts = []
    for pair in dev[:limit]:
        receipts.append(_process_event(run_dir, source_run, pair, items, failpoint))
    if limit < len(dev):
        return {"status": "prefix_only", "processed_event_count": len(receipts),
                "model_state_digest": core.load_current_state(run_dir)[0].digest()}
    model, pointer = core.load_current_state(run_dir)
    if len(model.event_ids) != sum(bool(r["accepted"]) for r in receipts):
        raise ValueError("model accepted-event count differs from event receipts")
    if not (run_dir / "stage_a_prediction_seal.json").exists():
        stage_seal = _seal_heldout(run_dir, source_run, held, items, model)
    else:
        stage_seal = core.read_json(run_dir / "stage_a_prediction_seal.json")
        prediction_path = run_dir / stage_seal["prediction_file"]
        if core.sha256_file(prediction_path) != stage_seal["prediction_sha256"]:
            raise ValueError("existing R1 Stage A prediction seal was altered")
    return {
        "status": "complete", "development_events": len(dev),
        "accepted_updates": sum(bool(r["accepted"]) for r in receipts),
        "skipped_events": sum(not bool(r["accepted"]) for r in receipts),
        "model_event_ids": model.event_ids, "state_digest": pointer["state_digest"],
        "stage_a_seal_sha256": core.sha256_file(run_dir / "stage_a_prediction_seal.json"),
        "stage_a_predictions_sha256": stage_seal["prediction_sha256"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True,
                        help="path to the preserved local R0 synthetic-only run")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--failpoint", default=None,
                        help="event_id:after_seal | event_id:after_reveal | event_id:during_state_pointer_commit")
    parser.add_argument("--max-events", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(replay(args.source_run, args.run_dir, failpoint=args.failpoint,
                            max_events=args.max_events), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
