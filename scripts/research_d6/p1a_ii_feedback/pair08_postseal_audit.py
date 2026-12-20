"""Read pair-08 scores only after an immutable pre-score truth review seal exists."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import feedback_core as core

ROOT = Path(__file__).resolve().parents[3]
R0_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback/run_20261218_01"
R1_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_once(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to overwrite R1 score audit: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def run(old_run: Path, new_run: Path) -> dict[str, Any]:
    seal_path = new_run / "pair08_review/pair08_truth_review_seal.json"
    if not seal_path.is_file():
        raise RuntimeError("pair-08 truth review must be sealed before score access")
    truth_seal = core.read_json(seal_path)
    if truth_seal.get("status") != "CONTRADICTED" or not truth_seal.get("truth_review_sealed_before_prediction_or_weight_access"):
        raise RuntimeError("pair-08 truth seal is missing or not in the expected pre-score state")

    stage_seal_path = old_run / "stage_a_heldout_seal.json"
    stage_seal = core.read_json(stage_seal_path)
    pred_path = old_run / stage_seal["prediction_file"]
    if sha(pred_path) != stage_seal["prediction_sha256"]:
        raise ValueError("original R0 held-out prediction seal SHA mismatch")
    pred_file = core.read_json(pred_path)
    rows = {row["pair_id"]: row for row in pred_file["predictions"]}
    if set(rows) != {"pair-07", "pair-08"}:
        raise ValueError("R0 held-out prediction set is not the frozen two-pair set")

    model, pointer = core.load_current_state(old_run)
    if pointer["state_digest"] != stage_seal["state_digest"] or len(model.event_ids) != 4:
        raise ValueError("R0 final state does not match the held-out seal and four accepted events")
    receipts = [core.read_json(p) for p in sorted((old_run / "feedback").glob("*.json"))]
    accepted = [r for r in receipts if r["accepted"]]
    if len(accepted) != 4 or len({r["pair_id"] for r in accepted}) != 4:
        raise ValueError("R0 accepted feedback set is not exactly four unique logical events")

    eval_path = old_run / "synthetic_evaluation.json"
    original_eval = core.read_json(eval_path)
    if original_eval["directional_pairs"] != 2 or original_eval["correct_directional_pairs"] != 0:
        raise ValueError("preserved R0 result is not the registered 0/2")

    detailed = {}
    for pair_id, visual_target in (("pair-08", -1), ("pair-07", None)):
        item = rows[pair_id]
        pred_path_individual = old_run / "predictions" / f"{pair_id}_r00.json"
        if not pred_path_individual.is_file():
            raise FileNotFoundError(pred_path_individual)
        fresh = core.fresh_score(old_run, pred_path_individual)
        saved_delta = float(item["delta"])
        if abs(float(fresh["delta"]) - saved_delta) > 1e-8:
            raise ValueError(f"R0 pair {pair_id} did not reproduce within 1e-8")
        predicted_direction = 1 if saved_delta > 0 else (-1 if saved_delta < 0 else 0)
        old_target = int(next(x for x in original_eval["outcomes"] if x["pair_id"] == pair_id)["target_direction"])
        effective_target = old_target if visual_target is None else visual_target
        detailed[pair_id] = {
            "prediction_seal_sha256": sha(pred_path_individual),
            "saved_delta": saved_delta, "fresh_delta": float(fresh["delta"]),
            "predicted_direction": predicted_direction, "r0_registered_target": old_target,
            "r0_correct": predicted_direction == old_target,
            "corrected_target": effective_target,
            "correct_under_pair08_review": predicted_direction == effective_target,
        }
    corrected_count = sum(v["correct_under_pair08_review"] for v in detailed.values())
    result = {
        "schema": "a_ii_0_r1.pair08_postseal_score_audit.v1",
        "truth_review_seal_sha256": sha(seal_path),
        "r0_stage_a_seal_sha256": sha(stage_seal_path),
        "r0_prediction_bundle_sha256": sha(pred_path),
        "r0_model_state_sha256": pointer["state_sha256"],
        "r0_model_state_digest": pointer["state_digest"],
        "r0_event_count": len(model.event_ids), "r0_accepted_feedback_count": len(accepted),
        "original_r0_directional_result": "0/2",
        "r1_descriptive_rescore_after_pair08_review": f"{corrected_count}/2",
        "retrained": False, "r0_files_modified": False,
        "pairs": detailed,
    }
    _write_once(new_run / "pair08_review/pair08_postseal_score_audit.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-run-dir", type=Path, default=R0_RUN)
    parser.add_argument("--new-run-dir", type=Path, default=R1_RUN)
    args = parser.parse_args()
    result = run(args.old_run_dir.resolve(), args.new_run_dir.resolve())
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
