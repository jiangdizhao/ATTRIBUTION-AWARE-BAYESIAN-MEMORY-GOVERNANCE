"""Separate evaluator: reads the two held-out pair answers only after Stage A seal."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import feedback_core as core

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01"


def run(run_dir: Path = DEFAULT_RUN, source_run: Path | None = None,
        pair08_audit: Path | None = None) -> dict[str, Any]:
    if source_run is None:
        raise ValueError("--source-run is required; R0 is a local-only artifact")
    run_dir, source_run = run_dir.resolve(), source_run.resolve()
    seal_path = run_dir / "stage_a_prediction_seal.json"
    pred_path = run_dir / "stage_a_predictions.json"
    if not seal_path.is_file() or not pred_path.is_file():
        raise RuntimeError("Stage A heldout predictions must be sealed before evaluator access")
    seal = core.read_json(seal_path)
    if core.sha256_file(pred_path) != seal["prediction_sha256"]:
        raise RuntimeError("Stage A prediction SHA mismatch")
    pred_doc = core.read_json(pred_path)
    if pred_doc.get("truth_read_before_seal") is not False:
        raise ValueError("Stage A receipt does not assert label-free prediction sealing")
    truth_path = run_dir / "evaluator_only" / "heldout_pair_truth.json"
    truth = core.read_json(truth_path)
    if truth.get("schema") != "a_ii_0_r1.evaluator_only_heldout_truth.v1":
        raise ValueError("unexpected evaluator truth schema")
    original = core.read_json(source_run / "synthetic_evaluation.json")
    original_targets = {row["pair_id"]: int(row["target_direction"]) for row in original["outcomes"]}
    if pair08_audit is None:
        pair08_audit = run_dir / "pair08_review" / "pair08_postseal_score_audit.json"
    postseal = core.read_json(pair08_audit.resolve())
    reviewed_targets = {"pair-07": original_targets["pair-07"], "pair-08": -1}
    outcomes = []
    for row in pred_doc["predictions"]:
        pair_id = row["pair_id"]
        comparison = truth["pairs"][pair_id]
        target = core.COMPARISON_Q.get(comparison)
        if target not in (-1, 1):
            raise ValueError("heldout set contains a non-directional target")
        delta = float(row["delta"])
        pred = 1 if delta > 0 else (-1 if delta < 0 else 0)
        r0_row = core.read_json(source_run / "predictions" / f"{pair_id}_r00.json")
        r0_delta = float(r0_row["predicted_delta_left_minus_right"])
        if abs(delta - r0_delta) > 1e-8:
            raise ValueError(f"R1 replay score differs from preserved R0 for {pair_id}")
        outcomes.append({"pair_id": pair_id, "delta": delta, "predicted_direction": pred,
                         "registered_comparison": comparison, "registered_target": target,
                         "registered_correct": pred == target,
                         "pair08_review_target": reviewed_targets[pair_id],
                         "correct_under_pair08_review": pred == reviewed_targets[pair_id],
                         "r0_delta_match_at_1e_8": True})
    result = {
        "schema": "a_ii_0_r1.heldout_evaluation.v1",
        "stage_a_prediction_seal_sha256": core.sha256_file(seal_path),
        "evaluator_truth_sha256": core.sha256_file(truth_path),
        "heldout_pair_count": len(outcomes),
        "registered_directional_correct": sum(x["registered_correct"] for x in outcomes),
        "registered_directional_total": len(outcomes),
        "reviewed_directional_correct": sum(x["correct_under_pair08_review"] for x in outcomes),
        "reviewed_directional_total": len(outcomes),
        "original_r0_result_preserved": f"{original['correct_directional_pairs']}/{original['directional_pairs']}",
        "r0_descriptive_rescore_after_pair08_review": postseal["r1_descriptive_rescore_after_pair08_review"],
        "retrained": False, "evaluation_only_after_stage_a_seal": True, "outcomes": outcomes,
    }
    out = run_dir / "evaluator_only" / "heldout_evaluation.json"
    payload = core.stable_json_bytes(result)
    if out.exists() and out.read_bytes() != payload:
        raise FileExistsError("heldout evaluator output is write-once")
    if not out.exists():
        core.write_once(out, payload)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--source-run", type=Path, required=True,
                        help="path to the preserved local R0 synthetic-only run")
    parser.add_argument("--pair08-audit", type=Path, default=None,
                        help="path to the separate pre/post-seal pair-08 audit if stored outside run-dir")
    args = parser.parse_args()
    print(json.dumps(run(args.run_dir, args.source_run, args.pair08_audit), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
