"""Prepare isolated synthetic answer files; never imported by the learner."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import feedback_core as core

ROOT = Path(__file__).resolve().parents[3]
CONTRACT_SHA256 = "b9a84ba59d91025d996658e98771ca0396fbfa9f99de8fd7ea11a3d096581e3a"
DEFAULT_RUN = ROOT / "outputs/research_d6/p1a_ii_feedback_r1/run_20261220_01"


def _write_once(path: Path, value: Any) -> str:
    payload = core.stable_json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"refusing to replace frozen answer artifact: {path}")
        return core.sha256_file(path)
    return core.write_once(path, payload)


def prepare(source_run: Path, run_dir: Path) -> dict[str, Any]:
    source_run = source_run.resolve()
    run_dir = run_dir.resolve()
    rel = run_dir.relative_to(ROOT.resolve()).as_posix()
    import subprocess
    if subprocess.run(["git", "check-ignore", "--quiet", rel], cwd=ROOT).returncode:
        raise RuntimeError("private R1 outputs are not Git-ignored")
    contract = ROOT / "docs/research_preparation/p1a_ii_feedback_r1/A_II_0_R1_IMPLEMENTATION_CONTRACT.md"
    if core.sha256_file(contract) != CONTRACT_SHA256:
        raise RuntimeError("frozen R1 contract identity mismatch")
    manifest_path = source_run / "synthetic_input_manifest.json"
    truth_path = source_run / "synthetic_truth_local.json"
    if not manifest_path.is_file() or not truth_path.is_file():
        raise FileNotFoundError("authorized local R0 synthetic manifest/truth input is missing")
    manifest, truth = core.read_json(manifest_path), core.read_json(truth_path)
    pairs = sorted(manifest["pairs"], key=lambda row: int(row["presentation_order"]))
    dev = [p for p in pairs if p["study_role"] == "development"]
    held = [p for p in pairs if p["study_role"] == "held_out"]
    if len(pairs) != 8 or len(dev) != 6 or len(held) != 2:
        raise ValueError("R0 synthetic pair-role manifest does not match the registered 6+2 design")
    if truth.get("schema") != "a_ii_0.synthetic_truth.local.v1":
        raise ValueError("unexpected R0 truth schema")
    comparisons = truth.get("comparisons", {})
    expected_ids = {str(p["pair_id"]) for p in pairs}
    if set(comparisons) != expected_ids:
        raise ValueError("R0 synthetic comparison truth does not cover the exact frozen pair set")
    if any(value not in {*core.COMPARISON_Q, "unjudgeable"} for value in comparisons.values()):
        raise ValueError("unsupported synthetic comparison value")

    gateway_dir = run_dir / "answer_gateway"
    event_dir = gateway_dir / "events"
    evaluator_dir = run_dir / "evaluator_only"
    event_dir.mkdir(parents=True, exist_ok=True)
    evaluator_dir.mkdir(parents=True, exist_ok=True)
    schedule_rows = []
    answer_files = []
    for pair in dev:
        pair_id = str(pair["pair_id"])
        event_id = f"{pair_id}_r00"
        # Each event answer is a separate file. No natural-language notes,
        # single-image labels, or answers for later events enter this file.
        answer = {
            "schema": "a_ii_0_r1.current_event_answer.v1",
            "event_id": event_id,
            "comparison": comparisons[pair_id],
            "confidence": "high",
        }
        answer_path = event_dir / f"{event_id}.json"
        answer_sha = _write_once(answer_path, answer)
        schedule_rows.append({
            "event_id": event_id, "pair_id": pair_id, "revision": 0,
            "presentation_order": int(pair["presentation_order"]),
            "answer_file": f"events/{event_id}.json",
        })
        answer_files.append({"event_id": event_id, "sha256": answer_sha})
    schedule = {
        "schema": "a_ii_0_r1.event_schedule.v1", "contract_sha256": CONTRACT_SHA256,
        "source_manifest_sha256": core.sha256_file(manifest_path),
        "events": schedule_rows,
    }
    _write_once(gateway_dir / "event_schedule.json", schedule)
    heldout = {
        "schema": "a_ii_0_r1.evaluator_only_heldout_truth.v1",
        "source_truth_sha256": core.sha256_file(truth_path),
        "pairs": {str(p["pair_id"]): comparisons[str(p["pair_id"])] for p in held},
    }
    heldout_sha = _write_once(evaluator_dir / "heldout_pair_truth.json", heldout)
    receipt = {
        "schema": "a_ii_0_r1.answer_preparation_receipt.v1",
        "contract_sha256": CONTRACT_SHA256,
        "source_manifest_sha256": core.sha256_file(manifest_path),
        "source_truth_sha256": core.sha256_file(truth_path),
        "development_answer_count": len(schedule_rows),
        "heldout_answer_count": len(held),
        "development_answer_files": answer_files,
        "schedule_sha256": core.sha256_file(gateway_dir / "event_schedule.json"),
        "heldout_truth_sha256": heldout_sha,
        "learner_process_receives_full_truth": False,
        "single_image_states_and_notes_exported": False,
    }
    _write_once(run_dir / "answer_preparation_receipt.json", receipt)
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_run, args.run_dir), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
