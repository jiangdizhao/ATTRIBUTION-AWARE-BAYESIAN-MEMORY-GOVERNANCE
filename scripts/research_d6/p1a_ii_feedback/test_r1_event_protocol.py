"""Synthetic-only regression tests for R1 answer isolation and crash recovery."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

import feedback_core as core
import r1_replay
from r1_controlled_fixture import DEFAULT_RUN as RUN_BASE

ROOT = Path(__file__).resolve().parents[3]
SOURCE_VALUE = os.environ.get("LP_AII0_R0_RUN")
if not SOURCE_VALUE:
    raise RuntimeError("set LP_AII0_R0_RUN to the authorized local R0 synthetic-only run")
SOURCE = Path(SOURCE_VALUE)
RUN = Path(os.environ.get("LP_AII_R1_EVENT_RUN", str(r1_replay.DEFAULT_RUN / "eventloop_v2")))
PYTHON = sys.executable


def _run_copy(name: str) -> Path:
    target = RUN / "tests" / name
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    shutil.copytree(RUN / "answer_gateway", target / "answer_gateway",
                    ignore=shutil.ignore_patterns("gateway_state.json"))
    return target


def _proc(args: list[str], *, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(args, text=True, capture_output=True, check=False, timeout=120)
    if expect_ok and result.returncode != 0:
        raise AssertionError(f"command failed: {args}\n{result.stdout}\n{result.stderr}")
    if not expect_ok and result.returncode == 0:
        raise AssertionError(f"expected injected failure: {args}")
    return result


def _learner(run_dir: Path, *extra: str, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
    return _proc([PYTHON, str(Path(r1_replay.__file__)), "--source-run", str(SOURCE),
                  "--run-dir", str(run_dir), *extra], expect_ok=expect_ok)


def _gateway(run_dir: Path, request: dict[str, Any]) -> dict[str, Any]:
    # The predictor and gateway exchange one JSON RPC in separate processes.
    completed = subprocess.run([PYTHON, str(Path(r1_replay.GATEWAY_SCRIPT)),
                                "--run-dir", str(run_dir), "--rpc"],
                               input=json.dumps(request), text=True, capture_output=True,
                               check=False, timeout=30)
    if completed.returncode not in (0, 2):
        raise AssertionError(completed.stderr)
    return json.loads(completed.stdout)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _test_gateway_contract() -> dict[str, Any]:
    target = _run_copy("gateway_validation")
    events = core.read_json(target / "answer_gateway" / "event_schedule.json")["events"]
    first, second = events[0], events[1]
    preds = target / "predictions"
    preds.mkdir(exist_ok=True)
    missing = _gateway(target, {"op": "Reveal", "event_id": first["event_id"],
                                "prediction_seal": "0" * 64})
    assert missing["status"] == "invalid_seal"
    wrong = _gateway(target, {"op": "Reveal", "event_id": "pair-99_r00",
                              "prediction_seal": "0" * 64})
    assert wrong["status"] == "wrong_event"
    first_path = preds / f"{first['event_id']}.json"
    first_path.write_bytes(core.stable_json_bytes({"pair_id": first["pair_id"], "revision": 0,
                                                   "scores_valid": True, "sealed_without_comparison": True}))
    first_sha = _sha(first_path)
    second_path = preds / f"{second['event_id']}.json"
    second_path.write_bytes(core.stable_json_bytes({"pair_id": second["pair_id"], "revision": 0,
                                                    "scores_valid": True, "sealed_without_comparison": True}))
    second_sha = _sha(second_path)
    wrong_sha = _gateway(target, {"op": "Reveal", "event_id": first["event_id"],
                                  "prediction_seal": "0" * 64})
    assert wrong_sha["status"] == "invalid_seal"
    out_of_order = _gateway(target, {"op": "Reveal", "event_id": second["event_id"],
                                     "prediction_seal": second_sha})
    assert out_of_order["status"] == "out_of_order"
    answer_path = target / "answer_gateway" / first["answer_file"]
    answer = core.read_json(answer_path)
    answer["single_image_states"] = {"x": "present"}
    answer["note"] = "must never be returned to learner"
    answer_path.write_bytes(core.stable_json_bytes(answer))
    revealed = _gateway(target, {"op": "Reveal", "event_id": first["event_id"],
                                 "prediction_seal": first_sha})
    repeated_pending = _gateway(target, {"op": "Reveal", "event_id": first["event_id"],
                                         "prediction_seal": first_sha})
    assert revealed == repeated_pending and revealed["status"] == "revealed"
    assert set(revealed).issubset({"ok", "status", "event_id", "prediction_seal_sha256",
                                  "comparison"})
    assert "single_image_states" not in revealed and "note" not in revealed
    assert "confidence" not in revealed
    commit = target / "commit_receipts" / f"{first['event_id']}.json"
    commit.parent.mkdir(parents=True, exist_ok=True)
    core.write_once_json(commit, {"event_id": first["event_id"],
                                  "prediction_seal_sha256": first_sha,
                                  "state_digest": "test-state-digest"})
    ack = _gateway(target, {"op": "Ack", "event_id": first["event_id"],
                            "prediction_seal": first_sha,
                            "commit_receipt_sha256": _sha(commit)})
    duplicate = _gateway(target, {"op": "Reveal", "event_id": first["event_id"],
                                  "prediction_seal": first_sha})
    assert ack["status"] == "acknowledged" and duplicate["status"] == "already_committed"
    return {"unsealed_rejected": True, "wrong_seal_rejected": True,
            "wrong_event_rejected": True, "out_of_order_rejected": True,
            "answer_payload_isolated": True, "pending_reveal_idempotent": True,
            "duplicate_after_ack_has_no_answer": True}


def _test_contract_freeze_and_input_seal() -> dict[str, Any]:
    new_contract = ROOT / "docs/research_preparation/p1a_ii_feedback_r1/A_II_0_R1_IMPLEMENTATION_CONTRACT.md"
    old_contract = ROOT / "docs/research_preparation/p1a_ii_feedback/A_II_0_IMPLEMENTATION_CONTRACT.md"
    raw = new_contract.read_bytes()
    digest = _sha(new_contract)
    text = raw.decode("utf-8")
    illegal = [b for b in raw if b < 32 and b not in (9, 10, 13)]
    assert digest == "b9a84ba59d91025d996658e98771ca0396fbfa9f99de8fd7ea11a3d096581e3a"
    assert _sha(old_contract) == "0f99c9abdb80b6ea8a6067d63af137fdc6765a203a85f59269092b7771aed592"
    assert len(illegal) == 0 and text.count("$$") % 2 == 0
    assert all(term in text for term in ("Reveal(event_id, prediction_seal)",
                                         "lambda", "Background A", "Background B",
                                         "||r_D-r_P||", "a_D-a_P"))
    seal = core.read_json(RUN_BASE / "contract_freeze_seal.json")
    assert seal["r1_contract_sha256"] == digest
    input_seal = core.read_json(RUN_BASE / "controlled_input_seal.json")
    assert input_seal["score_or_weight_read"] is False and input_seal["image_count"] == 4
    learner_text = Path(r1_replay.__file__).read_text(encoding="utf-8")
    gateway_text = Path(r1_replay.GATEWAY_SCRIPT).read_text(encoding="utf-8")
    assert "synthetic_truth_local.json" not in learner_text
    assert "synthetic_truth_local.json" not in gateway_text
    assert "evaluator_only" not in learner_text and "evaluator_only" not in gateway_text
    return {"r1_contract_sha_matches_freeze": True, "r0_contract_sha_unchanged": True,
            "illegal_control_bytes_zero": True, "math_fences_balanced": True,
            "controlled_input_seal_precedes_scores": True,
            "learner_and_gateway_do_not_open_full_or_heldout_truth": True}


def _test_future_permutation_and_annotations() -> dict[str, Any]:
    a, b = _run_copy("future_perm_a"), _run_copy("future_perm_b")
    events_a = a / "answer_gateway" / "events"
    events_b = b / "answer_gateway" / "events"
    schedule = core.read_json(a / "answer_gateway" / "event_schedule.json")["events"]
    # Later event answers are permuted only in the gateway vault. Event one is unchanged.
    p1, p2 = schedule[1], schedule[2]
    a1 = core.read_json(events_a / p1["answer_file"].split("/")[-1])
    a2 = core.read_json(events_a / p2["answer_file"].split("/")[-1])
    core.atomic_json(events_b / p1["answer_file"].split("/")[-1], a2)
    core.atomic_json(events_b / p2["answer_file"].split("/")[-1], a1)
    # Perturb excluded free-text/single-image fields in the current answer copy.
    first_file = schedule[0]["answer_file"].split("/")[-1]
    first = core.read_json(events_b / first_file)
    first["single_state"] = "present"
    first["annotation_note"] = "altered but excluded"
    core.atomic_json(events_b / first_file, first)
    _learner(a, "--max-events", "1")
    _learner(b, "--max-events", "1")
    pred_a = _sha(a / "predictions" / f"{schedule[0]['event_id']}.json")
    pred_b = _sha(b / "predictions" / f"{schedule[0]['event_id']}.json")
    state_a = core.load_current_state(a)[0].digest()
    state_b = core.load_current_state(b)[0].digest()
    assert pred_a == pred_b and state_a == state_b
    return {"first_event_prediction_sha_equal_under_future_permutation": True,
            "first_event_state_equal_under_future_permutation": True,
            "single_label_and_note_perturbation_no_effect": True}


def _test_algebra_and_skip_rules() -> dict[str, Any]:
    rng = np.random.default_rng(62020)
    d = rng.normal(size=core.DIM)
    z_l, z_r = rng.normal(size=core.DIM), rng.normal(size=core.DIM)
    m1, m2 = core.PairwiseRidge(), core.PairwiseRidge()
    m1.observe("logical-event", d, 1)
    m2.observe("logical-event", -d, -1)
    assert np.allclose(m1.weights(), m2.weights(), atol=0.0, rtol=0.0)
    left, right, delta = m1.scores(z_l, z_r)
    left_swapped, right_swapped, delta_swapped = m1.scores(z_r, z_l)
    assert np.isclose(delta, -delta_swapped) and np.isclose(left, right_swapped) and np.isclose(right, left_swapped)
    zero = core.PairwiseRidge()
    zero.observe("zero-q", d, 0)
    assert zero.event_ids == ["zero-q"] and np.all(zero.weights() == 0.0)
    no_texture = core.valid_feedback("left_stronger", "yes", "no", True, True)
    unjudgeable = core.valid_feedback("unjudgeable", "yes", "yes", True, True)
    invalid_region = core.valid_feedback("left_stronger", "yes", "yes", False, True)
    assert not no_texture[0] and not unjudgeable[0] and not invalid_region[0]
    digest = m1.digest()
    try:
        m1.observe("logical-event", d, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("blind repeat was accepted as a second logical update")
    assert m1.digest() == digest
    return {"left_right_antisymmetry": True, "q_zero_accepted": True,
            "invalid_and_unjudgeable_skip": True, "blind_repeat_no_second_update": True}


def _test_recovery_matches_uninterrupted() -> dict[str, Any]:
    base_seal = core.read_json(RUN / "stage_a_prediction_seal.json")
    base_digest = core.load_current_state(RUN)[0].digest()
    cases = {}
    for name, point in (("after_seal", "pair-04_r00:after_seal"),
                        ("after_reveal", "pair-04_r00:after_reveal"),
                        ("during_pointer", "pair-04_r00:during_state_pointer_commit")):
        target = _run_copy(f"recovery_{name}")
        failed = _learner(target, "--failpoint", point, expect_ok=False)
        assert "injected failpoint" in failed.stderr
        _learner(target)
        seal = core.read_json(target / "stage_a_prediction_seal.json")
        digest = core.load_current_state(target)[0].digest()
        assert seal["prediction_sha256"] == base_seal["prediction_sha256"]
        assert digest == base_digest
        cases[name] = {"resumed_prediction_sha256_matches": True,
                       "resumed_state_digest_matches": True}
    return cases


def main() -> int:
    results = {
        "contract_and_input_seal": _test_contract_freeze_and_input_seal(),
        "gateway": _test_gateway_contract(),
        "invariance": _test_future_permutation_and_annotations(),
        "algebra": _test_algebra_and_skip_rules(),
        "recovery": _test_recovery_matches_uninterrupted(),
    }
    output = RUN / "r1_event_test_summary.json"
    core.atomic_json(output, {"schema": "a_ii_0_r1.event_test_summary.v1",
                              "all_passed": True, "results": results})
    print(json.dumps({"all_passed": True, "results": results,
                      "summary_sha256": core.sha256_file(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
