"""Isolated, ordered one-answer gateway. It never opens the source truth file."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import feedback_core as core

SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _atomic(path: Path, payload: dict[str, Any]) -> None:
    core.atomic_json(path, payload)


class AnswerGateway:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir.resolve()
        self.root = self.run_dir / "answer_gateway"
        self.schedule = core.read_json(self.root / "event_schedule.json")
        if self.schedule.get("schema") != "a_ii_0_r1.event_schedule.v1":
            raise ValueError("unknown answer-gateway schedule schema")
        self.events = list(self.schedule["events"])
        self.state_path = self.root / "gateway_state.json"
        if not self.state_path.exists():
            _atomic(self.state_path, {"schema": "a_ii_0_r1.gateway_state.v1", "next_index": 0,
                                      "pending": None, "acked": []})

    def _state(self) -> dict[str, Any]:
        state = core.read_json(self.state_path)
        if state.get("schema") != "a_ii_0_r1.gateway_state.v1":
            raise ValueError("invalid gateway state")
        return state

    def _event_index(self, event_id: str) -> int:
        return next((i for i, row in enumerate(self.events) if row["event_id"] == event_id), -1)

    def _verify_prediction(self, event_id: str, seal_sha: str) -> dict[str, Any]:
        if not SHA_RE.fullmatch(str(seal_sha)):
            raise ValueError("prediction seal must be a lowercase SHA-256")
        path = (self.run_dir / "predictions" / f"{event_id}.json").resolve()
        if not path.is_relative_to(self.run_dir) or not path.is_file():
            raise ValueError("current prediction seal is missing or outside the R1 output")
        if core.sha256_file(path) != seal_sha:
            raise ValueError("prediction seal SHA mismatch")
        value = core.read_json(path)
        expected = self.events[self._event_index(event_id)]
        if (value.get("pair_id") != expected["pair_id"]
                or int(value.get("revision", -1)) != int(expected["revision"])):
            raise ValueError("prediction seal does not belong to the requested logical event")
        if any(key in value for key in ("comparison", "q", "attribute_state", "single_state")):
            raise ValueError("prediction seal contains prohibited answer fields")
        return value

    def reveal(self, event_id: str, prediction_seal: str) -> dict[str, Any]:
        state = self._state()
        idx = self._event_index(event_id)
        if idx < 0:
            return {"ok": False, "status": "wrong_event", "answer": None}
        if idx < int(state["next_index"]):
            return {"ok": True, "status": "already_committed", "answer": None}
        if idx > int(state["next_index"]):
            return {"ok": False, "status": "out_of_order", "answer": None}
        try:
            self._verify_prediction(event_id, prediction_seal)
        except (ValueError, FileNotFoundError) as exc:
            return {"ok": False, "status": "invalid_seal", "reason": str(exc), "answer": None}
        pending = state.get("pending")
        candidate = {"event_id": event_id, "prediction_seal_sha256": prediction_seal}
        if pending is None:
            state["pending"] = candidate
            _atomic(self.state_path, state)
        elif pending != candidate:
            return {"ok": False, "status": "pending_event_mismatch", "answer": None}
        row = self.events[idx]
        answer_path = (self.root / row["answer_file"]).resolve()
        if not answer_path.is_relative_to(self.root.resolve()):
            raise ValueError("answer path escaped the gateway directory")
        answer = core.read_json(answer_path)
        if answer.get("event_id") != event_id or answer.get("schema") != "a_ii_0_r1.current_event_answer.v1":
            raise ValueError("answer file identity mismatch")
        # Return only this event's comparison; notes and single-image labels are absent.
        return {"ok": True, "status": "revealed", "event_id": event_id,
                "prediction_seal_sha256": prediction_seal,
                "comparison": answer["comparison"]}

    def acknowledge(self, event_id: str, prediction_seal: str, commit_receipt_sha256: str) -> dict[str, Any]:
        state = self._state()
        idx = self._event_index(event_id)
        if idx < 0:
            return {"ok": False, "status": "wrong_event"}
        if idx < int(state["next_index"]):
            old = next((r for r in state["acked"] if r["event_id"] == event_id), None)
            if old and old["prediction_seal_sha256"] == prediction_seal and old["commit_receipt_sha256"] == commit_receipt_sha256:
                return {"ok": True, "status": "already_acknowledged"}
            return {"ok": False, "status": "ack_identity_mismatch"}
        if idx != int(state["next_index"]):
            return {"ok": False, "status": "out_of_order"}
        pending = state.get("pending")
        if pending != {"event_id": event_id, "prediction_seal_sha256": prediction_seal}:
            return {"ok": False, "status": "no_matching_reveal"}
        if not SHA_RE.fullmatch(str(commit_receipt_sha256)):
            return {"ok": False, "status": "invalid_commit_receipt_sha"}
        receipt_path = self.run_dir / "commit_receipts" / f"{event_id}.json"
        if not receipt_path.is_file() or core.sha256_file(receipt_path) != commit_receipt_sha256:
            return {"ok": False, "status": "commit_receipt_mismatch"}
        receipt = core.read_json(receipt_path)
        if receipt.get("event_id") != event_id or receipt.get("prediction_seal_sha256") != prediction_seal:
            return {"ok": False, "status": "commit_receipt_identity_mismatch"}
        state["acked"].append({"event_id": event_id,
                               "prediction_seal_sha256": prediction_seal,
                               "commit_receipt_sha256": commit_receipt_sha256,
                               "state_digest": receipt["state_digest"]})
        state["next_index"] = idx + 1
        state["pending"] = None
        _atomic(self.state_path, state)
        return {"ok": True, "status": "acknowledged", "next_index": state["next_index"]}

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op == "Reveal":
            return self.reveal(str(request.get("event_id", "")), str(request.get("prediction_seal", "")))
        if op == "Ack":
            return self.acknowledge(str(request.get("event_id", "")),
                                    str(request.get("prediction_seal", "")),
                                    str(request.get("commit_receipt_sha256", "")))
        return {"ok": False, "status": "unknown_operation"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--rpc", action="store_true", help="serve one JSON request on stdin")
    args = parser.parse_args()
    gateway = AnswerGateway(args.run_dir)
    if not args.rpc:
        raise SystemExit("use --rpc")
    try:
        request = json.loads(sys.stdin.readline())
        response = gateway.handle(request)
        print(json.dumps(response, sort_keys=True, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "status": "gateway_error", "reason": str(exc)}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
