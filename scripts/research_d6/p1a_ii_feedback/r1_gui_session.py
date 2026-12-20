"""A-II-1: wire the current Tk comparison controls to the R1 event gateway.

This module is synthetic-only. It does not open a truth file, load a model
checkpoint, extract features, or create real annotation queues.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tkinter as tk
from tkinter import messagebox, simpledialog, ttk
from PIL import Image, ImageOps

import annotator
import feedback_core as core

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / "docs/research_preparation/p1a_ii_1/A_II_1_ACCEPTANCE_CONTRACT.md"
CONTRACT_SHA256 = "4cbc daf88ed234c0fc1f327c52142824199cd1132d9624564ec923a9176a64f8".replace(" ", "")
GATEWAY_SCRIPT = Path(__file__).with_name("r1_answer_gateway.py")
DEFAULT_RUN = ROOT / "outputs/research_d6/p1a_ii_1/run_20261220_01"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_once(path: Path, value: Any) -> str:
    payload = core.stable_json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"immutable A-II-1 artifact differs: {path}")
        return core.sha256_file(path)
    return core.write_once(path, payload)


def read_json(path: Path) -> dict[str, Any]:
    return core.read_json(path)


def _require_ignored(run_dir: Path) -> None:
    relative = run_dir.resolve().relative_to(ROOT.resolve()).as_posix()
    check = subprocess.run(["git", "check-ignore", "--quiet", relative], cwd=ROOT, check=False)
    if check.returncode != 0:
        raise RuntimeError("A-II-1 outputs must be Git-ignored before the GUI starts")


def _rpc(run_dir: Path, request: dict[str, Any]) -> dict[str, Any]:
    command = [sys.executable, str(GATEWAY_SCRIPT), "--run-dir", str(run_dir), "--rpc"]
    completed = subprocess.run(command, input=json.dumps(request), text=True,
                               capture_output=True, check=False, timeout=30)
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"R1 gateway returned invalid JSON: {completed.stderr}") from exc
    if completed.returncode not in (0, 2):
        raise RuntimeError(f"R1 gateway process failed ({completed.returncode}): {response}")
    return response


def load_sealed_features(run_dir: Path, pair_id: str, revision: int) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Read only the feature bundle bound to one immutable GUI input seal."""
    run_dir = Path(run_dir)
    stem = f"{pair_id}_r{int(revision):02d}"
    input_path = run_dir / "pair_inputs" / f"{stem}.json"
    prediction_path = run_dir / "predictions" / f"{stem}.json"
    if not input_path.is_file() or not prediction_path.is_file():
        raise FileNotFoundError("current GUI input or prediction seal is missing")
    pair_input = read_json(input_path)
    seal = read_json(prediction_path)
    if core.sha256_bytes(core.stable_json_bytes(pair_input)) != seal.get("pair_input_sha256"):
        raise ValueError("sealed pair input hash does not match the prediction")
    feature_path = (run_dir / str(seal["feature_bundle"])).resolve()
    if not feature_path.is_relative_to(run_dir.resolve()) or not feature_path.is_file():
        raise ValueError("sealed feature bundle is missing or outside the run directory")
    if core.sha256_file(feature_path) != seal.get("feature_bundle_sha256"):
        raise ValueError("sealed feature bundle SHA mismatch")
    with np.load(feature_path, allow_pickle=False) as data:
        z_left = np.asarray(data["z_left"], dtype=np.float64)
        z_right = np.asarray(data["z_right"], dtype=np.float64)
        difference = np.asarray(data["difference"], dtype=np.float64)
    if (z_left.shape != (core.DIM,) or z_right.shape != (core.DIM,)
            or difference.shape != (core.DIM,) or not np.isfinite(difference).all()
            or not np.array_equal(difference, z_left - z_right)):
        raise ValueError("sealed left/right relation vectors or difference are invalid")
    return seal, z_left, z_right, difference


def _git_identity() -> dict[str, Any]:
    def run(*args: str) -> str:
        result = subprocess.run(["git", *args], cwd=ROOT, text=True,
                                capture_output=True, check=True)
        return result.stdout.strip()
    status = run("status", "--porcelain=v1")
    return {
        "head": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "working_tree_porcelain_sha256": core.sha256_bytes(status.encode("utf-8")),
        "working_tree_entry_count": len(status.splitlines()) if status else 0,
    }


def _load_development_inputs(source_run: Path):
    """Load only the 12 items and feature bundles used by six development pairs."""
    source_run = source_run.resolve()
    manifest_path = source_run / "synthetic_input_manifest.json"
    feature_manifest_path = source_run / "feature_manifest.json"
    identity_path = source_run / "feature_identity.json"
    manifest = read_json(manifest_path)
    feature_manifest = read_json(feature_manifest_path)
    feature_identity = read_json(identity_path)
    dev_pairs = sorted((dict(row) for row in manifest["pairs"]
                        if row.get("study_role") == "development"),
                       key=lambda row: int(row["presentation_order"]))
    if len(dev_pairs) != 6:
        raise ValueError("the frozen synthetic development manifest must contain six pairs")
    item_rows_all = {row["item_id"]: row for row in manifest["items"]}
    selected_ids = sorted({item_id for row in dev_pairs
                           for item_id in (row["left_item_id"], row["right_item_id"])})
    if len(selected_ids) != 12:
        raise ValueError("A-II-1 expects the twelve development items and excludes held-out items")
    feature_rows = {row["item_id"]: row for row in feature_manifest["items"]}
    items: dict[str, annotator.VisibleItem] = {}
    tokens: dict[str, np.ndarray] = {}
    masks: dict[str, np.ndarray] = {}
    hashes = []
    for item_id in selected_ids:
        row = item_rows_all[item_id]
        image_path = Path(row["synthetic_path"])
        if core.sha256_file(image_path) != row["image_sha256"]:
            raise ValueError(f"synthetic image SHA mismatch for {item_id}")
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").copy()
        if image.size != (int(row["width"]), int(row["height"])):
            raise ValueError(f"synthetic image dimensions changed for {item_id}")
        items[item_id] = annotator.VisibleItem(
            item_id=item_id, object_group_id=str(row["object_group_id"]), image=image,
            image_sha256=str(row["image_sha256"]), role="development",
        )
        feature_row = feature_rows[item_id]
        feature_path = source_run / "features" / f"{item_id}.npz"
        if core.sha256_file(feature_path) != feature_row["feature_sha256"]:
            raise ValueError(f"cached synthetic feature SHA mismatch for {item_id}")
        with np.load(feature_path, allow_pickle=False) as data:
            token = np.asarray(data["tokens"], dtype=np.float32)
            valid = np.asarray(data["valid_mask"], dtype=bool)
        if token.shape != (1024, 1024) or valid.shape != (32, 32) or not np.isfinite(token).all():
            raise ValueError(f"cached synthetic token/mask shape invalid for {item_id}")
        tokens[item_id], masks[item_id] = token, valid
        hashes.append({"item_id": item_id, "image_sha256": row["image_sha256"],
                       "feature_sha256": feature_row["feature_sha256"]})
    return items, dev_pairs, tokens, masks, {
        "source_manifest_sha256": core.sha256_file(manifest_path),
        "feature_manifest_sha256": core.sha256_file(feature_manifest_path),
        "feature_identity_sha256": core.sha256_file(identity_path),
        "feature_identity": feature_identity,
        "development_item_hashes": hashes,
        "held_out_item_files_opened": 0,
        "truth_files_opened": 0,
    }


def _queue_from_pairs(dev_pairs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    events: list[dict[str, Any]] = []
    queue: list[dict[str, Any]] = []
    unique_by_source: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(dev_pairs, start=1):
        logical_id = f"gui-event-{index:03d}"
        presentation_order = index if index == 1 else index + 1
        pair = {
            "pair_id": logical_id, "logical_event_id": logical_id,
            "presentation_order": presentation_order, "presentation_kind": "FIRST",
            "left_item_id": raw["left_item_id"], "right_item_id": raw["right_item_id"],
            "left_object_group_id": raw["left_object_group_id"],
            "right_object_group_id": raw["right_object_group_id"], "revision": 0,
        }
        queue.append(pair)
        unique_by_source[str(raw["pair_id"])] = pair
        event_id = f"{logical_id}_r00"
        events.append({
            "event_id": event_id, "logical_event_id": logical_id, "pair_id": logical_id,
            "revision": 0, "presentation_order": presentation_order,
            "answer_file": f"events/{event_id}.json",
        })
    # A single blinded duplicate display follows the first event. It is not a gateway event.
    first = queue[0]
    repeat = {
        "pair_id": "gui-repeat-001", "logical_event_id": first["logical_event_id"],
        "presentation_order": 2, "presentation_kind": "REPEAT",
        "left_item_id": first["right_item_id"], "right_item_id": first["left_item_id"],
        "left_object_group_id": first["right_object_group_id"],
        "right_object_group_id": first["left_object_group_id"], "revision": 0,
    }
    queue.insert(1, repeat)
    return queue, events


def prepare_run(source_run: Path, run_dir: Path) -> dict[str, Any]:
    if core.sha256_file(CONTRACT) != CONTRACT_SHA256:
        raise RuntimeError("A-II-1 contract SHA mismatch")
    run_dir = run_dir.resolve()
    _require_ignored(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    items, dev_pairs, tokens, masks, input_identity = _load_development_inputs(source_run)
    queue, events = _queue_from_pairs(dev_pairs)
    gateway_dir = run_dir / "answer_gateway"
    (gateway_dir / "events").mkdir(parents=True, exist_ok=True)
    identity_path = run_dir / "run_identity.json"
    source_hashes = {
        name: core.sha256_file(Path(__file__).with_name(name))
        for name in ("annotator.py", "feedback_core.py", "r1_answer_gateway.py",
                     "r1_gui_session.py", "r1_gui_validation.py")
        if Path(__file__).with_name(name).exists()
    }
    if identity_path.exists():
        existing = read_json(identity_path)
        if existing.get("contract_sha256") != CONTRACT_SHA256 or existing.get("inputs") != input_identity:
            raise RuntimeError("existing A-II-1 run does not match the frozen contract or cache")
        if existing.get("source_sha256") != source_hashes:
            raise RuntimeError("A-II-1 implementation bytes changed after this run began")
        queue_path = run_dir / "gui_queue.json"
        if not queue_path.is_file() or not (gateway_dir / "event_schedule.json").is_file():
            raise RuntimeError("existing A-II-1 run is missing its frozen queue/schedule")
        model, pointer = core.load_current_state(run_dir)
        response = _rpc(run_dir, {"op": "Reveal", "event_id": "not-a-registered-event",
                                 "prediction_seal": "0" * 64})
        if response.get("status") != "wrong_event":
            raise RuntimeError("existing R1 gateway state could not be checked")
        return {"run_dir": str(run_dir), "queue_pairs": len(read_json(queue_path)["pairs"]),
                "unique_events": 6, "repeat_presentations": 1, "items_loaded": len(items),
                "features_loaded": len(tokens), "truth_files_opened": 0,
                "current_state_digest": pointer["state_digest"],
                "current_model_event_count": len(model.event_ids),
                "contract_sha256": CONTRACT_SHA256,
                "feature_identity_sha256": input_identity["feature_identity_sha256"],
                "resumed_existing_run": True}
    schedule = {
        "schema": "a_ii_0_r1.event_schedule.v1", "contract_sha256": CONTRACT_SHA256,
        "queue_kind": "A-II-1 synthetic GUI; current interaction only",
        "events": events,
    }
    write_once(gateway_dir / "event_schedule_initial.json", schedule)
    write_once(gateway_dir / "event_schedule.json", schedule)
    write_once(run_dir / "gui_queue.json", {
        "schema": "a_ii_1.synthetic_gui_queue.v1", "pairs": queue,
        "unique_event_count": len(events), "repeat_presentation_count": 1,
    })
    initial_model, pointer = core.load_current_state(run_dir)
    if initial_model.event_ids:
        raise RuntimeError("A-II-1 must start from an empty, independent Ridge state")
    identity = {
        "schema": "a_ii_1.run_identity.v1", "baseline_commit": _git_identity()["head"],
        "git": _git_identity(), "contract_sha256": CONTRACT_SHA256,
        "python_executable": sys.executable, "python_version": sys.version,
        "torch_interpreter_expected": r"D:\anaconda3\envs\torch\python.exe",
        "source_run_local_only": str(source_run.resolve()),
        "inputs": input_identity, "initial_state_digest": pointer["state_digest"],
        "initial_model_event_count": 0, "schedule_sha256": core.sha256_file(gateway_dir / "event_schedule.json"),
        "source_sha256": source_hashes,
        "started_utc": utc_now(),
    }
    write_once(identity_path, identity)
    # Initialize the R1 gateway state before any GUI input can be submitted.
    completed = subprocess.run(
        [sys.executable, str(GATEWAY_SCRIPT), "--run-dir", str(run_dir), "--rpc"],
        input=json.dumps({"op": "Reveal", "event_id": "not-a-registered-event", "prediction_seal": "0" * 64}),
        text=True, capture_output=True, check=False, timeout=30,
    )
    if completed.returncode not in (0, 2) or not (gateway_dir / "gateway_state.json").is_file():
        raise RuntimeError("R1 gateway state could not be initialized")
    return {"run_dir": str(run_dir), "queue_pairs": len(queue),
            "unique_events": len(events), "repeat_presentations": 1,
            "items_loaded": len(items), "features_loaded": len(tokens),
            "truth_files_opened": 0, "initial_state_digest": pointer["state_digest"],
            "contract_sha256": CONTRACT_SHA256,
            "feature_identity_sha256": input_identity["feature_identity_sha256"]}


class R1AnnotationApp(annotator.AnnotationApp):
    """Existing GUI with seal-before-reveal and R1-only event submission."""

    def __init__(self, run_dir: Path, items, pairs, tokens, masks, *, root: tk.Tk | None = None,
                 failpoint: str | None = None):
        self.test_failpoint = failpoint
        self.last_gui_relations: dict[str, np.ndarray | None] = {}
        super().__init__(run_dir, items, pairs, tokens, masks, root=root)
        self.root.title("A-II-1 合成双图比较与事件隔离验收")
        self.void_button = ttk.Button(self.pair_frame, text="作废未提交封存并创建新版本",
                                      command=self.void_unsubmitted_seal)
        self.void_button.grid(row=18, column=0, sticky="w", pady=(4, 0))
        state_path = self.run_dir / "gui_session.json"
        if state_path.exists():
            state = read_json(state_path)
            if state.get("phase") == "pair":
                pair_id = state.get("pair_id")
                index = next((i for i, row in enumerate(self.pairs) if row["pair_id"] == pair_id), None)
                if index is not None:
                    self._show_pair(index)
                    if (self.run_dir / "commit_receipts" / f"{self._event_id(self.current_pair)}.json").is_file() \
                            and not (self.run_dir / "pair_annotations" / f"{self._pair_stem(self.current_pair)}.json").is_file():
                        self._recover_unacked(self.current_pair)
        self._sync_pair_controls()

    def _schedule(self) -> dict[str, Any]:
        return read_json(self.run_dir / "answer_gateway" / "event_schedule.json")

    def _gateway_state(self) -> dict[str, Any]:
        path = self.run_dir / "answer_gateway" / "gateway_state.json"
        return read_json(path) if path.exists() else {"next_index": 0, "pending": None, "acked": []}

    def _scheduled_index(self, logical_id: str) -> int:
        return next((i for i, row in enumerate(self._schedule()["events"])
                     if row.get("logical_event_id", row["pair_id"]) == logical_id), -1)

    def _schedule_event(self, logical_id: str) -> dict[str, Any] | None:
        return next((row for row in self._schedule()["events"]
                     if row.get("logical_event_id", row["pair_id"]) == logical_id), None)

    def _event_id(self, pair: dict[str, Any]) -> str:
        return f"{pair['logical_event_id']}_r{int(pair.get('revision', 0)):02d}"

    def _pair_stem(self, pair: dict[str, Any]) -> str:
        return f"{pair['pair_id']}_r{int(pair.get('revision', 0)):02d}"

    def _read_pair_input(self, pair: dict[str, Any]) -> dict[str, Any] | None:
        exact = self.run_dir / "pair_inputs" / f"{self._pair_stem(pair)}.json"
        return read_json(exact) if exact.is_file() else None

    def _read_pair_feedback(self, pair: dict[str, Any]) -> dict[str, Any] | None:
        exact = self.run_dir / "feedback" / f"{self._pair_stem(pair)}.json"
        return read_json(exact) if exact.is_file() else None

    def _pair_input_value(self, pair: dict[str, Any]) -> dict[str, Any]:
        value = super()._pair_input_value(pair)
        value["logical_event_id"] = str(pair["logical_event_id"])
        value["source_protocol"] = "A-II-1 current GUI input; synthetic-only"
        return value

    def _relation(self, item: annotator.VisibleItem, point: dict[str, Any] | None):
        value, valid = super()._relation(item, point)
        self.last_gui_relations[item.item_id] = None if value is None else np.asarray(value).copy()
        return value, valid

    def _show_pair(self, index: int) -> None:
        if not 0 <= index < len(self.pairs):
            return
        if self.phase == "pair" and index != self.pair_cursor and self.current_pair is not None:
            current = self.current_pair
            current_feedback = self._read_pair_feedback(current)
            current_seal = self.run_dir / "predictions" / f"{self._pair_stem(current)}.json"
            if (current.get("presentation_kind") != "REPEAT" and current_feedback is None
                    and current_seal.is_file()
                    and self._scheduled_index(str(current["logical_event_id"])) == int(self._gateway_state()["next_index"])):
                messagebox.showinfo("当前事件尚未完成", "请先提交当前比较，或显式作废未提交封存。", parent=self.root)
                return
        pair = self.pairs[index]
        if pair.get("presentation_kind") != "REPEAT":
            event = self._schedule_event(str(pair["logical_event_id"]))
            if event is not None:
                pair["revision"] = int(event["revision"])
                if pair["revision"] > 0:
                    current_stem = self._pair_stem(pair)
                    current_input = self.run_dir / "pair_inputs" / f"{current_stem}.json"
                    draft_path = self.run_dir / "pair_drafts" / f"{pair['pair_id']}.json"
                    previous_stem = f"{pair['pair_id']}_r{int(pair['revision']) - 1:02d}"
                    previous_input = self.run_dir / "pair_inputs" / f"{previous_stem}.json"
                    if not current_input.exists() and not draft_path.exists() and previous_input.exists():
                        previous = read_json(previous_input)
                        core.atomic_json(draft_path, {
                            "left_reference_texture_visible": previous["left_reference_texture_visible"],
                            "right_reference_texture_visible": previous["right_reference_texture_visible"],
                            "left_point_xy_px": previous["left_point_xy_px"],
                            "right_point_xy_px": previous["right_point_xy_px"],
                            "saved_utc": utc_now(), "draft_version": 1,
                            "source_voided_revision": int(pair["revision"]) - 1,
                            "recovered_from_voided_input": True,
                        })
        super()._show_pair(index)
        if pair.get("presentation_kind") != "REPEAT" and self.current_pair is not None:
            draft_path = self.run_dir / "submission_drafts" / f"{self._event_id(self.current_pair)}.json"
            if draft_path.is_file() and self._read_pair_feedback(self.current_pair) is None:
                draft = read_json(draft_path)
                self.comparison_var.set(draft["comparison"])
                self.comparison_confidence_var.set(draft["confidence"])
                annotator._set_text(self.explanation, draft["explanation_raw"])
        self._persist_cursor()
        self._sync_pair_controls()

    def _persist_cursor(self) -> None:
        if not hasattr(self, "current_pair") or self.current_pair is None:
            return
        core.atomic_json(self.run_dir / "gui_session.json", {
            "schema": "a_ii_1.gui_session.v1", "phase": self.phase,
            "queue_index": int(self.pair_cursor), "pair_id": self.current_pair["pair_id"],
            "logical_event_id": self.current_pair["logical_event_id"],
            "revision": int(self.current_pair.get("revision", 0)), "saved_utc": utc_now(),
        })

    def _sync_pair_controls(self) -> None:
        if self.phase != "pair" or self.current_pair is None or not hasattr(self, "void_button"):
            return
        pair = self.current_pair
        stem = self._pair_stem(pair)
        seal_path = self.run_dir / "predictions" / f"{stem}.json"
        feedback_path = self.run_dir / "feedback" / f"{stem}.json"
        sealed, committed = seal_path.is_file(), feedback_path.is_file()
        repeat = pair.get("presentation_kind") == "REPEAT"
        if repeat:
            schedulable = self._gateway_state()["next_index"] > self._scheduled_index(str(pair["logical_event_id"]))
        else:
            schedulable = self._scheduled_index(str(pair["logical_event_id"])) == int(self._gateway_state()["next_index"])
        editable = not sealed
        for widget in (self.left_view.point_button, self.left_view.clear_button,
                       self.right_view.point_button, self.right_view.clear_button):
            widget.state(["!disabled"] if editable else ["disabled"])
        self.left_visibility_combo.state(["!disabled"] if editable else ["disabled"])
        self.right_visibility_combo.state(["!disabled"] if editable else ["disabled"])
        self.seal_button.state(["!disabled"] if (not sealed and schedulable) else ["disabled"])
        event_id = self._event_id(pair)
        answer_saved = (not repeat and (self.run_dir / "answer_gateway" / "events" / f"{event_id}.json").is_file())
        controls_open = sealed and not committed and (repeat or schedulable)
        for button in self.comparison_buttons:
            button.state(["!disabled"] if controls_open and not answer_saved else ["disabled"])
        self.comparison_confidence.state(["!disabled"] if controls_open and not answer_saved else ["disabled"])
        self.save_pair_button.state(["!disabled"] if controls_open else ["disabled"])
        voidable = (sealed and not committed and not repeat
                    and not (self.run_dir / "answer_gateway" / "events" / f"{self._event_id(pair)}.json").exists()
                    and not (self.run_dir / "reveal_receipts" / f"{self._event_id(pair)}.json").exists()
                    and not (self.run_dir / "commit_receipts" / f"{self._event_id(pair)}.json").exists())
        self.void_button.state(["!disabled"] if voidable else ["disabled"])
        self.revise_pair_button.state(["disabled"])

    def seal_pair(self) -> bool:
        pair = self.current_pair or self.pairs[self.pair_cursor]
        if pair.get("presentation_kind") != "REPEAT":
            event = self._schedule_event(str(pair["logical_event_id"]))
            state = self._gateway_state()
            idx = self._scheduled_index(str(pair["logical_event_id"]))
            if event is None or idx != int(state["next_index"]) or event["event_id"] != self._event_id(pair):
                messagebox.showerror("事件顺序错误", "当前事件不在反馈带的下一个合法位置。", parent=self.root)
                return False
        result = super().seal_pair()
        if result:
            self._persist_cursor()
            self._sync_pair_controls()
        return result

    def void_unsubmitted_seal(self, reason: str | None = None) -> bool:
        pair = self.current_pair or self.pairs[self.pair_cursor]
        if pair.get("presentation_kind") == "REPEAT":
            return False
        if reason is None:
            reason = simpledialog.askstring("作废未提交封存", "请说明作废原因；旧封条会保留。", parent=self.root)
        if not reason or not reason.strip():
            return False
        event_id = self._event_id(pair)
        seal_path = self.run_dir / "predictions" / f"{self._pair_stem(pair)}.json"
        answer_path = self.run_dir / "answer_gateway" / "events" / f"{event_id}.json"
        state = self._gateway_state()
        idx = self._scheduled_index(str(pair["logical_event_id"]))
        if (not seal_path.is_file() or answer_path.exists()
                or (self.run_dir / "reveal_receipts" / f"{event_id}.json").exists()
                or (self.run_dir / "commit_receipts" / f"{event_id}.json").exists()
                or idx != int(state["next_index"]) or state.get("pending") is not None):
            messagebox.showerror("不能作废", "提交或揭示已开始，或该封存不是当前事件。", parent=self.root)
            return False
        old_seal_sha = core.sha256_file(seal_path)
        void_record = {
            "schema": "a_ii_1.voided_revision.v1", "logical_event_id": pair["logical_event_id"],
            "event_id": event_id, "pair_id": pair["pair_id"],
            "source_revision": int(pair.get("revision", 0)), "prediction_seal_sha256": old_seal_sha,
            "reason": reason.strip(), "voided_utc": utc_now(),
            "answer_submitted": False, "learner_update": False,
        }
        void_path = self.run_dir / "void_receipts" / f"{event_id}.json"
        if void_path.exists():
            prior_void = read_json(void_path)
            if any(prior_void.get(field) != void_record.get(field)
                   for field in ("logical_event_id", "event_id", "pair_id", "source_revision",
                                 "prediction_seal_sha256", "reason", "answer_submitted", "learner_update")):
                raise ValueError("existing void receipt does not match this explicit revision request")
            void_record = prior_void
        else:
            write_once(void_path, void_record)
        schedule_path = self.run_dir / "answer_gateway" / "event_schedule.json"
        schedule = read_json(schedule_path)
        event_row = schedule["events"][idx]
        if event_row["event_id"] != event_id:
            raise RuntimeError("active schedule no longer points to the revision being voided")
        revision = int(pair.get("revision", 0)) + 1
        new_event_id = f"{pair['logical_event_id']}_r{revision:02d}"
        event_row.update({"event_id": new_event_id, "revision": revision,
                          "answer_file": f"events/{new_event_id}.json"})
        schedule["revision_parent_event_id"] = event_id
        schedule["revision_reason_sha256"] = core.sha256_bytes(reason.strip().encode("utf-8"))
        schedule_snapshot = self.run_dir / "answer_gateway" / f"event_schedule_revision_{revision:02d}.json"
        write_once(schedule_snapshot, schedule)
        core.atomic_json(schedule_path, schedule)
        pair["revision"] = revision
        self.pairs[self.pair_cursor]["revision"] = revision
        core.atomic_json(self.run_dir / "pair_drafts" / f"{pair['pair_id']}.json", {
            "left_reference_texture_visible": self.left_visibility_var.get(),
            "right_reference_texture_visible": self.right_visibility_var.get(),
            "left_point_xy_px": list(self.left_view.point_px) if self.left_view.point_px else None,
            "right_point_xy_px": list(self.right_view.point_px) if self.right_view.point_px else None,
            "saved_utc": utc_now(), "draft_version": 1,
            "source_voided_revision": int(pair.get("revision", 0)) - 1,
        })
        self.current_pair = pair
        self._show_pair(self.pair_cursor)
        self._sync_pair_controls()
        return True

    def save_pair_feedback(self) -> bool:
        pair = self.current_pair or dict(self.pairs[self.pair_cursor])
        comparison = self.comparison_var.get()
        confidence = self.comparison_confidence_var.get()
        if comparison not in {*core.COMPARISON_Q, "unjudgeable"} or confidence not in {"high", "medium", "low"}:
            return False
        pair_input = self._read_pair_input(pair)
        if pair_input is None:
            messagebox.showerror("缺少预测封存", "先封存当前输入，再提交比较反馈。", parent=self.root)
            return False
        if pair.get("presentation_kind") == "REPEAT":
            return self._save_repeat(pair, pair_input, comparison, confidence)
        return self._submit_event(pair, pair_input, comparison, confidence)

    def _save_repeat(self, pair: dict[str, Any], pair_input: dict[str, Any],
                     comparison: str, confidence: str) -> bool:
        before, _pointer = core.load_current_state(self.run_dir)
        path = self.run_dir / "blind_repeats" / f"{self._pair_stem(pair)}.json"
        record = {
            "schema": "a_ii_1.blind_repeat_record.v1", "presentation_id": pair["pair_id"],
            "logical_event_id": pair["logical_event_id"], "revision": int(pair.get("revision", 0)),
            "comparison": comparison, "confidence": confidence,
            "explanation_raw": annotator._text(self.explanation),
            "pair_input_sha256": core.sha256_bytes(core.stable_json_bytes(pair_input)),
            "saved_utc": utc_now(), "learner_update": False,
        }
        write_once(path, record)
        write_once(self.run_dir / "feedback" / f"{self._pair_stem(pair)}.json", {
            "schema": "a_ii_1.blind_repeat_feedback.v1", **record,
        })
        after, _pointer = core.load_current_state(self.run_dir)
        if after.digest() != before.digest():
            raise RuntimeError("blind repeat changed the Ridge state")
        self._sync_pair_controls()
        return True

    def _submit_event(self, pair: dict[str, Any], pair_input: dict[str, Any],
                      comparison: str, confidence: str) -> bool:
        logical_id = str(pair["logical_event_id"])
        event_id = self._event_id(pair)
        schedule = self._schedule()
        event_idx = next((i for i, row in enumerate(schedule["events"])
                          if row["event_id"] == event_id), -1)
        if event_idx < 0 or event_idx != int(self._gateway_state()["next_index"]):
            return False
        pred_path = self.run_dir / "predictions" / f"{self._pair_stem(pair)}.json"
        if not pred_path.is_file():
            return False
        seal_sha = core.sha256_file(pred_path)
        answer_path = self.run_dir / "answer_gateway" / str(schedule["events"][event_idx]["answer_file"])
        draft_path = self.run_dir / "submission_drafts" / f"{event_id}.json"
        draft = {
            "schema": "a_ii_1.current_gui_submission_draft.v1", "event_id": event_id,
            "logical_event_id": logical_id, "prediction_seal_sha256": seal_sha,
            "comparison": comparison, "confidence": confidence,
            "explanation_raw": annotator._text(self.explanation),
            "elapsed_seconds": round(time.monotonic() - self.started, 3), "saved_utc": utc_now(),
        }
        if draft_path.exists():
            stored_draft = read_json(draft_path)
            if stored_draft["comparison"] != comparison:
                messagebox.showerror("答案已提交", "当前事件已有不可变答案，不能更改。", parent=self.root)
                return False
            draft = stored_draft
        else:
            write_once(draft_path, draft)
        answer = {"schema": "a_ii_0_r1.current_event_answer.v1",
                  "event_id": event_id, "comparison": str(draft["comparison"])}
        write_once(answer_path, answer)
        if self.test_failpoint == "after_answer_file":
            self.test_failpoint = None
            raise RuntimeError("injected test interruption after current GUI answer write")
        response = _rpc(self.run_dir, {"op": "Reveal", "event_id": event_id,
                                       "prediction_seal": seal_sha})
        if response.get("status") == "already_committed":
            return self._recover_ack_and_finalize(pair, pair_input, event_id, seal_sha, draft)
        if not response.get("ok") or response.get("status") != "revealed" or response.get("comparison") != answer["comparison"]:
            messagebox.showerror("反馈网关拒绝", str(response), parent=self.root)
            return False
        seal, z_left, z_right, difference = load_sealed_features(
            self.run_dir, str(pair["pair_id"]), int(pair.get("revision", 0)))
        feature_path = self.run_dir / seal["feature_bundle"]
        accepted, q_value, skip_reason = core.valid_feedback(
            str(answer["comparison"]), pair_input["left_reference_texture_visible"],
            pair_input["right_reference_texture_visible"], bool(seal["left_region_valid"]),
            bool(seal["right_region_valid"]),
        )
        reveal_record = {
            "schema": "a_ii_1.gui_reveal_receipt.v1", "event_id": event_id,
            "logical_event_id": logical_id, "prediction_seal_sha256": seal_sha,
            "comparison": answer["comparison"], "accepted": accepted,
            "q": q_value, "skip_reason": skip_reason, "learner_fields_only": ["logical_event_id", "difference", "q"],
            "confidence_or_note_used": False,
        }
        write_once(self.run_dir / "reveal_receipts" / f"{event_id}.json", reveal_record)
        if self.test_failpoint == "after_reveal":
            self.test_failpoint = None
            raise RuntimeError("injected test interruption after gateway reveal receipt")
        commit_path = self.run_dir / "commit_receipts" / f"{event_id}.json"
        if commit_path.exists():
            commit = read_json(commit_path)
            self._verify_commit_identity(commit, logical_id, event_id, seal_sha, feature_path)
        else:
            model, pointer = core.load_current_state(self.run_dir)
            if seal.get("state_before_digest") != pointer["state_digest"] and logical_id not in model.event_ids:
                raise ValueError("current learner state differs from the pre-feedback prediction seal")
            if accepted:
                if logical_id in model.event_ids:
                    pos = model.event_ids.index(logical_id)
                    if model.targets[pos] != q_value or not np.allclose(model.D[pos], difference, atol=2e-7, rtol=1e-6):
                        raise ValueError("logical event already exists with different target or feature row")
                else:
                    model.observe(logical_id, difference, int(q_value))
                    pointer = core.save_state(self.run_dir, model)
            state_digest = model.digest()
            commit = {
                "schema": "a_ii_1.gui_event_commit_receipt.v1", "event_id": event_id,
                "logical_event_id": logical_id, "revision": int(pair.get("revision", 0)),
                "prediction_seal_sha256": seal_sha,
                "source_pair_feature_sha256": core.sha256_file(feature_path),
                "accepted": accepted, "q": q_value, "skip_reason": skip_reason,
                "state_digest": state_digest, "state_file": pointer["state_file"],
            }
            write_once(commit_path, commit)
        if self.test_failpoint == "after_commit_before_ack":
            self.test_failpoint = None
            raise RuntimeError("injected test interruption after state/receipt commit before gateway Ack")
        self._ack_and_finalize(pair, pair_input, event_id, seal_sha, commit, draft)
        return True

    @staticmethod
    def _verify_commit_identity(commit: dict[str, Any], logical_id: str, event_id: str,
                                seal_sha: str, feature_path: Path) -> None:
        if (commit.get("logical_event_id") != logical_id or commit.get("event_id") != event_id
                or commit.get("prediction_seal_sha256") != seal_sha
                or commit.get("source_pair_feature_sha256") != core.sha256_file(feature_path)):
            raise ValueError("existing event commit receipt does not match this sealed GUI event")

    def _ack_and_finalize(self, pair: dict[str, Any], pair_input: dict[str, Any], event_id: str,
                          seal_sha: str, commit: dict[str, Any], draft: dict[str, Any]) -> None:
        commit_path = self.run_dir / "commit_receipts" / f"{event_id}.json"
        if core.sha256_file(commit_path) != core.sha256_bytes(core.stable_json_bytes(commit)):
            raise ValueError("commit receipt file differs from the verified receipt")
        ack = _rpc(self.run_dir, {"op": "Ack", "event_id": event_id,
                                  "prediction_seal": seal_sha,
                                  "commit_receipt_sha256": core.sha256_file(commit_path)})
        if not ack.get("ok"):
            raise RuntimeError(f"R1 gateway did not acknowledge the committed event: {ack}")
        feedback = {
            "schema": "a_ii_1.gui_feedback_record.v1", "event_id": event_id,
            "logical_event_id": pair["logical_event_id"], "revision": int(pair.get("revision", 0)),
            "comparison": draft["comparison"], "confidence": draft["confidence"],
            "explanation_raw": draft["explanation_raw"], "accepted": commit["accepted"],
            "q": commit["q"], "skip_reason": commit["skip_reason"],
            "prediction_seal_sha256": seal_sha, "commit_receipt_sha256": core.sha256_file(commit_path),
            "state_digest": commit["state_digest"], "blind_repeat_weight": 0,
            "feedback_cost_status": "synthetic GUI automation; not a human annotation",
        }
        write_once(self.run_dir / "feedback" / f"{self._pair_stem(pair)}.json", feedback)
        pair_record = {
            "schema": "a_ii_1.pair_annotation.v1", **pair_input,
            "comparison": draft["comparison"], "comparison_confidence": draft["confidence"],
            "explanation_raw": draft["explanation_raw"],
            "elapsed_seconds": draft["elapsed_seconds"],
            "prediction_seal_sha256": seal_sha,
            "feedback_cost_status": "synthetic GUI automation; not a human annotation",
        }
        write_once(self.run_dir / "pair_annotations" / f"{self._pair_stem(pair)}.json", pair_record)
        self.comparison_var.set(draft["comparison"])
        self.comparison_confidence_var.set(draft["confidence"])
        annotator._set_text(self.explanation, draft["explanation_raw"])
        self._sync_pair_controls()
        self._persist_cursor()

    def _recover_ack_and_finalize(self, pair: dict[str, Any], pair_input: dict[str, Any],
                                  event_id: str, seal_sha: str, draft: dict[str, Any]) -> bool:
        commit_path = self.run_dir / "commit_receipts" / f"{event_id}.json"
        if not commit_path.is_file():
            raise RuntimeError("gateway says already committed but local commit receipt is absent")
        commit = read_json(commit_path)
        feature_path = self.run_dir / "pair_features" / f"{self._pair_stem(pair)}.npz"
        self._verify_commit_identity(commit, str(pair["logical_event_id"]), event_id, seal_sha, feature_path)
        self._ack_and_finalize(pair, pair_input, event_id, seal_sha, commit, draft)
        return True

    def _recover_unacked(self, pair: dict[str, Any]) -> bool:
        event_id = self._event_id(pair)
        commit_path = self.run_dir / "commit_receipts" / f"{event_id}.json"
        if not commit_path.is_file():
            return False
        seal_path = self.run_dir / "predictions" / f"{self._pair_stem(pair)}.json"
        seal_sha = core.sha256_file(seal_path)
        draft = read_json(self.run_dir / "submission_drafts" / f"{event_id}.json")
        input_value = read_json(self.run_dir / "pair_inputs" / f"{self._pair_stem(pair)}.json")
        commit = read_json(commit_path)
        feature_path = self.run_dir / "pair_features" / f"{self._pair_stem(pair)}.npz"
        self._verify_commit_identity(commit, str(pair["logical_event_id"]), event_id, seal_sha, feature_path)
        self._ack_and_finalize(pair, input_value, event_id, seal_sha, commit, draft)
        return True

    def begin_pair_revision(self) -> None:
        messagebox.showinfo("已提交事件不可修订", "反馈揭示或状态提交后不允许普通改点。请由研究负责人另行设计历史前缀重放。", parent=self.root)

    def close(self) -> None:
        self._persist_cursor()
        super().close()


def load_gui_fixture(source_run: Path, run_dir: Path):
    items, dev_pairs, tokens, masks, _identity = _load_development_inputs(source_run)
    queue_path = run_dir / "gui_queue.json"
    if not queue_path.is_file():
        prepare_run(source_run, run_dir)
    queue = read_json(queue_path)["pairs"]
    return items, queue, tokens, masks


def launch(source_run: Path, run_dir: Path) -> None:
    items, queue, tokens, masks = load_gui_fixture(source_run, run_dir)
    root = tk.Tk()
    app = R1AnnotationApp(run_dir, items, queue, tokens, masks, root=root)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()


def main() -> int:
    parser = argparse.ArgumentParser(description="A-II-1 synthetic-only R1-integrated two-image GUI")
    parser.add_argument("--source-run", type=Path, required=True,
                        help="local-only R0 synthetic run containing the frozen images and cached DINOv2 tokens")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    print(json.dumps(prepare_run(args.source_run, args.run_dir), ensure_ascii=False, indent=2))
    launch(args.source_run, args.run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
