"""Five-view group-atomic replay harness used by the CPU synthetic fixture.

The harness consumes an already frozen event sequence and Binary feedback
tape.  It has no active-query policy and no data loader.  A production reader
must provide these inputs only after its own identity/permission gate passes.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any, Mapping, Sequence

import numpy as np

from .core import (CandidateTemplate, CorrectionMemory, EvidenceAdmissionAdapter,
                   RichEvidence, canonical_sha256)


BRANCHES = ("B0", "B1", "B2")
NORMAL_STATE_SHA256 = hashlib.sha256(b"synthetic-fixed-support-and-greedy-state").hexdigest()


@dataclass(frozen=True)
class OnlineView:
    event_id: str
    source_group: str
    position: int
    camera_id: int
    threshold: float
    noncandidate_score: float
    patch_scores: tuple[float, ...]
    candidates: tuple[CandidateTemplate, ...]

    def __post_init__(self) -> None:
        if not self.event_id or not self.source_group:
            raise ValueError("event/group IDs are required")
        if self.camera_id not in (1, 2, 3, 4, 5):
            raise ValueError("Real-IAD camera IDs must be 1 through 5")
        if len(self.candidates) != 32 or len(self.patch_scores) != 32:
            raise ValueError("the inherited C0/C1 interface requires exactly 32 patches")
        if [c.patch_id for c in self.candidates] != list(range(32)):
            raise ValueError("synthetic Top-32 IDs must preserve their registered order")

    @property
    def c0_score(self) -> float:
        return float(max(float(self.noncandidate_score), max(map(float, self.patch_scores))))


@dataclass(frozen=True)
class EvaluatorOnly:
    event_id: str
    group_id: str
    label: int


@dataclass(frozen=True)
class FeedbackRecord:
    binary_label: int
    rich: RichEvidence | None = None

    def __post_init__(self) -> None:
        if isinstance(self.binary_label, bool) or self.binary_label not in (0, 1):
            raise ValueError("fixed tape contains only Binary 0/1")
        if self.binary_label == 0 and self.rich is not None:
            raise ValueError("Type/Mask must not be revealed for a Normal event")


class FixedTapeBroker:
    """Query-only broker: disclosure requires a durable group-seal digest."""
    def __init__(self, tape: Mapping[str, FeedbackRecord]):
        self._tape = dict(tape)
        self.disclosed: set[str] = set()
        self.seal_for_event: dict[str, str] = {}

    def disclose(self, event_id: str, *, seal_sha256: str) -> FeedbackRecord:
        if len(seal_sha256) != 64:
            raise RuntimeError("Binary reveal requires a valid completed group seal")
        if event_id not in self._tape:
            raise KeyError("event is not present in the frozen paid-feedback tape")
        if event_id in self.disclosed:
            raise RuntimeError("a tape event may be disclosed only once")
        record = self._tape[event_id]
        self.disclosed.add(event_id)
        self.seal_for_event[event_id] = seal_sha256
        return record


class GroupAtomicReplay:
    """Score all five views from pre-group snapshots, seal, then apply tape writes."""

    def __init__(self, *, tape: Mapping[str, FeedbackRecord], capacity: int = 1024):
        self.broker = FixedTapeBroker(tape)
        self.memories = {
            "B0": CorrectionMemory(capacity=capacity, enforce_address=False),
            "B1": CorrectionMemory(capacity=capacity, enforce_address=False),
            "B2": CorrectionMemory(capacity=capacity, enforce_address=True),
        }
        self.adapters = {branch: EvidenceAdmissionAdapter(branch=branch, memory=self.memories[branch])
                         for branch in BRANCHES}
        self.predictions: dict[str, list[dict[str, Any]]] = {branch: [] for branch in BRANCHES}
        self.group_seals: list[dict[str, Any]] = []
        self.evaluation: dict[str, list[dict[str, Any]]] | None = None
        self.update_seconds: dict[str, float] = {branch: 0.0 for branch in BRANCHES}
        self.score_seconds: dict[str, float] = {branch: 0.0 for branch in BRANCHES}
        self._next_position = 0
        self._seen_groups: set[str] = set()
        self._all_sealed = False

    @staticmethod
    def _score(memory: CorrectionMemory, event: OnlineView) -> dict[str, Any]:
        features = [candidate.feature for candidate in event.candidates]
        correction = memory.score(features, source_group=event.source_group,
                                  position=event.position)
        corrected = np.asarray(event.patch_scores, dtype=np.float32) + correction["delta"]
        score = max(float(event.noncandidate_score), float(corrected.max()))
        return {"event_id": event.event_id, "source_group": event.source_group,
                "position": int(event.position), "camera_id": int(event.camera_id),
                "score": float(score), "c0_score": float(event.c0_score),
                "threshold": float(event.threshold),
                "prediction": int(score >= float(event.threshold)),
                "state_sha256": memory.state_digest(),
                "normal_state_sha256": NORMAL_STATE_SHA256,
                "positive_contribution_max": float(np.max(correction["positive"], initial=0.0)),
                "negative_contribution_min": float(np.min(correction["negative"], initial=0.0)),
                "common_denominator_max": float(np.max(correction["denominator"], initial=0.0)),
                "counteraction_max": float(np.max(correction["counteraction"], initial=0.0)),
                "simultaneous_meaningful_patches": int(correction["simultaneous_meaningful"].sum()),
                "patch_delta": correction["delta"].astype(float).tolist(),
                "positive_numerator_by_patch": correction["positive_numerator"].astype(float).tolist(),
                "negative_numerator_by_patch": correction["negative_numerator"].astype(float).tolist(),
                "common_denominator_by_patch": correction["denominator"].astype(float).tolist(),
                "positive_contribution_by_patch": correction["positive"].astype(float).tolist(),
                "negative_contribution_by_patch": correction["negative"].astype(float).tolist(),
                "counteraction_by_patch": correction["counteraction"].astype(float).tolist(),
                "same_group_excluded_anchors": int(correction["same_group_excluded"]),
                "current_future_excluded_anchors": int(correction["current_future_excluded"])}

    def process_group(self, views: Sequence[OnlineView], *, group_index: int) -> None:
        if self._all_sealed:
            raise RuntimeError("no event may be appended after the final seal")
        if len(views) != 5 or [x.camera_id for x in views] != [1, 2, 3, 4, 5]:
            raise RuntimeError("one Real-IAD atomic unit is exactly cameras 1–5")
        group_ids = {x.source_group for x in views}
        if len(group_ids) != 1 or next(iter(group_ids)) in self._seen_groups:
            raise RuntimeError("source-group identity is inconsistent or repeated")
        group_id = next(iter(group_ids))
        if [x.position for x in views] != list(range(self._next_position, self._next_position + 5)):
            raise RuntimeError("event positions must be complete and contiguous")
        if len({x.event_id for x in views}) != 5:
            raise RuntimeError("group contains duplicate event IDs")

        before = {branch: self.memories[branch].state_digest() for branch in BRANCHES}
        group_rows: dict[str, list[dict[str, Any]]] = {branch: [] for branch in BRANCHES}
        for branch in BRANCHES:
            for event in views:
                started = time.perf_counter()
                row = self._score(self.memories[branch], event)
                self.score_seconds[branch] += time.perf_counter() - started
                if row["state_sha256"] != before[branch]:
                    raise RuntimeError("scoring mutated correction state before group seal")
                group_rows[branch].append(row)
            if self.memories[branch].state_digest() != before[branch]:
                raise RuntimeError("pre-seal prediction pass changed branch state")

        seal_payload = {
            branch: canonical_sha256(group_rows[branch]) for branch in BRANCHES
        }
        seal = canonical_sha256({"source_group": group_id, "group_index": int(group_index),
                                 "score_seals": seal_payload})
        self.group_seals.append({"source_group": group_id, "group_index": int(group_index),
                                 "branch_score_seals": seal_payload,
                                 "group_seal_sha256": seal,
                                 "status": "SEALED_BEFORE_FEEDBACK"})
        for branch in BRANCHES:
            self.predictions[branch].extend(group_rows[branch])

        # Only now may the fixed tape disclose paid Binary and optional rich fields.
        for event in views:
            if event.event_id not in self.broker._tape:
                continue
            feedback = self.broker.disclose(event.event_id, seal_sha256=seal)
            for branch in BRANCHES:
                rich = feedback.rich if branch in {"B1", "B2"} and feedback.binary_label == 1 else None
                started = time.perf_counter()
                self.adapters[branch].commit_queried_event(
                    event_id=event.event_id, source_group=event.source_group,
                    position=event.position, label=feedback.binary_label,
                    c0_score=event.c0_score, threshold=event.threshold,
                    candidates=event.candidates, rich=rich)
                self.update_seconds[branch] += time.perf_counter() - started
        self._seen_groups.add(group_id)
        self._next_position += 5

    def seal_final(self, expected_event_count: int) -> None:
        if self._next_position != int(expected_event_count):
            raise RuntimeError("final seal requires every event in the fixed prefix")
        if set(self.broker._tape) != self.broker.disclosed:
            raise RuntimeError("fixed Binary tape was not completely consumed")
        self._all_sealed = True

    def evaluate_after_all_seals(self, evaluator_rows: Sequence[EvaluatorOnly]) -> dict[str, list[dict[str, Any]]]:
        """Project labels only after every branch and source group has sealed."""
        if not self._all_sealed:
            raise RuntimeError("evaluator labels remain sealed until all branch predictions finish")
        truth = {row.event_id: row for row in evaluator_rows}
        if len(truth) != len(evaluator_rows):
            raise ValueError("evaluator identity contains duplicate event IDs")
        expected = {row["event_id"] for row in self.predictions["B0"]}
        if set(truth) != expected or any(row.label not in (0, 1) for row in evaluator_rows):
            raise ValueError("evaluator projection must exactly match the sealed event identities")
        group_ids = [seal["source_group"] for seal in self.group_seals]
        result: dict[str, list[dict[str, Any]]] = {branch: [] for branch in BRANCHES}
        for branch in BRANCHES:
            by_group: dict[str, list[dict[str, Any]]] = {}
            for row in self.predictions[branch]:
                by_group.setdefault(str(row["source_group"]), []).append(row)
            if list(by_group) != group_ids:
                raise RuntimeError("sealed group order and prediction grouping differ")
            for group_id in group_ids:
                rows = by_group[group_id]
                result[branch].append({
                    "source_group": group_id,
                    "group_score": max(float(row["score"]) for row in rows),
                    "group_threshold": max(float(row["threshold"]) for row in rows),
                    "group_label_evaluator_only": max(int(truth[row["event_id"]].label)
                                                       for row in rows),
                })
        self.evaluation = result
        return result

    def summary(self) -> dict[str, Any]:
        if not self._all_sealed or self.evaluation is None:
            raise RuntimeError("metrics require all prediction seals followed by evaluator projection")
        return {
            "event_count": self._next_position,
            "group_count": len(self.group_seals),
            "feedback_events": len(self.broker.disclosed),
            "group_seals": list(self.group_seals),
            "branches": {
                branch: {
                    "prediction_count": len(self.predictions[branch]),
                    "prediction_rows": list(self.predictions[branch]),
                    "group_evaluator_rows": list(self.evaluation[branch]),
                    "memory_anchor_count": len(self.memories[branch].anchors),
                    "memory_bytes_estimate": self.memories[branch].memory_bytes(),
                    "memory_state_sha256": self.memories[branch].state_digest(),
                    "normal_state_sha256": NORMAL_STATE_SHA256,
                    "score_seconds": self.score_seconds[branch],
                    "update_seconds": self.update_seconds[branch],
                    "admission": dict(self.adapters[branch].stats),
                    "consolidation": dict(self.memories[branch].counters),
                    "write_receipts": list(self.adapters[branch].write_receipts),
                    "retired_anchor_ids": list(self.memories[branch].retired_anchor_ids),
                }
                for branch in BRANCHES
            },
            "broker_disclosure_seals": dict(sorted(self.broker.seal_for_event.items())),
        }


def group_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int | None]:
    """Metrics over source groups, never treating views as independent units."""
    if not rows:
        return {"groups": 0, "auroc": None, "ap": None, "ber": None,
                "fpr": None, "fnr": None}
    y = np.asarray([int(r["group_label_evaluator_only"]) for r in rows], dtype=np.int64)
    score = np.asarray([float(r["group_score"]) for r in rows], dtype=np.float64)
    threshold = np.asarray([float(r["group_threshold"]) for r in rows], dtype=np.float64)
    pred = score >= threshold
    positives, negatives = y == 1, y == 0
    fpr = float(np.mean(pred[negatives])) if bool(negatives.any()) else None
    fnr = float(np.mean(~pred[positives])) if bool(positives.any()) else None
    ber = ((fpr + fnr) / 2.0) if fpr is not None and fnr is not None else None
    if bool(positives.any()) and bool(negatives.any()):
        comparisons = [(float(a > b) + 0.5 * float(a == b))
                       for a in score[positives] for b in score[negatives]]
        auroc = float(np.mean(comparisons))
    else:
        auroc = None
    order = np.argsort(-score, kind="stable")
    sorted_y = y[order]
    cumulative = np.cumsum(sorted_y)
    precision = cumulative / np.arange(1, len(y) + 1)
    ap = float(np.sum(precision * sorted_y) / max(int(positives.sum()), 1)) if bool(positives.any()) else None
    return {"groups": int(len(y)), "auroc": auroc, "ap": ap, "ber": ber,
            "fpr": fpr, "fnr": fnr}


def paired_group_differences(left: Sequence[Mapping[str, Any]],
                             right: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    left_by = {str(x["source_group"]): x for x in left}
    right_by = {str(x["source_group"]): x for x in right}
    if set(left_by) != set(right_by):
        raise ValueError("paired branch evaluation requires identical source groups")
    ids = sorted(left_by)
    return {"paired_groups": len(ids),
            "mean_score_difference": float(np.mean([
                float(right_by[k]["group_score"]) - float(left_by[k]["group_score"]) for k in ids])),
            "mean_correctness_difference": float(np.mean([
                int((float(right_by[k]["group_score"]) >= float(right_by[k]["group_threshold"]))
                    == bool(right_by[k]["group_label_evaluator_only"]))
                - int((float(left_by[k]["group_score"]) >= float(left_by[k]["group_threshold"]))
                      == bool(left_by[k]["group_label_evaluator_only"])) for k in ids]))}
