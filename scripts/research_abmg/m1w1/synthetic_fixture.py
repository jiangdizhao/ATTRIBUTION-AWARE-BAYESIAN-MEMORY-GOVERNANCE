"""Deterministic synthetic three-branch mechanism fixture; no dataset access."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .core import (CandidateTemplate, CorrectionMemory, EvidenceAdmissionAdapter,
                   RichEvidence, canonical_sha256)
from .runner import (BRANCHES, EvaluatorOnly, FeedbackRecord, GroupAtomicReplay,
                     OnlineView, group_metrics, paired_group_differences)


def _basis(index: int, *, dimension: int = 8) -> np.ndarray:
    x = np.zeros(dimension, dtype=np.float32)
    x[index] = 1.0
    return x


def _grid_coverage(top32_patch: int, top32_value: float) -> dict[int, float]:
    # Include substantial mask area outside the fixed Top-32 to ensure the
    # candidate gate never expands the model's registered candidate set.
    values = {i: 0.0 for i in range(28 * 28)}
    values[top32_patch] = float(top32_value)
    values[100] = float(1.0 - top32_value)
    return values


def build_fixture() -> tuple[list[tuple[OnlineView, ...]], list[EvaluatorOnly], dict[str, FeedbackRecord]]:
    groups: list[tuple[OnlineView, ...]] = []
    evaluator: list[EvaluatorOnly] = []
    tape: dict[str, FeedbackRecord] = {}
    group_labels = [1, 1, 0, 1, 0, 1, 0, 0]
    near_type_b = np.asarray([math.cos(0.04), math.sin(0.04), 0, 0, 0, 0, 0, 0], dtype=np.float32)
    for group_index, group_truth in enumerate(group_labels):
        group_key = f"synthetic-source-group-{group_index:03d}"
        group_id = canonical_sha256({"fixture": group_key})
        views = []
        for camera_id in range(1, 6):
            position = group_index * 5 + camera_id - 1
            event_id = canonical_sha256({"fixture_event": position, "group": group_id})
            # The two rich Defect events intentionally present near-identical
            # vectors with disjoint confirmed Types, exercising B2 only.
            vectors = [_basis(0), _basis(1), _basis(2)] + [_basis(3 + i % 5) for i in range(29)]
            admitted = [False] * 32
            if group_index == 0:
                vectors[0], vectors[1] = _basis(0), _basis(1)
                admitted[0] = admitted[1] = True
            elif group_index == 1:
                vectors[0], vectors[1] = _basis(1), near_type_b
                admitted[0] = admitted[1] = True
            elif group_truth:
                vectors[0], vectors[1] = _basis(0), near_type_b
                admitted[0] = admitted[1] = True
            else:
                vectors[0], vectors[1], vectors[2] = _basis(0), _basis(1), _basis(2)
                admitted[2] = True

            patch_scores = np.full(32, 0.04, dtype=np.float32)
            patch_scores[0] = 0.10 if group_truth else 0.08
            patch_scores[1] = 0.14 if group_index == 2 else 0.07
            patch_scores[2] = 0.06
            candidates = tuple(CandidateTemplate(
                patch_id=i, feature=tuple(map(float, vectors[i])),
                native_gate_passed=admitted[i], beta_abs=0.12,
                radius=0.10, kappa=1.0, d_n=0.18 if admitted[i] else 0.02)
                for i in range(32))
            online = OnlineView(
                event_id=event_id, source_group=group_id, position=position,
                camera_id=camera_id, threshold=0.20, noncandidate_score=0.12,
                patch_scores=tuple(map(float, patch_scores)), candidates=candidates)
            views.append(online)
            view_truth = int(group_truth and camera_id == 1)
            evaluator.append(EvaluatorOnly(event_id, group_id, view_truth))

            if position == 0:
                tape[event_id] = FeedbackRecord(1, RichEvidence(
                    mask_status="VALID", patch_coverage=_grid_coverage(0, 0.25),
                    type_revealed=True, defect_types=("scratch",),
                    patch_type_bindings={0: ("scratch",)}))
            elif position == 5:
                # A tiny but positive overlap remains eligible: no 50% gate.
                tape[event_id] = FeedbackRecord(1, RichEvidence(
                    mask_status="VALID", patch_coverage=_grid_coverage(1, 0.0001),
                    type_revealed=True, defect_types=("dent",),
                    patch_type_bindings={1: ("dent",)}))
            elif position == 10:
                tape[event_id] = FeedbackRecord(0)
        groups.append(tuple(views))
    return groups, evaluator, tape


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def run(output_dir: Path | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    groups, evaluator, tape = build_fixture()
    replay = GroupAtomicReplay(tape=tape, capacity=4)
    for index, views in enumerate(groups):
        replay.process_group(views, group_index=index)
    replay.seal_final(expected_event_count=40)
    group_rows = replay.evaluate_after_all_seals(evaluator)
    raw = replay.summary()
    metrics = {branch: group_metrics(group_rows[branch]) for branch in BRANCHES}
    last_rich_group = 1
    group_index_by_id = {views[0].source_group: i for i, views in enumerate(groups)}
    future_group_rows = {branch: [row for row in group_rows[branch]
                                  if group_index_by_id[row["source_group"]] > last_rich_group]
                         for branch in BRANCHES}
    unqueried_group_ids = {views[0].source_group for views in groups
                           if not any(view.event_id in tape for view in views)}
    unqueried_rows = {branch: [row for row in group_rows[branch]
                               if row["source_group"] in unqueried_group_ids]
                      for branch in BRANCHES}
    paired = {
        "B0_vs_B1": paired_group_differences(group_rows["B0"], group_rows["B1"]),
        "B1_vs_B2": paired_group_differences(group_rows["B1"], group_rows["B2"]),
    }
    result = {
        "schema": "abmg.m1w1.synthetic-mechanism-fixture.v1",
        "status": "SYNTHETIC_FIXTURE_PASS_NOT_REAL_DATA_EVIDENCE",
        "fixture_seed": 12022026,
        "source_group_count": len(groups),
        "view_count": len(evaluator),
        "query_tape_event_count": len(tape),
        "query_tape_sha256": canonical_sha256({k: {"label": v.binary_label,
            "rich": None if v.rich is None else {
                "mask_status": v.rich.mask_status,
                "coverage": dict(sorted((str(a), b) for a, b in v.rich.patch_coverage.items())),
                "types": list(v.rich.defect_types),
                "bindings": {str(a): list(b) for a, b in v.rich.patch_type_bindings.items()}}
            } for k, v in sorted(tape.items())}),
        "threshold_schedule": "shared fixed synthetic threshold=0.20",
        "normal_state_shared": True,
        "candidate_capacity": 4,
        "mask_positive_rule": "Top-32 patch coverage > 0; no high-coverage cutoff",
        "type_binding_rule": "explicit Type-to-patch binding only",
        "all_groups_sealed_before_evaluator_projection": True,
        "branch_metrics_source_group_units": metrics,
        "future_groups_after_last_rich_reveal": {
            branch: group_metrics(future_group_rows[branch]) for branch in BRANCHES},
        "unqueried_source_groups": {
            "count": len(unqueried_group_ids),
            "metrics": {branch: group_metrics(unqueried_rows[branch]) for branch in BRANCHES}},
        "paired_group_differences": paired,
        "branches": raw["branches"],
        "group_seals": raw["group_seals"],
        "broker_disclosure_seals": raw["broker_disclosure_seals"],
        "evaluator_projection_sha256": canonical_sha256([
            {"event_id": x.event_id, "group_id": x.group_id, "label": x.label}
            for x in evaluator]),
        "elapsed_seconds": time.perf_counter() - started,
        "caveat": "Synthetic mechanism validation only; no Real-IAD identity, image, mask, label, historical tape, or checkpoint was read.",
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=False)
        _write_json(output_dir / "synthetic_summary.json", result)
        for branch in BRANCHES:
            lines = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
                            for row in raw["branches"][branch]["prediction_rows"])
            (output_dir / f"predictions_{branch}.jsonl").write_text(lines, encoding="utf-8")
            _write_json(output_dir / f"write_receipts_{branch}.json",
                        raw["branches"][branch]["write_receipts"])
            _write_json(output_dir / f"evaluation_groups_{branch}.json", group_rows[branch])
        _write_json(output_dir / "evaluator_projection_synthetic_only.json", [
            {"event_id": x.event_id, "group_id": x.group_id, "label": x.label}
            for x in evaluator])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args.output)
    if args.output is None:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    else:
        print(json.dumps({"status": result["status"], "output": str(args.output),
                          "elapsed_seconds": result["elapsed_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
