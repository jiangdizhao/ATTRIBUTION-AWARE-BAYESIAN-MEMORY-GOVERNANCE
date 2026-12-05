from __future__ import annotations

import math

import numpy as np
import pytest

from scripts.research_abmg.m1w1.core import (
    CandidateTemplate,
    CorrectionMemory,
    EvidenceAdmissionAdapter,
    RichEvidence,
    audit_mask_file,
)
from scripts.research_abmg.m1w1.native_writer import prepare_native_candidates
from scripts.research_abmg.m1w1.eligibility import freeze_first_two_eligible
from scripts.research_abmg.m1w1.runner import (
    EvaluatorOnly,
    FeedbackRecord,
    GroupAtomicReplay,
)
from scripts.research_abmg.m1w1.synthetic_fixture import build_fixture


def unit(angle: float = 0.0, dimension: int = 4) -> tuple[float, ...]:
    values = np.zeros(dimension, dtype=np.float32)
    values[0] = math.cos(angle)
    values[1] = math.sin(angle)
    return tuple(map(float, values))


def candidate(vector: tuple[float, ...], *, patch_id: int = 0,
              admitted: bool = True, beta: float = 0.12) -> CandidateTemplate:
    return CandidateTemplate(patch_id, vector, admitted, beta, 0.10, 1.0, 0.18)


def top32(*, positive=(0, 1), angles=None, beta=0.12) -> tuple[CandidateTemplate, ...]:
    angles = angles or {}
    return tuple(candidate(unit(float(angles.get(i, 1.5 + i * 0.01))), patch_id=i,
                           admitted=i in positive, beta=beta) for i in range(32))


def test_gaussian_c1_formula_matches_frozen_native_reference() -> None:
    torch = pytest.importorskip("torch")
    memory = CorrectionMemory(capacity=4)
    vectors = [unit(0.0), unit(0.7), unit(-0.4)]
    betas = [0.16, -0.08, 0.04]
    radii = [0.10, 0.14, 0.08]
    kappas = [1.2, 2.0, 0.7]
    for i, (vector, beta, radius, kappa) in enumerate(zip(vectors, betas, radii, kappas)):
        write = candidate(vector, patch_id=i, beta=abs(beta))
        memory.write(write, sign=1 if beta > 0 else -1,
                     event_id=f"event-{i}", source_group=f"group-{i}",
                     position=i, outcome="FN" if beta > 0 else "FP")
        memory.anchors[-1].radius = radius
        memory.anchors[-1].kappa = kappa
    queries = np.stack([unit(0.15), unit(-0.2), unit(1.0)]).astype(np.float32)
    observed = memory.score(queries, source_group="future-group", position=10)["delta"]

    # Formula transcribed from the exact pinned SignedCorrectionCodebook.apply
    # at test_phase3_AIF_simplified_v22.py in the source manifest.
    q = torch.as_tensor(queries, dtype=torch.float32)
    p = torch.as_tensor(np.stack([a.feature for a in memory.anchors]), dtype=torch.float32)
    beta_t = torch.as_tensor([a.beta for a in memory.anchors], dtype=torch.float32)
    radius_t = torch.as_tensor([a.radius for a in memory.anchors], dtype=torch.float32).clamp_min(1e-6)
    kappa_t = torch.as_tensor([a.kappa for a in memory.anchors], dtype=torch.float32).clamp_min(1e-6)
    distance = 1.0 - torch.clamp(q @ p.t(), -1.0, 1.0)
    weights = torch.exp(-(distance * distance) / (2.0 * radius_t[None, :] ** 2)) * kappa_t[None, :]
    expected = (weights * beta_t[None, :]).sum(dim=1) / (weights.sum(dim=1) + 1e-6)
    assert np.allclose(observed, expected.numpy(), atol=1e-6, rtol=1e-6)


def test_mask_gate_keeps_any_positive_overlap_and_never_expands_top32() -> None:
    memory = CorrectionMemory(capacity=8)
    adapter = EvidenceAdmissionAdapter(branch="B1", memory=memory)
    rows = top32(positive=(0, 1))
    rich = RichEvidence(mask_status="VALID", patch_coverage={0: 0.00001, 1: 0.0},
                        type_revealed=True, defect_types=("scratch",),
                        patch_type_bindings={0: ("scratch",)})
    receipt = adapter.commit_queried_event(
        event_id="evt", source_group="grp", position=10, label=1,
        c0_score=0.1, threshold=0.2, candidates=rows, rich=rich)
    assert receipt["mask_top32_intersections"] == 1
    assert receipt["native_candidates_before_spatial"] == 2
    assert receipt["native_candidates_after_spatial"] == 1
    assert [a.types for a in memory.anchors] == [{"scratch"}]
    assert memory.anchors[0].unknown_source_events == set()


def test_frozen_c1_write_recipe_and_mask_precedes_native_gate() -> None:
    rows = tuple(CandidateTemplate(
        patch_id=i, feature=unit(i * 0.02), native_gate_passed=False,
        beta_abs=0.0, radius=0.10, kappa=1.0,
        d_n={0: 0.12, 1: 0.20}.get(i, 0.01)) for i in range(32))
    full = prepare_native_candidates(candidates=rows, label=1, outcome="FN",
                                     c0_score=0.05, threshold=0.20)
    masked = prepare_native_candidates(candidates=rows, label=1, outcome="FN",
                                       c0_score=0.05, threshold=0.20,
                                       allowed_patch_ids={0})
    assert [x.patch_id for x in full if x.native_gate_passed] == [0, 1]
    assert [x.patch_id for x in masked if x.native_gate_passed] == [0]
    assert full[0].beta_abs == pytest.approx(0.0675, abs=1e-6)
    assert full[1].beta_abs == pytest.approx(0.1125, abs=1e-6)
    assert masked[0].beta_abs == pytest.approx(0.09, abs=1e-6)

    adapter = EvidenceAdmissionAdapter(branch="B1", memory=CorrectionMemory(capacity=4))
    receipt = adapter.commit_queried_event(
        event_id="evt", source_group="grp", position=10, label=1,
        c0_score=0.05, threshold=0.20, candidates=rows,
        rich=RichEvidence(mask_status="VALID", patch_coverage={0: 0.2, 1: 0.0}),
        candidate_preparer=prepare_native_candidates)
    assert receipt["native_candidates_before_spatial"] == 2
    assert receipt["native_candidates_after_spatial"] == 1
    assert adapter.memory.anchors[0].beta == pytest.approx(0.09, abs=1e-6)


def test_mask_no_intersection_and_missing_mask_have_distinct_behaviors() -> None:
    rows = top32(positive=(0, 1))
    no_intersection = EvidenceAdmissionAdapter(branch="B1", memory=CorrectionMemory(capacity=8))
    result = no_intersection.commit_queried_event(
        event_id="evt0", source_group="grp0", position=0, label=1,
        c0_score=0.1, threshold=0.2, candidates=rows,
        rich=RichEvidence(mask_status="VALID", patch_coverage={17: 0.5}))
    assert result["write_count"] == 0
    assert no_intersection.stats["zero_effective_write_events"] == 1
    assert no_intersection.stats["binary_fallback"] == 0

    fallback = EvidenceAdmissionAdapter(branch="B1", memory=CorrectionMemory(capacity=8))
    result = fallback.commit_queried_event(
        event_id="evt1", source_group="grp1", position=1, label=1,
        c0_score=0.1, threshold=0.2, candidates=rows,
        rich=RichEvidence(mask_status="MISSING", type_revealed=True,
                          defect_types=("scratch",)))
    assert result["write_count"] == 2
    assert fallback.stats["binary_fallback"] == 1
    assert all(not a.types for a in fallback.memory.anchors)
    assert all(a.unknown_source_events for a in fallback.memory.anchors)


def test_b1_merges_disjoint_types_but_keeps_provenance() -> None:
    memory = CorrectionMemory(capacity=8, enforce_address=False)
    first = memory.write(candidate(unit(0.0)), sign=1, event_id="e1",
                         source_group="g1", position=1, outcome="FN",
                         confirmed_types=("scratch",))
    second = memory.write(candidate(unit(0.04)), sign=1, event_id="e2",
                          source_group="g2", position=6, outcome="FN",
                          confirmed_types=("dent",))
    assert first["status"] == "INSERTED"
    assert second["status"] == "MERGED"
    assert second["anchor_id"] == first["anchor_id"]
    anchor = memory.anchors[0]
    assert anchor.types == {"scratch", "dent"}
    assert anchor.type_source_events == {"scratch": {"e1"}, "dent": {"e2"}}


def test_b2_refuses_only_nearest_disjoint_type_merge_without_alternative_search() -> None:
    memory = CorrectionMemory(capacity=4, enforce_address=True)
    first = memory.write(candidate(unit(0.20)), sign=1, event_id="eA",
                         source_group="gA", position=1, outcome="FN",
                         confirmed_types=("scratch",))
    second = memory.write(candidate(unit(-0.28)), sign=1, event_id="eB",
                          source_group="gB", position=2, outcome="FN",
                          confirmed_types=("dent",))
    assert first["status"] == second["status"] == "INSERTED"
    # For the e1 candidate, A is the nearest incompatible anchor; B is farther
    # but also within merge_eps and compatible. B2 must not search for B.
    candidate_result = memory.write(candidate(unit(0.0)), sign=1, event_id="eC",
                                    source_group="gC", position=3, outcome="FN",
                                    confirmed_types=("dent",))
    assert candidate_result["address_refused"] is True
    assert candidate_result["status"] == "INSERTED_AFTER_REFUSAL"
    assert candidate_result["anchor_id"] not in {first["anchor_id"], second["anchor_id"]}
    assert len(memory.anchors) == 3
    assert memory.counters["address_merge_refused"] == 1
    assert memory.counters["merged"] == 0


def test_anchor_ids_survive_merge_and_retire_on_replacement() -> None:
    memory = CorrectionMemory(capacity=1)
    first = memory.write(candidate(unit(0.0)), sign=1, event_id="e1",
                         source_group="g1", position=1, outcome="TP",
                         confirmed_types=("scratch",))
    merged = memory.write(candidate(unit(0.02)), sign=1, event_id="e2",
                          source_group="g2", position=2, outcome="TP",
                          confirmed_types=("scratch",))
    assert merged["status"] == "MERGED"
    assert merged["anchor_id"] == first["anchor_id"]
    replacement = memory.write(candidate(unit(1.2), beta=0.20), sign=1,
                               event_id="e3", source_group="g3", position=3,
                               outcome="FN", confirmed_types=("dent",))
    assert replacement["status"] == "REPLACED"
    assert replacement["retired_anchor_id"] == first["anchor_id"]
    assert replacement["anchor_id"] != first["anchor_id"]
    assert memory.retired_anchor_ids == [first["anchor_id"]]


def test_current_future_and_same_group_anchors_are_excluded() -> None:
    memory = CorrectionMemory(capacity=4)
    memory.write(candidate(unit(0.0)), sign=1, event_id="e1",
                  source_group="g1", position=10, outcome="FN")
    future = memory.score([unit(0.0)], source_group="g2", position=9)
    same_group = memory.score([unit(0.0)], source_group="g1", position=11)
    eligible = memory.score([unit(0.0)], source_group="g2", position=11)
    assert future["eligible_anchor_ids"] == []
    assert future["current_future_excluded"] == 1
    assert same_group["eligible_anchor_ids"] == []
    assert same_group["same_group_excluded"] == 1
    assert eligible["eligible_anchor_ids"] == ["A00000001"]


def test_type_metadata_does_not_change_prediction_when_address_gate_is_disabled() -> None:
    binary_only = CorrectionMemory(capacity=4, enforce_address=False)
    metadata_only = CorrectionMemory(capacity=4, enforce_address=False)
    for memory, confirmed_types in ((binary_only, ()), (metadata_only, ("scratch",))):
        memory.write(candidate(unit(0.0)), sign=1, event_id="e1",
                     source_group="g1", position=1, outcome="FN",
                     confirmed_types=confirmed_types)
    left = binary_only.score([unit(0.12)], source_group="g2", position=2)
    right = metadata_only.score([unit(0.12)], source_group="g2", position=2)
    assert binary_only.state_digest() != metadata_only.state_digest()
    assert np.array_equal(left["delta"], right["delta"])
    assert np.array_equal(left["positive"], right["positive"])
    assert np.array_equal(left["negative"], right["negative"])


def test_category_freeze_uses_only_authority_identity_and_lexical_order() -> None:
    digest = "a" * 64
    commit = "b" * 40

    def row(name: str) -> dict:
        return {"category": name, "condition_id": "P0", "support_seed": 0,
                "stream_seed": 0, "source_side_approved": True,
                "historical_p0_recoverable": True,
                "binary_tape_reusable_authorized": True,
                "rich_evidence_attempt_authorized": True,
                "protected_overlap_status": "CLEAR", "support_count": 4,
                "c64_count": 64, "p0_source_commit": commit,
                **{key: digest for key in (
                    "p0_receipt_sha256", "binary_tape_sha256", "dataset_release_sha256",
                    "identity_manifest_sha256", "support_manifest_sha256", "c64_manifest_sha256",
                    "role_manifest_sha256", "stream_manifest_sha256", "checkpoint_sha256")}}

    frozen = freeze_first_two_eligible([row("switch"), row("audiojack"), row("regulator")])
    assert frozen["status"] == "FROZEN"
    assert [x["category"] for x in frozen["selected_categories"]] == ["audiojack", "regulator"]
    with pytest.raises(ValueError):
        freeze_first_two_eligible([dict(row("audiojack"), mask_count=12)])
    blocked = freeze_first_two_eligible([dict(row("audiojack"), source_side_approved=False)])
    assert blocked["status"] == "BLOCKED_NO_ELIGIBLE_PRODUCT"


def test_mask_file_audit_rejects_zero_and_one_placeholders(tmp_path) -> None:
    Image = pytest.importorskip("PIL.Image")
    zero = tmp_path / "zero.png"
    one = tmp_path / "one.png"
    partial = tmp_path / "partial.png"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(zero)
    Image.fromarray(np.ones((16, 16), dtype=np.uint8) * 255).save(one)
    region = np.zeros((16, 16), dtype=np.uint8)
    region[7:9, 7:9] = 255
    Image.fromarray(region).save(partial)
    assert audit_mask_file(zero, image_size=(16, 16)).reason == "UNIFORM_ZERO_PLACEHOLDER"
    assert audit_mask_file(one, image_size=(16, 16)).reason == "UNIFORM_ONE_PLACEHOLDER"
    valid = audit_mask_file(partial, image_size=(16, 16))
    assert valid.valid
    assert len(valid.grid_coverage) == 784
    assert any(x > 0 for x in valid.grid_coverage)


def test_group_atomic_prediction_seals_precede_tape_reveal_and_evaluation() -> None:
    groups, evaluator, tape = build_fixture()
    replay = GroupAtomicReplay(tape=tape, capacity=4)
    replay.process_group(groups[0], group_index=0)
    assert replay.broker.disclosed == {groups[0][0].event_id}
    assert len(replay.predictions["B0"]) == 5
    assert all("binary_label" not in row and "ground_truth" not in row
               for row in replay.predictions["B0"])
    assert len({row["state_sha256"] for row in replay.predictions["B0"]}) == 1
    assert {row["normal_state_sha256"] for row in replay.predictions["B0"]} == {
        replay.predictions["B1"][0]["normal_state_sha256"],
        replay.predictions["B2"][0]["normal_state_sha256"],
    }
    with pytest.raises(RuntimeError):
        replay.evaluate_after_all_seals(evaluator)
    with pytest.raises(RuntimeError):
        replay.summary()

    for index, views in enumerate(groups[1:], start=1):
        replay.process_group(views, group_index=index)
    replay.seal_final(expected_event_count=40)
    projected = replay.evaluate_after_all_seals(evaluator)
    assert len(projected["B0"]) == 8
    assert replay.broker.disclosed == set(tape)
    assert set(replay.broker.seal_for_event) == set(tape)
    assert all(row["normal_state_sha256"] == replay.predictions["B0"][0]["normal_state_sha256"]
               for branch in ("B0", "B1", "B2") for row in replay.predictions[branch])
    assert len(replay.summary()["branches"]["B2"]["prediction_rows"]) == 40
