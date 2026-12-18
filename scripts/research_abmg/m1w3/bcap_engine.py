"""Binary-only, K=8 positive writer for the sealed M1-W2-R1 R2 cache.

The engine deliberately has no field or parameter for Mask, Type, m, labels
from another group, or another arm's state. Mixed receipts must be projected
to BinaryFeedback by the caller before entering this module.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np

from scripts.research_abmg.m1w1.core import CandidateTemplate
from scripts.research_abmg.m1w1.native_writer import prepare_native_candidates


K_POSITIVE = 8
FEATURE_DIM = 4096
PATCH_COUNT = 784
TOP_K = 32


@dataclass(frozen=True)
class C0View:
    """Whitelisted per-view C0 input; arrays are the immutable R2 cache rows."""

    base_map: np.ndarray
    top_ids: np.ndarray
    top_features: np.ndarray
    top_d_n: np.ndarray

    def __post_init__(self) -> None:
        if self.base_map.shape != (PATCH_COUNT,) or self.base_map.dtype != np.float32:
            raise ValueError("C0 base map must be a 784-element FP32 vector")
        if self.top_ids.shape != (TOP_K,) or self.top_ids.dtype != np.uint16:
            raise ValueError("C0 Top-32 ids must preserve the R2 uint16 sequence")
        if self.top_features.shape != (TOP_K, FEATURE_DIM) or self.top_features.dtype != np.float32:
            raise ValueError("C0 Top-32 feature matrix must be FP32 [32,4096]")
        if self.top_d_n.shape != (TOP_K,) or self.top_d_n.dtype != np.float32:
            raise ValueError("C0 Top-32 d_N must be FP32 [32]")
        ids = self.top_ids.astype(np.int64, copy=False)
        if len(set(ids.tolist())) != TOP_K or np.any(ids >= PATCH_COUNT):
            raise ValueError("C0 Top-32 ids must be unique valid grid positions")
        if not all(np.isfinite(a).all() for a in
                   (self.base_map, self.top_features, self.top_d_n)):
            raise ValueError("C0 cached values must be finite")


@dataclass(frozen=True)
class BinaryFeedback:
    """The only feedback payload accepted by B-cap."""

    label: int
    position: int

    def __post_init__(self) -> None:
        if isinstance(self.label, bool) or self.label not in (0, 1):
            raise ValueError("Binary feedback must be a single 0/1 value")
        if self.position < 0:
            raise ValueError("Event position must be nonnegative")


@dataclass(frozen=True)
class PreparedBinaryUpdate:
    candidates: tuple[CandidateTemplate, ...]
    outcome: str
    distance_admitted_count: int
    selected_count: int
    beta_abs_sum_before_strength_gate: float
    beta_abs_min: float | None
    beta_abs_max: float | None
    minimum_strength_gate_count: int


def _outcome(label: int, c0_score: float, theta0: float) -> str:
    pred = int(float(c0_score) >= float(theta0))
    return {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}[
        (int(label), pred)]


def _templates(c0: C0View) -> tuple[CandidateTemplate, ...]:
    return tuple(CandidateTemplate(
        patch_id=int(patch_id),
        feature=tuple(map(float, feature)),
        native_gate_passed=True,
        beta_abs=0.0,
        radius=0.10,
        kappa=1.0,
        d_n=float(d_n),
    ) for patch_id, feature, d_n in zip(c0.top_ids, c0.top_features, c0.top_d_n))


def prepare_binary_update(c0: C0View, feedback: BinaryFeedback, *,
                          theta0: float, strength_floor: float = 0.02) -> PreparedBinaryUpdate:
    """Apply original E/β(E), then cap only positive feedback at the first 8 E items."""
    if not math.isfinite(float(theta0)):
        raise ValueError("Frozen R2 theta0 must be finite")
    c0_score = float(np.max(c0.base_map))
    outcome = _outcome(feedback.label, c0_score, theta0)
    complete = prepare_native_candidates(
        candidates=_templates(c0), label=feedback.label, outcome=outcome,
        c0_score=c0_score, threshold=float(theta0), allowed_patch_ids=None)
    admitted = [candidate for candidate in complete if candidate.native_gate_passed]
    if feedback.label == 1:
        retained_ids = {candidate.patch_id for candidate in admitted[:K_POSITIVE]}
        selected = tuple(replace(
            candidate,
            native_gate_passed=bool(candidate.native_gate_passed and
                                     candidate.patch_id in retained_ids),
            beta_abs=(candidate.beta_abs if candidate.patch_id in retained_ids else 0.0),
        ) for candidate in complete)
    else:
        # Binary normal feedback is the original signed-negative update; K is positive-only.
        selected = complete

    active = [candidate for candidate in selected if candidate.native_gate_passed]
    strengths = [float(candidate.beta_abs) for candidate in active]
    passed = sum(value >= float(strength_floor) - 1e-5 for value in strengths)
    return PreparedBinaryUpdate(
        candidates=selected,
        outcome=outcome,
        distance_admitted_count=len(admitted),
        selected_count=len(active),
        beta_abs_sum_before_strength_gate=float(sum(strengths)),
        beta_abs_min=min(strengths) if strengths else None,
        beta_abs_max=max(strengths) if strengths else None,
        minimum_strength_gate_count=int(passed),
    )


def score_view(c0: C0View, codebook: Any, *, torch: Any, device: Any,
               native_runtime: Any) -> tuple[float, np.ndarray]:
    """Score all 784 positions; positions outside Top-32 retain the C0 value."""
    delta = native_runtime.native_c1_delta(
        codebook, np.array(c0.top_features, dtype=np.float32, copy=True), torch, device)
    full_map = np.array(c0.base_map, dtype=np.float32, copy=True)
    full_map[c0.top_ids.astype(np.int64, copy=False)] += delta
    if not np.isfinite(full_map).all():
        raise RuntimeError("B-cap corrected score map contains a nonfinite value")
    return float(full_map.max()), full_map


def update_c1(codebook: Any, c0: C0View, feedback: BinaryFeedback, *, theta0: float,
              torch: Any, device: Any, native_runtime: Any,
              strength_floor: float = 0.02) -> tuple[PreparedBinaryUpdate, dict[str, int]]:
    """Update only the supplied B-cap C1 state after the caller has sealed its group."""
    prepared = prepare_binary_update(c0, feedback, theta0=theta0,
                                     strength_floor=strength_floor)
    stats = native_runtime.native_c1_update(
        codebook, prepared.candidates, label=feedback.label,
        outcome=prepared.outcome, position=feedback.position,
        torch=torch, device=device)
    return prepared, stats
