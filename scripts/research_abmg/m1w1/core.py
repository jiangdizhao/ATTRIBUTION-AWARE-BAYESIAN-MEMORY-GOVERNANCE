"""M1-W1 evidence admission and source-address constrained C1 consolidation.

The numeric writer fields (beta magnitude, radius, kappa, and the native gate
decision) are supplied by the frozen C1 preparation seam.  This module owns
only post-feedback spatial admission, metadata provenance, C1 anchor lifecycle,
and the optional B2 merge restriction.  It does not load data or a model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


CAPACITY = 1024
MERGE_EPS = 0.05
BETA_MIN = 0.02
BETA_MAX = 0.20
RADIUS_MIN = 0.05
RADIUS_MAX = 0.25
KAPPA_MAX = 5.0
KAPPA_INCREMENT = 0.10
MEANINGFUL_ACTIVATION_FLOOR = 0.01
GRID_SIDE = 28
PATCH_SIDE = 14
RESIZED_SIDE = 448
CROP_SIDE = 392


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _unit(vector: Sequence[float]) -> np.ndarray:
    x = np.asarray(vector, dtype=np.float32).reshape(-1)
    if x.size == 0 or not np.isfinite(x).all():
        raise ValueError("feature vector must be nonempty and finite")
    norm = float(np.linalg.norm(x))
    if norm <= 1e-12:
        raise ValueError("feature vector must have nonzero norm")
    return x / norm


@dataclass(frozen=True)
class MaskAudit:
    status: str
    reason: str
    width: int | None = None
    height: int | None = None
    positive_pixels: int = 0
    grid_coverage: tuple[float, ...] = ()

    @property
    def valid(self) -> bool:
        return self.status == "VALID"


def transform_mask_array(mask: np.ndarray, *, image_size: tuple[int, int],
                         resized_side: int = RESIZED_SIDE,
                         crop_side: int = CROP_SIDE,
                         grid_side: int = GRID_SIDE,
                         patch_side: int = PATCH_SIDE) -> np.ndarray:
    """Apply the frozen square resize/center crop, then return patch coverage.

    `image_size` is `(width, height)`.  Nearest-neighbor resampling preserves
    binary region membership; no coverage threshold is applied by this
    transform.  The returned values are exact fractions in [0,1].
    """
    from PIL import Image

    source = np.asarray(mask)
    if source.ndim == 3:
        if source.shape[2] not in (3, 4):
            raise ValueError("mask must be single-channel or RGB/RGBA")
        source = np.asarray(Image.fromarray(source).convert("L"))
    if source.ndim != 2 or source.size == 0:
        raise ValueError("mask must be a nonempty 2D array")
    if (int(source.shape[1]), int(source.shape[0])) != tuple(map(int, image_size)):
        raise ValueError("mask dimensions do not match the registered source image")
    if resized_side < crop_side or (resized_side - crop_side) % 2:
        raise ValueError("center crop is incompatible with the resized input geometry")
    if crop_side <= 0 or crop_side % grid_side:
        raise ValueError("crop size must divide into the registered patch grid")
    left = (resized_side - crop_side) // 2
    top = (resized_side - crop_side) // 2
    resized = Image.fromarray((source > 0).astype(np.uint8) * 255).resize(
        (resized_side, resized_side), resample=Image.Resampling.NEAREST)
    cropped = np.asarray(resized.crop((left, top, left + crop_side, top + crop_side))) > 0
    effective_patch_side = crop_side // grid_side
    if effective_patch_side != patch_side:
        raise ValueError("cropped grid cell size differs from the native patch size")
    tiled = cropped.reshape(grid_side, patch_side, grid_side, patch_side)
    return tiled.mean(axis=(1, 3), dtype=np.float64).astype(np.float32).reshape(-1)


def audit_mask_file(mask_path: str | Path | None, *,
                    image_size: tuple[int, int]) -> MaskAudit:
    """Audit one already-authorized mask path; never infer Normal from absence."""
    if not mask_path:
        return MaskAudit("MISSING", "NO_OFFICIAL_MASK_PATH")
    path = Path(mask_path)
    if not path.is_file():
        return MaskAudit("MISSING", "OFFICIAL_MASK_FILE_NOT_FOUND")
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.load()
            gray = np.asarray(image.convert("L"))
    except Exception as exc:
        return MaskAudit("INVALID", f"MASK_DECODE_FAILED:{type(exc).__name__}")
    if gray.ndim != 2 or gray.size == 0:
        return MaskAudit("INVALID", "MASK_EMPTY_OR_NOT_2D")
    if (gray.shape[1], gray.shape[0]) != tuple(map(int, image_size)):
        return MaskAudit("INVALID", "MASK_IMAGE_SIZE_MISMATCH",
                         int(gray.shape[1]), int(gray.shape[0]))
    binary = gray > 0
    positive = int(binary.sum())
    if positive == 0:
        return MaskAudit("INVALID", "UNIFORM_ZERO_PLACEHOLDER",
                         int(gray.shape[1]), int(gray.shape[0]), 0)
    if positive == binary.size:
        return MaskAudit("INVALID", "UNIFORM_ONE_PLACEHOLDER",
                         int(gray.shape[1]), int(gray.shape[0]), positive)
    try:
        coverage = transform_mask_array(binary, image_size=image_size)
    except Exception as exc:
        return MaskAudit("INVALID", f"MASK_TRANSFORM_FAILED:{type(exc).__name__}",
                         int(gray.shape[1]), int(gray.shape[0]), positive)
    if not bool(np.any(coverage > 0.0)):
        return MaskAudit("INVALID", "NO_EFFECTIVE_REGION_AFTER_NATIVE_CROP",
                         int(gray.shape[1]), int(gray.shape[0]), positive,
                         tuple(map(float, coverage)))
    return MaskAudit("VALID", "OK", int(gray.shape[1]), int(gray.shape[0]),
                     positive, tuple(map(float, coverage)))


@dataclass(frozen=True)
class CandidateTemplate:
    """One member of the frozen C0 Top-32, prepared by the inherited C1 path."""
    patch_id: int
    feature: tuple[float, ...]
    native_gate_passed: bool
    beta_abs: float
    radius: float
    kappa: float
    d_n: float = 0.0

    def __post_init__(self) -> None:
        if isinstance(self.patch_id, bool) or self.patch_id < 0:
            raise ValueError("patch id must be a nonnegative integer")
        _unit(self.feature)
        values = (self.beta_abs, self.radius, self.kappa, self.d_n)
        if not all(math.isfinite(float(x)) for x in values):
            raise ValueError("native C1 writer fields must be finite")
        if self.beta_abs < 0 or self.radius <= 0 or self.kappa <= 0:
            raise ValueError("native C1 writer fields are outside their numeric domain")


@dataclass(frozen=True)
class RichEvidence:
    """Fields available only after a purchased Binary Defect reveal."""
    mask_status: str = "MISSING"  # VALID, MISSING, INVALID
    patch_coverage: Mapping[int, float] = field(default_factory=dict)
    type_revealed: bool = False
    defect_types: tuple[str, ...] = ()
    # Only explicit per-patch bindings are addressable. Image-level Type alone
    # never propagates to every candidate patch.
    patch_type_bindings: Mapping[int, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mask_status not in {"VALID", "MISSING", "INVALID"}:
            raise ValueError("mask status must be VALID, MISSING, or INVALID")
        for patch_id, coverage in self.patch_coverage.items():
            if int(patch_id) < 0 or not math.isfinite(float(coverage)) or not 0 <= float(coverage) <= 1:
                raise ValueError("patch mask coverage must be in [0,1]")
        known = set(map(str, self.defect_types))
        if self.type_revealed and not known:
            raise ValueError("revealed Type must contain at least one explicit type")
        for patch_id, values in self.patch_type_bindings.items():
            if int(patch_id) < 0 or not set(map(str, values)).issubset(known):
                raise ValueError("patch Type binding must be explicit and drawn from revealed Type")


@dataclass
class Anchor:
    anchor_id: str
    feature: np.ndarray
    beta: float
    radius: float
    kappa: float
    count: int
    last_step: int
    source_groups: set[str]
    source_events: set[str]
    types: set[str] = field(default_factory=set)
    type_source_events: dict[str, set[str]] = field(default_factory=dict)
    unknown_source_events: set[str] = field(default_factory=set)
    outcome_counts: dict[str, int] = field(default_factory=dict)


class CorrectionMemory:
    """The inherited signed Gaussian kernel plus an optional B2 merge gate."""

    def __init__(self, *, capacity: int = CAPACITY, merge_eps: float = MERGE_EPS,
                 beta_min: float = BETA_MIN, beta_max: float = BETA_MAX,
                 radius_min: float = RADIUS_MIN, radius_max: float = RADIUS_MAX,
                 kappa_max: float = KAPPA_MAX, kappa_increment: float = KAPPA_INCREMENT,
                 enforce_address: bool = False):
        if capacity <= 0 or merge_eps < 0:
            raise ValueError("capacity and merge threshold must be positive")
        self.capacity = int(capacity)
        self.merge_eps = float(merge_eps)
        self.beta_min, self.beta_max = float(beta_min), float(beta_max)
        self.radius_min, self.radius_max = float(radius_min), float(radius_max)
        self.kappa_max, self.kappa_increment = float(kappa_max), float(kappa_increment)
        self.enforce_address = bool(enforce_address)
        self.anchors: list[Anchor] = []
        self.retired_anchor_ids: list[str] = []
        self.next_anchor_number = 1
        self.counters: dict[str, int] = {
            "inserted": 0, "merged": 0, "replaced": 0, "skipped": 0,
            "merge_candidates_known": 0, "merge_candidates_unknown": 0,
            "merge_candidates_same_type": 0, "merge_candidates_different_type": 0,
            "address_merge_refused": 0, "post_refusal_inserted": 0,
            "post_refusal_replaced": 0, "post_refusal_skipped": 0,
        }

    def clone(self) -> "CorrectionMemory":
        other = CorrectionMemory(
            capacity=self.capacity, merge_eps=self.merge_eps,
            beta_min=self.beta_min, beta_max=self.beta_max,
            radius_min=self.radius_min, radius_max=self.radius_max,
            kappa_max=self.kappa_max, kappa_increment=self.kappa_increment,
            enforce_address=self.enforce_address)
        other.anchors = [Anchor(
            anchor_id=a.anchor_id, feature=a.feature.copy(), beta=a.beta,
            radius=a.radius, kappa=a.kappa, count=a.count, last_step=a.last_step,
            source_groups=set(a.source_groups), source_events=set(a.source_events),
            types=set(a.types),
            type_source_events={k: set(v) for k, v in a.type_source_events.items()},
            unknown_source_events=set(a.unknown_source_events),
            outcome_counts=dict(a.outcome_counts)) for a in self.anchors]
        other.retired_anchor_ids = list(self.retired_anchor_ids)
        other.next_anchor_number = self.next_anchor_number
        other.counters = dict(self.counters)
        return other

    def state_digest(self) -> str:
        state = []
        for a in self.anchors:
            state.append({
                "id": a.anchor_id, "feature": a.feature.astype(np.float32).tolist(),
                "beta": a.beta, "radius": a.radius, "kappa": a.kappa,
                "count": a.count, "last_step": a.last_step,
                "source_groups": sorted(a.source_groups),
                "source_events": sorted(a.source_events), "types": sorted(a.types),
                "type_source_events": {k: sorted(v) for k, v in sorted(a.type_source_events.items())},
                "unknown_source_events": sorted(a.unknown_source_events),
                "outcome_counts": dict(sorted(a.outcome_counts.items())),
            })
        return canonical_sha256({"capacity": self.capacity, "anchors": state,
                                 "retired": self.retired_anchor_ids,
                                 "next_id": self.next_anchor_number})

    def memory_bytes(self) -> int:
        numeric = len(self.anchors) * (4 * len(self.anchors[0].feature) + 4 * 4 + 8 * 2) if self.anchors else 0
        metadata = sum(
            len(a.anchor_id.encode("utf-8"))
            + sum(len(x.encode("utf-8")) for x in a.source_groups | a.source_events | a.types | a.unknown_source_events)
            + sum(len(k.encode("utf-8")) + sum(len(x.encode("utf-8")) for x in v)
                  for k, v in a.type_source_events.items())
            for a in self.anchors)
        return int(numeric + metadata)

    def score(self, features: Sequence[Sequence[float]], *, source_group: str,
              position: int) -> dict[str, Any]:
        q = np.stack([_unit(row) for row in features]).astype(np.float32)
        eligible: list[Anchor] = []
        same_group_excluded = 0
        current_future_excluded = 0
        for anchor in self.anchors:
            if source_group in anchor.source_groups:
                same_group_excluded += 1
            elif anchor.last_step >= int(position):
                current_future_excluded += 1
            else:
                eligible.append(anchor)
        if not eligible:
            zeros = np.zeros(q.shape[0], dtype=np.float32)
            return {"delta": zeros, "positive": zeros.copy(), "negative": zeros.copy(),
                    "positive_numerator": zeros.copy(), "negative_numerator": zeros.copy(),
                    "denominator": zeros.copy(), "eligible_anchor_ids": [],
                    "same_group_excluded": same_group_excluded,
                    "current_future_excluded": current_future_excluded,
                    "simultaneous_meaningful": np.zeros(q.shape[0], dtype=bool),
                    "counteraction": zeros.copy()}
        p = np.stack([a.feature for a in eligible]).astype(np.float32)
        beta = np.asarray([a.beta for a in eligible], dtype=np.float32)
        radii = np.maximum(np.asarray([a.radius for a in eligible], dtype=np.float32), 1e-6)
        kappas = np.maximum(np.asarray([a.kappa for a in eligible], dtype=np.float32), 1e-6)
        dist = 1.0 - np.clip(q @ p.T, -1.0, 1.0)
        weights = np.exp(-(dist * dist) / (2.0 * (radii[None, :] ** 2))) * kappas[None, :]
        denominator = weights.sum(axis=1, dtype=np.float32)
        pos_num = (weights * np.maximum(beta[None, :], 0.0)).sum(axis=1, dtype=np.float32)
        neg_num = (weights * np.minimum(beta[None, :], 0.0)).sum(axis=1, dtype=np.float32)
        positive = pos_num / (denominator + np.float32(1e-6))
        negative = neg_num / (denominator + np.float32(1e-6))
        delta = (pos_num + neg_num) / (denominator + np.float32(1e-6))
        floor = float(MEANINGFUL_ACTIVATION_FLOOR)
        return {"delta": delta.astype(np.float32), "positive": positive.astype(np.float32),
                "negative": negative.astype(np.float32), "denominator": denominator.astype(np.float32),
                "positive_numerator": pos_num.astype(np.float32),
                "negative_numerator": neg_num.astype(np.float32),
                "eligible_anchor_ids": [a.anchor_id for a in eligible],
                "same_group_excluded": same_group_excluded,
                "current_future_excluded": current_future_excluded,
                "simultaneous_meaningful": (positive >= floor) & (negative <= -floor),
                "counteraction": np.minimum(np.maximum(positive, 0.0), np.maximum(-negative, 0.0)).astype(np.float32)}

    def write(self, candidate: CandidateTemplate, *, sign: int, event_id: str,
              source_group: str, position: int, outcome: str,
              confirmed_types: Sequence[str] = ()) -> dict[str, Any]:
        if sign not in (-1, 1) or not event_id or not source_group:
            raise ValueError("write sign and event/group identities are required")
        feature = _unit(candidate.feature)
        beta = float(np.clip(abs(candidate.beta_abs) * sign, -self.beta_max, self.beta_max))
        radius = float(np.clip(candidate.radius, self.radius_min, self.radius_max))
        kappa = float(np.clip(candidate.kappa, 0.1, self.kappa_max))
        if abs(beta) < self.beta_min - 1e-5:
            self.counters["skipped"] += 1
            return {"status": "SKIPPED_NATIVE_BETA_FLOOR", "anchor_id": None,
                    "merge_distance": None, "address_refused": False}
        types = set(map(str, confirmed_types)) if sign > 0 else set()
        nearest: Anchor | None = None
        distance = None
        if self.anchors:
            distances = np.asarray([1.0 - float(np.clip(feature @ a.feature, -1.0, 1.0))
                                    for a in self.anchors], dtype=np.float64)
            nearest_index = int(np.argmin(distances))
            nearest = self.anchors[nearest_index]
            distance = float(distances[nearest_index])
        same_sign = nearest is not None and nearest.beta * beta > 0.0
        near_same_sign = (nearest is not None and distance is not None
                          and distance <= self.merge_eps and same_sign)
        merge_relation = "NONE"
        if near_same_sign:
            if nearest.types and types:
                merge_relation = "SAME_TYPE" if nearest.types.intersection(types) else "DIFFERENT_TYPE"
                self.counters["merge_candidates_known"] += 1
                self.counters["merge_candidates_same_type" if merge_relation == "SAME_TYPE"
                              else "merge_candidates_different_type"] += 1
            else:
                merge_relation = "UNKNOWN"
                self.counters["merge_candidates_unknown"] += 1
            refuse = self.enforce_address and bool(nearest.types) and bool(types) and not nearest.types.intersection(types)
            if refuse:
                self.counters["address_merge_refused"] += 1
            else:
                count = float(max(1, nearest.count))
                nearest.feature = _unit((count * nearest.feature + feature) / (count + 1.0))
                nearest.beta = float(np.clip((count * nearest.beta + beta) / (count + 1.0),
                                             -self.beta_max, self.beta_max))
                nearest.radius = float(np.clip((count * nearest.radius + radius) / (count + 1.0),
                                               self.radius_min, self.radius_max))
                nearest.kappa = float(np.clip(nearest.kappa + self.kappa_increment, 0.1, self.kappa_max))
                nearest.count += 1
                nearest.last_step = int(position)
                nearest.source_groups.add(source_group)
                nearest.source_events.add(event_id)
                self._record_evidence(nearest, types, event_id, outcome)
                self.counters["merged"] += 1
                return {"status": "MERGED", "anchor_id": nearest.anchor_id,
                        "merge_distance": distance, "merge_relation": merge_relation,
                        "address_refused": False}

        new = self._new_anchor(feature, beta, radius, kappa, event_id,
                               source_group, position, types, outcome)
        if len(self.anchors) < self.capacity:
            self.anchors.append(new)
            self.counters["inserted"] += 1
            status = "INSERTED_AFTER_REFUSAL" if near_same_sign and self.enforce_address and merge_relation == "DIFFERENT_TYPE" else "INSERTED"
            if status == "INSERTED_AFTER_REFUSAL":
                self.counters["post_refusal_inserted"] += 1
            return {"status": status, "anchor_id": new.anchor_id,
                    "merge_distance": distance, "merge_relation": merge_relation,
                    "address_refused": status == "INSERTED_AFTER_REFUSAL"}

        counts = np.asarray([max(1, a.count) for a in self.anchors], dtype=np.float64)
        mistakes = np.asarray([a.outcome_counts.get("FP", 0) + a.outcome_counts.get("FN", 0)
                               for a in self.anchors], dtype=np.float64)
        abs_beta = np.asarray([abs(a.beta) for a in self.anchors], dtype=np.float64)
        same_mask = np.asarray([a.beta * beta > 0.0 for a in self.anchors], dtype=bool)
        candidates = np.flatnonzero(same_mask) if bool(np.any(same_mask)) else np.arange(len(self.anchors))
        retention = (counts[candidates] + 1.25 * mistakes[candidates]
                     + 0.50 * np.clip(abs_beta[candidates] / max(self.beta_max, 1e-6), 0.0, 1.0)
                     + 0.25 * np.clip(np.asarray([self.anchors[i].kappa for i in candidates])
                                      / max(self.kappa_max, 1e-6), 0.0, 1.0))
        replace_pos = int(np.argmin(retention))
        replace_index = int(candidates[replace_pos])
        weakest = float(retention[replace_pos])
        outcome = str(outcome).upper()
        new_score = (1.0 + 1.25 * float(outcome in {"FP", "FN"})
                     + 0.50 * min(abs(beta) / max(self.beta_max, 1e-6), 1.0)
                     + 0.25 * min(kappa / max(self.kappa_max, 1e-6), 1.0))
        if new_score >= weakest:
            retired_id = self.anchors[replace_index].anchor_id
            self.retired_anchor_ids.append(retired_id)
            self.anchors[replace_index] = new
            self.counters["replaced"] += 1
            status = "REPLACED_AFTER_REFUSAL" if near_same_sign and self.enforce_address and merge_relation == "DIFFERENT_TYPE" else "REPLACED"
            if status == "REPLACED_AFTER_REFUSAL":
                self.counters["post_refusal_replaced"] += 1
            return {"status": status, "anchor_id": new.anchor_id,
                    "retired_anchor_id": retired_id, "merge_distance": distance,
                    "merge_relation": merge_relation, "address_refused": status == "REPLACED_AFTER_REFUSAL"}
        self.counters["skipped"] += 1
        if near_same_sign and self.enforce_address and merge_relation == "DIFFERENT_TYPE":
            self.counters["post_refusal_skipped"] += 1
            status = "SKIPPED_AFTER_REFUSAL"
        else:
            status = "SKIPPED_CAPACITY"
        return {"status": status, "anchor_id": None, "merge_distance": distance,
                "merge_relation": merge_relation,
                "address_refused": status == "SKIPPED_AFTER_REFUSAL"}

    def _new_anchor(self, feature: np.ndarray, beta: float, radius: float, kappa: float,
                    event_id: str, source_group: str, position: int,
                    types: set[str], outcome: str) -> Anchor:
        anchor_id = f"A{self.next_anchor_number:08d}"
        self.next_anchor_number += 1
        anchor = Anchor(anchor_id, feature.copy(), beta, radius, kappa, 1, int(position),
                        {source_group}, {event_id}, set(types),
                        {value: {event_id} for value in types}, set(), {})
        self._record_evidence(anchor, types, event_id, outcome)
        return anchor

    @staticmethod
    def _record_evidence(anchor: Anchor, types: set[str], event_id: str, outcome: str) -> None:
        if types and anchor.beta > 0.0:
            anchor.types.update(types)
            for value in types:
                anchor.type_source_events.setdefault(value, set()).add(event_id)
        else:
            anchor.unknown_source_events.add(event_id)
        key = str(outcome).upper()
        if key in {"FP", "FN", "TN", "TP"}:
            anchor.outcome_counts[key] = anchor.outcome_counts.get(key, 0) + 1


class EvidenceAdmissionAdapter:
    """Apply spatial evidence only after a legal Binary Defect reveal."""

    def __init__(self, *, branch: str, memory: CorrectionMemory):
        if branch not in {"B0", "B1", "B2"}:
            raise ValueError("branch must be B0, B1, or B2")
        if (branch == "B2") != bool(memory.enforce_address):
            raise ValueError("only B2 enables the confirmed-Type merge restriction")
        self.branch, self.memory = branch, memory
        self.stats: dict[str, int | float] = {
            "queried_defect_events": 0, "mask_valid": 0, "mask_missing": 0,
            "mask_invalid": 0, "binary_fallback": 0, "mask_top32_intersections": 0,
            "mask_complete_grid_events": 0, "mask_grid_positive_patches": 0,
            "mask_grid_coverage_sum": 0.0, "mask_top32_coverage_sum": 0.0,
            "mask_outside_top32_coverage_sum": 0.0,
            "native_candidates_before_spatial": 0, "candidates_removed_by_mask": 0,
            "native_candidates_after_spatial": 0, "zero_effective_write_events": 0,
            "inserted": 0, "merged": 0, "replaced": 0, "skipped": 0,
        }
        self.write_receipts: list[dict[str, Any]] = []

    def commit_queried_event(self, *, event_id: str, source_group: str, position: int,
                             label: int, c0_score: float, threshold: float,
                             candidates: Sequence[CandidateTemplate],
                             rich: RichEvidence | None = None,
                             candidate_preparer: Callable[..., Sequence[CandidateTemplate]] | None = None
                             ) -> dict[str, Any]:
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError("the broker may reveal only Binary 0/1")
        if len(candidates) != 32 or len({c.patch_id for c in candidates}) != 32:
            raise ValueError("the native correction seam must provide the frozen C0 Top-32 exactly once")
        if label == 1:
            self.stats["queried_defect_events"] += 1
        outcome = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}[
            (int(label), int(float(c0_score) >= float(threshold)))]
        prepared_full = (tuple(candidate_preparer(
            candidates=candidates, label=int(label), outcome=outcome,
            c0_score=float(c0_score), threshold=float(threshold),
            allowed_patch_ids=None)) if candidate_preparer else tuple(candidates))
        if len(prepared_full) != 32 or [c.patch_id for c in prepared_full] != [c.patch_id for c in candidates]:
            raise ValueError("native C1 preparation must preserve all 32 Top-32 identities and order")
        native_before = [c for c in prepared_full if c.native_gate_passed]
        selected = list(native_before)
        use_mask = self.branch in {"B1", "B2"} and label == 1 and rich is not None
        mask_grid_complete = False
        mask_grid_positive = 0
        mask_grid_sum = 0.0
        mask_top32_sum = 0.0
        mask_outside_top32_sum = 0.0
        mask_top32_share = None
        if use_mask:
            if rich.mask_status == "VALID":
                self.stats["mask_valid"] += 1
                coverage_by_id = {int(pid): float(value)
                                  for pid, value in rich.patch_coverage.items()}
                mask_grid_complete = set(coverage_by_id) == set(range(GRID_SIDE * GRID_SIDE))
                mask_grid_positive = sum(value > 0.0 for value in coverage_by_id.values())
                mask_grid_sum = float(sum(coverage_by_id.values()))
                top32_ids = {c.patch_id for c in candidates}
                mask_top32_sum = float(sum(value for pid, value in coverage_by_id.items()
                                           if pid in top32_ids))
                mask_outside_top32_sum = max(0.0, mask_grid_sum - mask_top32_sum)
                mask_top32_share = (mask_top32_sum / mask_grid_sum) if mask_grid_sum > 0 else None
                if mask_grid_complete:
                    self.stats["mask_complete_grid_events"] += 1
                self.stats["mask_grid_positive_patches"] += mask_grid_positive
                self.stats["mask_grid_coverage_sum"] += mask_grid_sum
                self.stats["mask_top32_coverage_sum"] += mask_top32_sum
                self.stats["mask_outside_top32_coverage_sum"] += mask_outside_top32_sum
                intersections = {int(pid) for pid, coverage in rich.patch_coverage.items()
                                 if float(coverage) > 0.0}
                self.stats["mask_top32_intersections"] += len(
                    intersections.intersection(c.patch_id for c in candidates))
                prepared_spatial = (tuple(candidate_preparer(
                    candidates=candidates, label=int(label), outcome=outcome,
                    c0_score=float(c0_score), threshold=float(threshold),
                    allowed_patch_ids=intersections)) if candidate_preparer else prepared_full)
                if (len(prepared_spatial) != 32 or
                        [c.patch_id for c in prepared_spatial] != [c.patch_id for c in candidates]):
                    raise ValueError("spatial C1 preparation changed the frozen Top-32 identity/order")
                selected = [c for c in prepared_spatial
                            if c.native_gate_passed and c.patch_id in intersections]
                self.stats["candidates_removed_by_mask"] += len(native_before) - len(selected)
            else:
                self.stats["mask_missing" if rich.mask_status == "MISSING" else "mask_invalid"] += 1
                self.stats["binary_fallback"] += 1
        self.stats["native_candidates_before_spatial"] += len(native_before)
        self.stats["native_candidates_after_spatial"] += len(selected)

        receipts = []
        for candidate in selected:
            bound_types: tuple[str, ...] = ()
            if (self.branch in {"B1", "B2"} and label == 1 and rich is not None
                    and rich.mask_status == "VALID" and rich.type_revealed
                    and float(rich.patch_coverage.get(candidate.patch_id, 0.0)) > 0.0):
                # Only an explicit region-to-Type mapping gives this candidate a Type.
                bound_types = tuple(sorted(set(map(str, rich.patch_type_bindings.get(candidate.patch_id, ())))))
            write = self.memory.write(
                candidate, sign=1 if label else -1, event_id=event_id,
                source_group=source_group, position=position, outcome=outcome,
                confirmed_types=bound_types)
            receipts.append({"patch_id": candidate.patch_id, **write})
            status = str(write["status"])
            if status.startswith("INSERTED"):
                self.stats["inserted"] += 1
            elif status == "MERGED":
                self.stats["merged"] += 1
            elif status.startswith("REPLACED"):
                self.stats["replaced"] += 1
            elif status.startswith("SKIPPED"):
                self.stats["skipped"] += 1
        if not receipts:
            self.stats["zero_effective_write_events"] += 1
        record = {"event_id": event_id, "source_group": source_group,
                  "position": int(position), "branch": self.branch,
                  "binary_label": int(label), "outcome": outcome,
                  "mask_status": rich.mask_status if use_mask and rich else "NOT_REQUESTED",
                  "mask_grid_complete": bool(mask_grid_complete),
                  "mask_grid_positive_patches": int(mask_grid_positive),
                  "mask_grid_coverage_sum": float(mask_grid_sum),
                  "mask_top32_coverage_sum": float(mask_top32_sum),
                  "mask_outside_top32_coverage_sum": float(mask_outside_top32_sum),
                  "mask_top32_share_of_grid_coverage": mask_top32_share,
                  "mask_top32_intersections": int(sum(
                      1 for c in candidates if rich and rich.patch_coverage.get(c.patch_id, 0.0) > 0.0)),
                  "native_candidates_before_spatial": len(native_before),
                  "native_candidates_after_spatial": len(selected),
                  "write_count": len(receipts), "writes": receipts,
                  "state_sha256_after": self.memory.state_digest()}
        self.write_receipts.append(record)
        return record
