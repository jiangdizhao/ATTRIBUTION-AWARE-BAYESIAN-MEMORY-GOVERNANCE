"""Small source-bound transcription of the frozen C1 write preparation.

The previous backend computes feature normalization and dN against its native
normal banks.  It supplies the exact frozen Top-32 vectors and dN values here;
this helper applies the registered R6/R2 coefficient and admission recipe to
that input.  It does not build or score a normal bank.
"""
from __future__ import annotations

from dataclasses import replace
import math
from typing import Sequence

import numpy as np

from .core import CandidateTemplate


OUTCOME_WEIGHT = {"FP": 1.30, "FN": 1.20, "TN": 0.60, "TP": 0.80}


def prepare_native_candidates(*, candidates: Sequence[CandidateTemplate], label: int,
                              outcome: str, c0_score: float, threshold: float,
                              allowed_patch_ids: set[int] | None = None,
                              beta_scale: float = 0.50,
                              beta_min: float = 0.02, beta_max: float = 0.20,
                              positive_d_n_floor: float = 0.12,
                              negative_d_n_floor: float = 0.10,
                              patch_beta_floor: float = 0.75,
                              patch_beta_cap: float = 1.25,
                              patch_beta_power: float = 1.0,
                              radius: float = 0.10, kappa: float = 1.0
                              ) -> tuple[CandidateTemplate, ...]:
    """Prepare exactly the input candidates after the optional spatial gate.

    Positive mask filtering is supplied through `allowed_patch_ids` and occurs
    before the native dN gate and event-local patch-beta normalization.  This
    is the required B1/B2 order.  With `None`, the original full Top-32 path is
    prepared.  The returned sequence remains all 32 positions, while rejected
    entries carry `native_gate_passed=False` and cannot be written.
    """
    if isinstance(label, bool) or label not in (0, 1):
        raise ValueError("Binary label must be 0 or 1")
    if len(candidates) != 32 or len({x.patch_id for x in candidates}) != 32:
        raise ValueError("C1 preparation requires the frozen Top-32 exactly once")
    outcome = str(outcome).upper()
    if outcome not in OUTCOME_WEIGHT:
        raise ValueError("C1 outcome must be FP/FN/TN/TP")
    numeric = (c0_score, threshold, beta_scale, beta_min, beta_max,
               positive_d_n_floor, negative_d_n_floor, patch_beta_floor,
               patch_beta_cap, patch_beta_power, radius, kappa)
    if not all(math.isfinite(float(x)) for x in numeric):
        raise ValueError("native C1 recipe inputs must be finite")

    sign = 1 if label == 1 else -1
    floor = positive_d_n_floor if sign > 0 else negative_d_n_floor
    selected = [candidate for candidate in candidates
                if (allowed_patch_ids is None or candidate.patch_id in allowed_patch_ids)
                and float(candidate.d_n) >= float(floor)]
    d_n_values = np.asarray([candidate.d_n for candidate in selected], dtype=np.float32)
    if selected:
        margin = abs(float(c0_score) - float(threshold))
        base = float(np.clip(float(beta_scale) * margin, beta_min, beta_max))
        beta_abs = float(np.clip(base * max(float(OUTCOME_WEIGHT[outcome]), 1e-3),
                                 beta_min, beta_max))
        if len(selected) > 1:
            lo, hi = float(d_n_values.min()), float(d_n_values.max())
            if hi > lo + 1e-12:
                z = np.clip((d_n_values - lo) / (hi - lo + 1e-12), 0.0, 1.0)
            else:
                z = np.full_like(d_n_values, 0.5)
            z = np.power(z, max(0.25, float(patch_beta_power)))
            multipliers = np.clip(
                float(patch_beta_floor) + (float(patch_beta_cap) - float(patch_beta_floor)) * z,
                min(float(patch_beta_floor), float(patch_beta_cap)),
                max(float(patch_beta_floor), float(patch_beta_cap)))
        else:
            multipliers = np.ones(1, dtype=np.float32)
        beta_by_id = {candidate.patch_id: float(beta_abs * float(multiplier))
                      for candidate, multiplier in zip(selected, multipliers)}
    else:
        beta_by_id = {}

    return tuple(replace(candidate,
                         native_gate_passed=candidate.patch_id in beta_by_id,
                         beta_abs=beta_by_id.get(candidate.patch_id, 0.0),
                         radius=float(radius), kappa=float(kappa))
                 for candidate in candidates)
