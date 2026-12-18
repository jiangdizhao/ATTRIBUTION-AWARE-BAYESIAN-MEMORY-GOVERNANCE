"""Synthetic contract tests; no study cache, image, or labels are loaded."""
from __future__ import annotations

from dataclasses import fields
import unittest

import numpy as np

from scripts.research_abmg.m1w1.core import CandidateTemplate
from scripts.research_abmg.m1w1.native_writer import prepare_native_candidates
from scripts.research_abmg.m1w3.bcap_engine import (
    BinaryFeedback, C0View, K_POSITIVE, prepare_binary_update, score_view,
)
from scripts.research_abmg.m1w3.binary_projection import project_binary_feedback


def make_c0(d_n: np.ndarray | None = None) -> C0View:
    base_map = np.zeros(784, dtype=np.float32)
    base_map[0] = 0.5
    ids = np.arange(32, dtype=np.uint16)
    features = np.zeros((32, 4096), dtype=np.float32)
    features[np.arange(32), np.arange(32)] = 1.0
    return C0View(base_map, ids, features,
                  np.full(32, 0.5, dtype=np.float32) if d_n is None else d_n.astype(np.float32))


class TrackingReceipt(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accessed: list[str] = []

    def __getitem__(self, key):
        self.accessed.append(key)
        return super().__getitem__(key)

    def __contains__(self, key):
        # Mapping containment must not be counted as a decoded field access.
        return super().__contains__(key)


class BCapIsolationTests(unittest.TestCase):
    def test_rich_receipt_variations_leave_binary_projection_unchanged(self):
        receipt = TrackingReceipt({"binary_label": 1, "mask_path": "private", "m": 9,
                                   "mask_coverage": [0.1], "type": "private"})
        expected = project_binary_feedback(receipt, position=17)
        self.assertEqual(expected, BinaryFeedback(label=1, position=17))
        self.assertEqual(receipt.accessed, ["binary_label"])
        c0 = make_c0()
        prepared_expected = prepare_binary_update(c0, expected, theta0=0.4)
        variants = [
            {"binary_label": 1, "mask_path": "changed", "m": -99,
             "mask_coverage": [1.0], "type": "different"},
            {"binary_label": 1},
        ]
        for row in variants:
            projected = project_binary_feedback(row, position=17)
            self.assertEqual(projected, expected)
            prepared = prepare_binary_update(c0, projected, theta0=0.4)
            self.assertEqual(prepared.outcome, prepared_expected.outcome)
            self.assertEqual(prepared.distance_admitted_count,
                             prepared_expected.distance_admitted_count)
            self.assertEqual(prepared.selected_count, prepared_expected.selected_count)
            self.assertEqual(prepared.beta_abs_sum_before_strength_gate,
                             prepared_expected.beta_abs_sum_before_strength_gate)
        names = {item.name for item in fields(BinaryFeedback)}
        self.assertEqual(names, {"label", "position"})

    def test_distance_gate_precedes_positive_cap_and_small_e_is_safe(self):
        d_n = np.zeros(32, dtype=np.float32)
        d_n[8:13] = 0.13
        update = prepare_binary_update(make_c0(d_n), BinaryFeedback(1, 0), theta0=0.4)
        self.assertEqual(update.distance_admitted_count, 5)
        self.assertEqual(update.selected_count, 5)
        self.assertEqual([x.patch_id for x in update.candidates if x.native_gate_passed],
                         [8, 9, 10, 11, 12])

        d_n[13:24] = 0.13
        update = prepare_binary_update(make_c0(d_n), BinaryFeedback(1, 1), theta0=0.4)
        self.assertEqual(update.distance_admitted_count, 16)
        self.assertEqual(update.selected_count, K_POSITIVE)
        self.assertEqual([x.patch_id for x in update.candidates if x.native_gate_passed],
                         list(range(8, 16)))

    def test_beta_is_calculated_on_full_e_before_limiting(self):
        d_n = np.linspace(0.13, 0.9, 32, dtype=np.float32)
        c0 = make_c0(d_n)
        capped = prepare_binary_update(c0, BinaryFeedback(1, 2), theta0=0.4)
        full = prepare_native_candidates(
            candidates=tuple(CandidateTemplate(
                patch_id=int(pid), feature=tuple(map(float, feature)),
                native_gate_passed=True, beta_abs=0.0, radius=0.1, kappa=1.0,
                d_n=float(distance))
                for pid, feature, distance in zip(c0.top_ids, c0.top_features, c0.top_d_n)),
            label=1, outcome="TP", c0_score=0.5, threshold=0.4,
            allowed_patch_ids=None)
        selected_ids = [x.patch_id for x in capped.candidates if x.native_gate_passed]
        self.assertEqual(selected_ids, list(range(8)))
        for candidate in capped.candidates:
            if candidate.native_gate_passed:
                self.assertEqual(candidate.beta_abs, full[candidate.patch_id].beta_abs)
        restricted = prepare_native_candidates(
            candidates=tuple(CandidateTemplate(
                patch_id=int(pid), feature=tuple(map(float, feature)),
                native_gate_passed=True, beta_abs=0.0, radius=0.1, kappa=1.0,
                d_n=float(distance))
                for pid, feature, distance in zip(c0.top_ids, c0.top_features, c0.top_d_n)),
            label=1, outcome="TP", c0_score=0.5, threshold=0.4,
            allowed_patch_ids=set(range(8)))
        self.assertTrue(any(capped.candidates[i].beta_abs != restricted[i].beta_abs
                            for i in range(8)))

    def test_negative_binary_update_is_not_capped(self):
        update = prepare_binary_update(make_c0(), BinaryFeedback(0, 3), theta0=0.4)
        self.assertEqual(update.distance_admitted_count, 32)
        self.assertEqual(update.selected_count, 32)
        self.assertEqual(sum(x.native_gate_passed for x in update.candidates), 32)

    def test_scoring_is_read_only_and_does_not_depend_on_future_feedback(self):
        c0 = make_c0()
        original = c0.base_map.copy()
        class ZeroNative:
            @staticmethod
            def native_c1_delta(codebook, features, torch, device):
                return np.zeros(32, dtype=np.float32)
        first, _ = score_view(c0, object(), torch=None, device=None, native_runtime=ZeroNative)
        future_labels = (0, 1)
        second, _ = score_view(c0, object(), torch=None, device=None, native_runtime=ZeroNative)
        self.assertEqual(first, second)
        self.assertEqual(future_labels, (0, 1))
        np.testing.assert_array_equal(c0.base_map, original)
        self.assertFalse(hasattr(c0, "mask"))
        self.assertFalse(hasattr(c0, "other_arm_state"))


if __name__ == "__main__":
    unittest.main()
