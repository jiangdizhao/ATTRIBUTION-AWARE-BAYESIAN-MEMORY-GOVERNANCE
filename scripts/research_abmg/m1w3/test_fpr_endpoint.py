"""Synthetic tests for exact, tie-preserving FPR-cap threshold selection."""
from __future__ import annotations

import unittest

import numpy as np

from scripts.research_abmg.m1w3.evaluate_offline_fpr import fpr_capped_threshold


class FprEndpointTests(unittest.TestCase):
    def test_equal_scores_are_never_split_to_fake_an_operating_point(self):
        labels = np.asarray([1, 1, 0, 0], dtype=np.int64)
        scores = np.asarray([0.9, 0.8, 0.8, 0.1], dtype=np.float64)
        tau, result = fpr_capped_threshold(labels, scores, alpha=0.25)
        self.assertEqual(tau, 0.9)
        self.assertEqual((result["TP"], result["FP"], result["FN"]), (1, 0, 1))
        self.assertLessEqual(result["actual_FPR"], 0.25)
        self.assertEqual(result["achievable_operating_points_enumerated"], 4)

    def test_all_negative_boundary_is_available_when_every_score_is_tied(self):
        labels = np.asarray([1, 0, 1, 0], dtype=np.int64)
        scores = np.asarray([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
        tau, result = fpr_capped_threshold(labels, scores, alpha=0.0)
        self.assertGreater(tau, 0.5)
        self.assertTrue(result["threshold_is_all_negative_boundary"])
        self.assertEqual((result["TP"], result["TN"], result["FP"], result["FN"]),
                         (0, 2, 0, 2))


if __name__ == "__main__":
    unittest.main()
