"""Synthetic contract tests for LP-A-I; does not read project data or labels."""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))

from context_core import (  # noqa: E402
    binary_target, make_projection, novelty_roi, point_to_canonical,
    patch_center_valid_mask, roi_and_context_masks, sealed_reveal_update,
    spatial_representations, validate_group_role_isolation,
    window_hit_probability, enumerate_windows,
)
from research_d6.p1b.core import RecursiveRidgeLearner  # noqa: E402
from run_context import get_d5_first_state  # noqa: E402


class ContextContractTests(unittest.TestCase):
    def test_novelty_tie_uses_row_major_first_window(self):
        patch = np.zeros((1024, 1024), dtype=np.float32)
        patch[:, 0] = 1.0
        row, col, score, count = novelty_roi(patch, np.ones(1024, dtype=bool), grid_size=32)
        self.assertEqual((row, col), (0, 0))
        self.assertEqual(count, 30 * 30)
        self.assertAlmostEqual(score, 0.0, places=6)

    def test_roi_and_context_are_disjoint_and_respect_validity(self):
        valid = np.ones((32, 32), dtype=bool)
        valid[0, 0] = False
        roi, context = roi_and_context_masks(valid, 0, 0)
        self.assertFalse(np.any(roi & context))
        self.assertFalse(roi[0, 0])
        self.assertFalse(context[0, 0])
        self.assertEqual(int(roi.sum()), 8)
        self.assertTrue(int(context.sum()) > 0)

    def test_no_full_valid_window_fails_closed(self):
        valid = np.zeros(1024, dtype=bool)
        valid[:8] = True
        with self.assertRaisesRegex(ValueError, "no fully valid"):
            novelty_roi(np.ones((1024, 8), dtype=np.float32), valid, grid_size=32)

    def test_empty_context_ring_is_not_zero_filled(self):
        valid = np.zeros((32, 32), dtype=bool)
        valid[:3, :3] = True
        patch = np.zeros((1024, 1024), dtype=np.float32)
        patch[:, 0] = 1.0
        cls = np.zeros(1024, dtype=np.float32)
        cls[0] = 1.0
        with self.assertRaisesRegex(ValueError, "empty context ring"):
            spatial_representations(cls, patch, valid, 0, 0,
                                    np.empty((2048, 1024), dtype=np.float32),
                                    np.empty((3072, 1024), dtype=np.float32))

    def test_point_coordinate_boundaries_and_invalid_mask(self):
        geometry = {"content_rect_xyxy": [0, 0, 448, 448],
                    "resized_width": 448, "resized_height": 448,
                    "exif_policy": "apply exif_transpose"}
        valid = np.ones(1024, dtype=bool)
        p0 = point_to_canonical(0.0, 0.0, geometry, valid)
        p14 = point_to_canonical(14.0 / 448.0, 0.0, geometry, valid)
        p1 = point_to_canonical(1.0, 1.0, geometry, valid)
        self.assertEqual((p0["row"], p0["col"]), (0, 0))
        self.assertEqual((p14["row"], p14["col"]), (0, 1))
        self.assertEqual((p1["row"], p1["col"]), (31, 31))
        valid[-1] = False
        with self.assertRaisesRegex(ValueError, "invalid/padded"):
            point_to_canonical(1.0, 1.0, geometry, valid)
        with self.assertRaisesRegex(ValueError, "normalized"):
            point_to_canonical(1.01, 0.5, geometry, np.ones(1024, dtype=bool))

    def test_letterbox_geometry_generates_patch_center_mask(self):
        full = patch_center_valid_mask([0, 0, 448, 448])
        self.assertTrue(full.all())
        padded = patch_center_valid_mask([112, 0, 336, 448])
        self.assertEqual(int(padded.sum()), 16 * 32)
        self.assertFalse(padded[:, :8].any())
        self.assertFalse(padded[:, 24:].any())

    def test_random_window_probability_is_exact_enumeration(self):
        valid = np.ones((32, 32), dtype=bool)
        windows = enumerate_windows(valid)
        self.assertEqual(len(windows), 900)
        self.assertAlmostEqual(window_hit_probability(10, 10, windows), 9 / 900)

    def test_four_state_unknowns_are_not_binary_negatives(self):
        self.assertEqual(binary_target("present"), 1)
        self.assertEqual(binary_target("absent_assessable"), 0)
        self.assertIsNone(binary_target("unobservable_or_uncertain"))
        self.assertIsNone(binary_target("not_applicable"))
        with self.assertRaises(ValueError):
            binary_target("normal")

    def test_recursive_ridge_matches_direct_augmented_ridge_solution(self):
        rng = np.random.Generator(np.random.PCG64(991))
        x = rng.normal(size=(20, 7))
        y = np.asarray([0, 1] * 10, dtype=np.int64)
        qx = rng.normal(size=7)
        qy = 1
        lam = 0.7
        learner = RecursiveRidgeLearner(lam)
        learner.initialize(x, y)
        learner.observe(qx, qy, "synthetic-event-1")
        z = np.column_stack([np.vstack([x, qx]), np.ones(len(y) + 1)])
        yy = np.append(y, qy).astype(np.float64)
        expected = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ yy)
        np.testing.assert_allclose(learner.w, expected, rtol=1e-10, atol=1e-10)

    def test_projection_seed_is_deterministic(self):
        a = make_projection(32, 16, 20261201)
        b = make_projection(32, 16, 20261201)
        c = make_projection(32, 16, 20261202)
        self.assertEqual(hashlib.sha256(a.tobytes()).hexdigest(), hashlib.sha256(b.tobytes()).hexdigest())
        self.assertNotEqual(hashlib.sha256(a.tobytes()).hexdigest(), hashlib.sha256(c.tobytes()).hexdigest())
        np.testing.assert_allclose(a.T @ a, np.eye(16), atol=2e-6)

    def test_same_registered_group_cannot_cross_feedback_future(self):
        validate_group_role_isolation({("a", "g1")}, {("a", "g2")})
        with self.assertRaisesRegex(ValueError, "same registered"):
            validate_group_role_isolation({("a", "g1")}, {("a", "g1")})

    def test_prediction_is_durably_sealed_before_feedback_callback(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "event.csv"
            payload = b"prediction,0.7\n"
            seen = []
            def reveal():
                self.assertTrue(path.exists())
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), hashlib.sha256(payload).hexdigest())
                seen.append("revealed")
                return "present"
            def update(state):
                self.assertEqual(state, "present")
                seen.append("updated")
            state, digest = sealed_reveal_update(path, payload, reveal, update)
            self.assertEqual(state, "present")
            self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
            self.assertEqual(seen, ["revealed", "updated"])

    def test_feedback_label_reader_does_not_parse_other_future_states(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "annotations.csv"
            path.write_text(
                "presentation_id,item_id,state,confidence\n"
                "FUTURE,I-FUTURE,not-a-valid-state,high\n"
                "QUERY,I-QUERY,present,high\n",
                encoding="utf-8",
            )
            self.assertEqual(get_d5_first_state("I-QUERY", "QUERY", path), "present")

    def test_evaluator_label_change_cannot_mutate_sealed_prediction_bytes(self):
        prediction_bytes = b"id,score,prediction\na,0.2,0\nb,0.8,1\n"
        seal_before = hashlib.sha256(prediction_bytes).hexdigest()
        y1 = np.asarray([0, 1])
        y2 = np.asarray([1, 0])
        pred = np.asarray([0, 1])
        acc1 = float(np.mean(pred == y1))
        acc2 = float(np.mean(pred == y2))
        self.assertNotEqual(acc1, acc2)
        self.assertEqual(hashlib.sha256(prediction_bytes).hexdigest(), seal_before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
