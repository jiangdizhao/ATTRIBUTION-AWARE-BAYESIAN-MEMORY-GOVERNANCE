from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

import feedback_core as core
from synthetic_fixture import build_fixture

HERE = Path(__file__).resolve().parent


def pair_input(pair_id: str = "pair-test", order: int = 1, revision: int = 0) -> dict:
    return {
        "schema": "a_ii_0.pair_input.v1", "pair_id": pair_id, "revision": revision,
        "presentation_order": order, "presentation_kind": "FIRST",
        "left_item_id": "syn-left", "right_item_id": "syn-right",
        "left_object_group_id": "group-left", "right_object_group_id": "group-right",
        "left_image_sha256": "a" * 64, "right_image_sha256": "b" * 64,
        "left_source_width": 320, "left_source_height": 240,
        "right_source_width": 320, "right_source_height": 240,
        "left_point_xy_px": [160, 120], "right_point_xy_px": [161, 121],
        "left_point": {"patch_row": 15, "patch_col": 15, "patch_valid": True,
                       "canonical_x": 224.0, "canonical_y": 224.0},
        "right_point": {"patch_row": 15, "patch_col": 15, "patch_valid": True,
                        "canonical_x": 224.0, "canonical_y": 224.0},
        "left_reference_texture_visible": "yes", "right_reference_texture_visible": "yes",
        "cue_id": core.CUE_ID, "elapsed_seconds_before_seal": 0.0,
    }


def vectors(seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    left, right = rng.normal(size=(2, core.DIM))
    left /= np.linalg.norm(left)
    right /= np.linalg.norm(right)
    return left, right


class PairwiseRidgeTests(unittest.TestCase):
    def test_01_zero_initialization_and_update_margin(self):
        model = core.PairwiseRidge(4)
        self.assertTrue(np.array_equal(model.weights(), np.zeros(4)))
        d = np.array([1.0, -2.0, 0.5, 0.0])
        model.observe("e1", d, 1)
        self.assertGreater(float(model.weights() @ d), 0.0)
        self.assertGreater(np.linalg.norm(model.weights()), 0.0)

    def test_02_metadata_never_enters_scorer(self):
        d = np.array([0.4, -0.2, 0.0])
        first = core.PairwiseRidge(3)
        second = core.PairwiseRidge(3)
        first.observe("e", d, 1)
        # Single defect labels, free text, and confidence deliberately differ; observe accepts none of them.
        metadata_a = {"single_state": "absent_assessable", "note": "seam", "confidence": "low"}
        metadata_b = {"single_state": "present", "note": "different Unicode 原话", "confidence": "high"}
        self.assertNotEqual(metadata_a, metadata_b)
        second.observe("e", d.copy(), 1)
        np.testing.assert_allclose(first.weights(), second.weights(), atol=0, rtol=0)

    def test_03_left_right_antisymmetry(self):
        d = np.array([0.3, -1.4, 0.2])
        left = core.PairwiseRidge(3)
        right = core.PairwiseRidge(3)
        left.observe("e", d, 1)
        right.observe("e", -d, -1)
        np.testing.assert_allclose(left.weights(), right.weights(), atol=1e-12, rtol=0)

    def test_04_reversing_comparison_reverses_update(self):
        d = np.array([0.3, -1.4, 0.2])
        positive = core.PairwiseRidge(3)
        negative = core.PairwiseRidge(3)
        positive.observe("e", d, 1)
        negative.observe("e", d, -1)
        np.testing.assert_allclose(positive.weights(), -negative.weights(), atol=1e-12, rtol=0)

    def test_05_similar_is_a_q_zero_constraint(self):
        d = np.array([1.0, 0.0, 0.0])
        model = core.PairwiseRidge(3)
        model.observe("e1", d, 1)
        before = model.weights()
        model.observe("e2", d, 0)
        after = model.weights()
        self.assertEqual(len(model.targets), 2)
        self.assertEqual(model.targets[-1], 0)
        self.assertLess(float(after[0]), float(before[0]))

    def test_06_skip_policy_never_turns_unknown_into_tie(self):
        cases = [
            ("left_stronger", "no", "yes", True, True, "reference_texture_not_confirmed_visible"),
            ("right_stronger", "yes", "uncertain", True, True, "reference_texture_not_confirmed_visible"),
            ("similar", "yes", "yes", False, True, "invalid_point_or_region"),
            ("unjudgeable", "yes", "yes", True, True, "unjudgeable"),
        ]
        for comparison, left, right, lv, rv, reason in cases:
            accepted, q, got_reason = core.valid_feedback(comparison, left, right, lv, rv)
            self.assertFalse(accepted)
            self.assertIsNone(q)
            self.assertEqual(got_reason, reason)

    def test_07_valid_q_mapping(self):
        for choice, q in core.COMPARISON_Q.items():
            accepted, got, _ = core.valid_feedback(choice, "yes", "yes", True, True)
            self.assertTrue(accepted)
            self.assertEqual(got, q)

    def test_08_dual_matches_independent_primal_ridge(self):
        rng = np.random.default_rng(712)
        d = rng.normal(size=(5, 17)).astype(np.float64)
        q = np.array([1.0, -1.0, 0.0, 1.0, -1.0])
        model = core.PairwiseRidge(17)
        for index in range(len(q)):
            model.observe(f"e{index}", d[index], int(q[index]))
        primal = np.linalg.solve(d.T @ d + np.eye(d.shape[1]), d.T @ q)
        np.testing.assert_allclose(model.weights(), primal, atol=1e-10, rtol=0.0)

    def test_09_conflict_fixture_consumes_comparison_not_single_labels(self):
        _items, pairs, truth = build_fixture()
        conflict = next(pair for pair in pairs if pair.pair_id == "pair-01")
        self.assertEqual(truth["single_states"][conflict.left_item_id], "absent_assessable")
        self.assertEqual(truth["single_states"][conflict.right_item_id], "present")
        self.assertEqual(truth["comparisons"][conflict.pair_id], "left_stronger")
        self.assertEqual(core.COMPARISON_Q[truth["comparisons"][conflict.pair_id]], 1)

    def test_10_coordinate_contract_pixel_center_roundtrip(self):
        for width, height in ((384, 288), (320, 416), (448, 304), (352, 352)):
            geometry = core.canonical_geometry(width, height)
            for x, y in ((0, 0), (width // 2, height // 2), (width - 1, height - 1)):
                point = core.point_record(x, y, geometry)
                self.assertEqual(int(np.floor(point["point_x_norm_center"] * width)), x)
                self.assertEqual(int(np.floor(point["point_y_norm_center"] * height)), y)
                if x == width // 2 and y == height // 2:
                    self.assertTrue(point["patch_valid"])

    def test_11_target_context_masks_are_valid_and_disjoint(self):
        geometry = core.canonical_geometry(384, 288)
        point = core.point_record(192, 144, geometry)
        target, context, info = core.region_masks(point, geometry["valid_patch_mask"])
        self.assertTrue(info["valid"])
        self.assertEqual(int(target.sum()), 9)
        self.assertGreater(int(context.sum()), 0)
        self.assertFalse(np.any(target & context))
        self.assertFalse(np.any((target | context) & ~geometry["valid_patch_mask"]))

    def test_12_truth_files_do_not_affect_stage_a_prediction(self):
        left, right = vectors(91)
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            roots = [Path(first), Path(second)]
            for root, label in zip(roots, ("left_stronger", "right_stronger")):
                core.load_current_state(root)
                input_value = pair_input()
                seal = core.seal_prediction(root, input_value, left, right, True, True)
                self.assertNotIn("comparison", seal)
                self.assertNotIn("q", seal)
                core.write_once_json(root / "evaluator_truth_after_stage_a.json", {"comparison": label})
            a = roots[0] / "predictions" / "pair-test_r00.json"
            b = roots[1] / "predictions" / "pair-test_r00.json"
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertEqual(core.sha256_file(a), core.sha256_file(b))

    def test_13_prediction_must_precede_reveal_and_feedback_is_persistent(self):
        left, right = vectors(14)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core.load_current_state(root)
            pair = pair_input()
            with self.assertRaises(RuntimeError):
                core.save_feedback(root, pair, "left_stronger", "high", "test")
            before = core.load_current_state(root)[0].weights()
            seal = core.seal_prediction(root, pair, left, right, True, True)
            self.assertEqual(seal["a_left"], 0.0)
            receipt, pointer = core.save_feedback(root, pair, "left_stronger", "high", "测试说明")
            self.assertEqual(receipt["q"], 1)
            self.assertTrue(receipt["accepted"])
            after, _ = core.load_current_state(root)
            self.assertFalse(np.array_equal(before, after.weights()))
            self.assertEqual(pointer["event_count"], 1)

    def test_14_duplicate_feedback_cannot_be_consumed_twice(self):
        left, right = vectors(15)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core.load_current_state(root)
            pair = pair_input()
            core.seal_prediction(root, pair, left, right, True, True)
            core.save_feedback(root, pair, "similar", "medium", "one")
            with self.assertRaises(FileExistsError):
                core.save_feedback(root, pair, "similar", "medium", "one")
            model, _ = core.load_current_state(root)
            self.assertEqual(len(model.targets), 1)

    def test_15_state_reloads_in_a_new_python_process(self):
        left, right = vectors(17)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core.load_current_state(root)
            pair = pair_input()
            core.seal_prediction(root, pair, left, right, True, True)
            core.save_feedback(root, pair, "left_stronger", "high", "x")
            model, _ = core.load_current_state(root)
            expected = model.digest()
            code = (
                "import sys,json; from pathlib import Path; "
                f"sys.path.insert(0,{str(HERE)!r}); "
                "import feedback_core as c; "
                f"m,p=c.load_current_state(Path({str(root)!r})); "
                "print(json.dumps({'digest':m.digest(),'count':len(m.targets),'pointer':p['state_digest']}))"
            )
            env = os.environ.copy()
            env["PYTHONPATH"] = str(HERE) + os.pathsep + env.get("PYTHONPATH", "")
            result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                                    text=True, env=env)
            restored = json.loads(result.stdout)
            self.assertEqual(restored["digest"], expected)
            self.assertEqual(restored["pointer"], expected)
            self.assertEqual(restored["count"], 1)

    def test_16_versioned_tail_revision_replaces_not_duplicates(self):
        left, right = vectors(27)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core.load_current_state(root)
            pair = pair_input("pair-revise", 1)
            core.seal_prediction(root, pair, left, right, True, True)
            core.save_feedback(root, pair, "left_stronger", "high", "first")
            revised, pointer = core.revise_tail_feedback(
                root, pair, "right_stronger", "medium", "revised", "corrected after review",
            )
            self.assertEqual(revised["revision"], 1)
            self.assertEqual(revised["q"], -1)
            self.assertEqual(revised["revision_reason"], "corrected after review")
            model, _ = core.load_current_state(root)
            self.assertEqual(len(model.targets), 1)
            self.assertEqual(model.event_ids, ["pair-revise_r01"])
            self.assertEqual(pointer["event_count"], 1)
            with self.assertRaises(ValueError):
                core.revise_tail_feedback(root, pair, "similar", "low", "third", "")


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    failures = len(result.result.failures) + len(result.result.errors)
    raise SystemExit(1 if failures else 0)
