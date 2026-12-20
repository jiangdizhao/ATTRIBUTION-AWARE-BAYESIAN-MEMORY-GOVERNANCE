from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/research_d6/p1a_ii_feedback"))

import feedback_core as core
import r1_gui_session as session
from r1_gui_validation import reference_relation


class AII1GuiProtocolTests(unittest.TestCase):
    def test_frozen_contract_digest(self):
        self.assertEqual(core.sha256_file(session.CONTRACT), session.CONTRACT_SHA256)

    def test_one_repeat_adds_no_gateway_event(self):
        source_pairs = [
            {"pair_id": f"source-{i}", "presentation_order": i,
             "left_item_id": f"item-{2*i:02d}", "right_item_id": f"item-{2*i+1:02d}",
             "left_object_group_id": f"group-{2*i:02d}", "right_object_group_id": f"group-{2*i+1:02d}"}
            for i in range(1, 7)
        ]
        queue, events = session._queue_from_pairs(source_pairs)
        self.assertEqual(len(queue), 7)
        self.assertEqual(len(events), 6)
        repeat = queue[1]
        self.assertEqual(repeat["presentation_kind"], "REPEAT")
        self.assertEqual(repeat["logical_event_id"], queue[0]["logical_event_id"])
        self.assertEqual(repeat["left_item_id"], queue[0]["right_item_id"])

    def test_independent_point_reference_matches_frozen_relation_core(self):
        rng = np.random.default_rng(2191)
        tokens = rng.normal(size=(1024, 1024)).astype(np.float32)
        tokens /= np.linalg.norm(tokens.astype(np.float64), axis=1, keepdims=True).astype(np.float32)
        width, height = 384, 288
        from feedback_core import canonical_geometry, point_record
        geometry = canonical_geometry(width, height)
        point = point_record(271, 203, geometry)
        valid = np.asarray(geometry["valid_patch_mask"], dtype=bool)
        z_core, details = core.relation_from_tokens(tokens, point, valid)
        z_ref = reference_relation(tokens, valid, 271, 203, width, height)
        self.assertTrue(details["valid"])
        self.assertEqual([point["patch_row"], point["patch_col"]],
                         [z_ref["point"]["patch_row"], z_ref["point"]["patch_col"]])
        target, context, _origin = core.region_masks(point, valid)
        np.testing.assert_array_equal(target, z_ref["target"])
        np.testing.assert_array_equal(context, z_ref["context"])
        np.testing.assert_allclose(z_core, z_ref["z"], atol=2e-7, rtol=1e-6)

    def test_feedback_skip_and_q_zero_semantics(self):
        self.assertEqual(core.valid_feedback("similar", "yes", "yes", True, True),
                         (True, 0, ""))
        self.assertEqual(core.valid_feedback("unjudgeable", "yes", "yes", True, True),
                         (False, None, "unjudgeable"))
        self.assertEqual(core.valid_feedback("similar", "no", "yes", True, True),
                         (False, None, "reference_texture_not_confirmed_visible"))
        self.assertEqual(core.valid_feedback("left_stronger", "yes", "yes", True, False),
                         (False, None, "invalid_point_or_region"))

    def test_left_right_and_target_direction_reversal_is_equivalent(self):
        rng = np.random.default_rng(17)
        difference = rng.normal(size=core.DIM)
        model_a = core.PairwiseRidge()
        model_b = core.PairwiseRidge()
        model_a.observe("gui-swap-a", difference, 1)
        model_b.observe("gui-swap-b", -difference, -1)
        np.testing.assert_allclose(model_a.weights(), model_b.weights(), atol=1e-12, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
