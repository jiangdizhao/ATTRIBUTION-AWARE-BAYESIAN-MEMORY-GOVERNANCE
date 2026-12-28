"""Synthetic inputs only."""
import unittest
from unittest.mock import Mock
import diagnose as d

np = d.np


class Synthetic(unittest.TestCase):
    def test_four_flips(self):
        for m, t, kind in [(3, 2, "score"), (0, -1, "threshold"), (3, -1, "either"),
                           (.8, .6, "joint")]:
            r = d.scalar(0, m, 1, t)
            self.assertEqual((r["bits"][3], r["kind"]), (1, kind))
        self.assertEqual(d.scalar(1, .6, .5, .8)["sens"], "M_only")

    def test_offsets(self):
        self.assertEqual(d.scalar(0, 2, 1, 3)["kind"], "score_offset")
        self.assertEqual(d.scalar(0, -2, 1, -1)["kind"], "threshold_offset")
        self.assertEqual(d.scalar(1, 2, 4, 5)["kind"], "exact_cancel")
        self.assertEqual(d.scalar(1, 2, 4, 6)["kind"], "partial_cancel")

    def test_equality_and_clipping(self):
        clipped = float(np.float32(.4)) + .01
        b = float(np.float32(clipped))
        self.assertLess(b, clipped)
        self.assertEqual(d.scalar(b, b, clipped, b)["bits"], [0, 0, 1, 1])

    def test_timing(self):
        self.assertEqual([d.effective([0, 5, 8], i) for i in [0, 4, 5, 7, 8]], [0, 0, 1, 1, 2])

    def test_joins(self):
        views = [dict(product="x", group_index=0, group_id="g", camera_id=i+1, event_id=i+1,
                      cache_row=i, state_signature="s", score=i, c0_score=i) for i in range(5)]
        obj = dict(product="x", group_index=0, group_id="g", view_event_ids=list(range(1, 6)),
                   score_source_state_signature={d.M: "s"}, object_scores={d.M: 4})
        self.assertEqual(d.parity(obj, views, d.M, 0), [5])
        for field in ("camera_id", "cache_row", "event_id", "state_signature"):
            bad = [v.copy() for v in views]
            bad[0][field] = bad[1][field] if field != "state_signature" else "other"
            with self.assertRaises(ValueError):
                d.parity(obj, bad, d.M, 0)

    def test_cache(self):
        with self.assertRaises(ValueError):
            d.validate_order(d.ORDER[::-1])
        b = np.zeros(784, dtype=np.float32)
        b[0], b[33:35] = .5, .45
        ids = np.arange(32, dtype=np.uint16)
        c = np.full(32, -.1, dtype=np.float32)
        v = dict(c0_score=.5, score=float(b[33]), winner_patch_id=33,
                 top32_ids_sha256=d.sha(ids.astype(np.int64).tobytes()))
        s = d.rebuild(b, ids, c, v)
        self.assertEqual(s.argmax(), 33)
        with self.assertRaises(ValueError):
            d.rebuild(b, ids[::-1], c, v)
        b[42] = .9
        with self.assertRaises(ValueError):
            d.rebuild(b, ids, c, v)

    def test_envelope(self):
        b, s = np.array([1., .2]), np.array([.3, .9])
        self.assertEqual(d.envelope(b, s, .9)["L"], .3)
        self.assertEqual(d.envelope(b, s, 1.)["category"], "mutable")
        self.assertEqual(d.envelope(b, s, .3)["category"], "forced_positive")

    def test_nonwinner(self):
        z = [d.necessary(b, s, c, .5) for b, s, c in [(.49, .49, 0), (.35, .4, .05)]]
        self.assertEqual([x["strict"] for x in z], [False, True])
        self.assertTrue(d.necessary(.3, .35, .05, .5)["ambiguous"])

    def test_missing(self):
        fake = Mock()
        fake.read_bytes.side_effect = FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            d.read(fake)
        with self.assertRaises(KeyError):
            d.selective(b'{"arms":[]}', {"labels"})

    def test_projection(self):
        self.assertEqual(d.selective(b'{"arms":{"skip":[1,2]},"labels":[1]}', {"labels"}),
                         {"labels": [1]})


if __name__ == "__main__":
    unittest.main()
