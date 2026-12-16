from __future__ import annotations

import numpy as np

from common import (
    group_weighted_product_ber, intercept_delta, minimum_uniform_threshold_disagreement,
    stable_cosine_neighbor,
)


def test_intercept_closed_form_matches_direct_constraint():
    rng = np.random.default_rng(713)
    x = rng.normal(size=(17, 4))
    y = rng.integers(0, 2, size=17).astype(float)
    lam = 1.0
    z = np.column_stack([x, np.ones(len(x))])
    w0 = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ y)
    fx = x @ w0[:-1] + w0[-1]
    qx = rng.normal(size=(3, 4))
    qy = np.asarray([1, 0, 1], dtype=float)
    qscore = qx @ w0[:-1] + w0[-1]
    delta = intercept_delta(qscore, qy, len(y), lam)
    direct_b = (np.sum(y - x @ w0[:-1]) + np.sum(qy - qx @ w0[:-1])) / (len(y) + len(qy) + lam)
    assert abs((w0[-1] + delta) - direct_b) < 1e-12


def test_nn_group_exclusion_and_earliest_tie():
    q = np.asarray([1.0, 0.0])
    anchors = [
        {"event_index": 1, "image_id": "early", "product": "p", "sample_key": "g1", "x": q, "y": 0},
        {"event_index": 2, "image_id": "late", "product": "p", "sample_key": "g2", "x": q, "y": 1},
        {"event_index": 0, "image_id": "excluded", "product": "p", "sample_key": "gq", "x": q, "y": 1},
    ]
    winner, sim = stable_cosine_neighbor(q, anchors, ("p", "gq"))
    assert winner is not None and winner["image_id"] == "early" and sim == 1.0
    winner, _ = stable_cosine_neighbor(q, [anchors[2]], ("p", "gq"))
    assert winner is None


def test_group_weighting_and_threshold_rule():
    rows = [
        {"product": "p", "sample_key": "g1", "y": 1, "pred": 1},
        {"product": "p", "sample_key": "g1", "y": 1, "pred": 0},
        {"product": "p", "sample_key": "g2", "y": 0, "pred": 0},
    ]
    score, by_product = group_weighted_product_ber(rows, "pred")
    assert abs(score - 0.25) < 1e-12
    assert abs(by_product["p"]["ber_group_weighted"] - 0.25) < 1e-12
    result = minimum_uniform_threshold_disagreement([0.1, 0.2, 0.9], [0, 0, 1])
    assert result["minimum_disagreement"] == 0


if __name__ == "__main__":
    test_intercept_closed_form_matches_direct_constraint()
    test_nn_group_exclusion_and_earliest_tie()
    test_group_weighting_and_threshold_rule()
    print("3 synthetic mechanism tests passed")
