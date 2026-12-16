from __future__ import annotations

import numpy as np

from point_diagnostic import map_point, novelty_order, point_centered_window, random_k_hit_probability, windows


def test_exact_random_k_reference():
    assert abs(random_k_hit_probability(10, 2, 4) - 2.0 / 3.0) < 1e-12
    assert random_k_hit_probability(10, 2, 10) == 1.0
    assert random_k_hit_probability(10, 0, 4) == 0.0


def test_point_mapping_and_legal_centered_window():
    valid = np.zeros((32, 32), dtype=bool)
    valid[18, 17] = True
    geom = {"content_rect_xyxy": [14, 28, 462, 476], "resized_width": 448, "resized_height": 448}
    x, y, row, col = map_point(0.5, 0.5, geom, valid)
    assert (x, y, row, col) == (238.0, 252.0, 18, 17)
    # The synthetic valid region contains the mapped patch but no complete window.
    assert point_centered_window(windows(valid), row, col, x, y) is None
    valid[16:22, 15:21] = True
    x, y, row, col = map_point(0.5, 0.5, geom, valid)
    chosen = point_centered_window(windows(valid), row, col, x, y)
    assert chosen is not None and chosen[0] <= row < chosen[0] + 3 and chosen[1] <= col < chosen[1] + 3


def test_novelty_exact_tie_is_row_major():
    valid = np.zeros((32, 32), dtype=bool)
    valid[:4, :4] = True
    patches = np.zeros((1024, 1024), dtype=np.float32)
    patches[:, 0] = 1.0
    ordered = novelty_order(patches, valid, windows(valid))
    assert [(r, c) for _, r, c in ordered] == [(0, 0), (0, 1), (1, 0), (1, 1)]


if __name__ == "__main__":
    test_exact_random_k_reference()
    test_point_mapping_and_legal_centered_window()
    test_novelty_exact_tie_is_row_major()
    print("3 synthetic Point diagnostic tests passed")
