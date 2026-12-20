import numpy as np
import pytest

from coralid.patches import detail_ratio, select_windows, window_positions


def _rect_mask(h=1200, w=1600, box=(100, 100, 700, 600)):
    m = np.zeros((h, w), dtype=bool)
    x, y, bw, bh = box
    m[y : y + bh, x : x + bw] = True
    return m


def test_a_large_colony_holds_full_windows():
    mask = _rect_mask()
    pos = window_positions(mask, (100, 100, 700, 600))
    assert pos and pos[0][2] == 1.0
    for x, y, c in pos:
        assert 0 <= x <= 1600 - 512 and 0 <= y <= 1200 - 512 and c >= 0.8


def test_a_small_colony_holds_none():
    mask = _rect_mask(box=(100, 100, 300, 300))
    assert window_positions(mask, (100, 100, 300, 300)) == []


def test_cover_is_the_share_inside_the_mask():
    mask = np.zeros((512, 1024), dtype=bool)
    mask[:, :460] = True  # a window at x=0 is 460/512 = 0.898 coral
    pos = window_positions(mask, (0, 0, 460, 512), stride=1, min_cover=0.85)
    assert pos[0][:2] == (0, 0)
    assert pos[0][2] == pytest.approx(460 / 512)
    assert all(c >= 0.85 for _, _, c in pos)


def test_a_frame_smaller_than_a_window_gives_nothing():
    assert window_positions(np.ones((400, 400), dtype=bool), (0, 0, 400, 400)) == []


def test_bad_settings_are_refused():
    with pytest.raises(ValueError):
        window_positions(np.ones((600, 600), dtype=bool), (0, 0, 600, 600), min_cover=0)


def test_selection_skips_heavy_overlaps_and_caps_the_count():
    pos = [(0, 0, 1.0), (128, 0, 1.0), (256, 0, 0.9), (512, 0, 0.9), (1024, 0, 0.85)]
    chosen = select_windows(pos)
    assert [p[:2] for p in chosen] == [(0, 0), (256, 0), (512, 0), (1024, 0)]
    assert len(select_windows(pos, max_windows=2)) == 2
    assert len(select_windows(pos, max_overlap=1.0, max_windows=None)) == 5


def test_detail_ratio():
    assert detail_ratio(1000, 500) == pytest.approx(550 / 512)
    assert detail_ratio(200, 300) < 1
