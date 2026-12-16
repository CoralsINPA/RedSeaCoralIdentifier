"""Full-resolution windows inside a coral mask (option (a) of the classification plan).

Instead of one crop of the whole colony shrunk to the model's 224 px input, the colony is read
through square windows of `WINDOW` px cut from the photo in the mask's frame, each almost all
coral. ReefNet fine-tuned our BioCLIP on 512 px squares around labelled points (224 and 448 did
worse in their paper), so 512 px is the default.
Design: `docs/experiments/2026-12-16_full_res_patches/`.

Pure geometry here: where the windows go. Scoring them is a later step.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

WINDOW = 512  # window side in mask-frame pixels
STRIDE = 128  # spacing of the candidate grid
MIN_COVER = 0.8  # least share of a window's pixels inside the mask
MARGIN = 0.2  # a window may reach this share of its side beyond the mask's bbox
MAX_OVERLAP = 0.5  # two chosen windows share at most this share of a window's area
MAX_WINDOWS = 8
MODEL_INPUT = 224  # the CLIP input side
CROP_PADDING = 0.05  # the pipeline's masked crop pads the bbox by 5% per side


def window_positions(
    mask: np.ndarray,
    bbox: Sequence[float],
    size: int = WINDOW,
    stride: int = STRIDE,
    min_cover: float = MIN_COVER,
    margin: float = MARGIN,
) -> list[tuple[int, int, float]]:
    """Candidate windows `(x, y, cover)`: top-left corner and share of pixels inside `mask`.

    Windows lie on a `stride` grid over the bbox widened by `margin * size` per side, stay inside
    the frame, and are kept when at least `min_cover` of their pixels are in the mask. Sorted by
    cover, highest first (ties: top to bottom, left to right).
    """
    if not 0 < min_cover <= 1:
        raise ValueError(f"min_cover must be in (0, 1], got {min_cover}")
    if size <= 0 or stride <= 0:
        raise ValueError("size and stride must be positive")
    height, width = mask.shape
    if size > height or size > width:
        return []
    x, y, w, h = (int(v) for v in bbox)
    m = int(round(margin * size))
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(width - size, x + w - size + m), min(height - size, y + h - size + m)
    if x1 < x0 or y1 < y0:
        return []
    sub = mask[y0 : y1 + size, x0 : x1 + size].astype(np.int64)
    ii = np.zeros((sub.shape[0] + 1, sub.shape[1] + 1), dtype=np.int64)
    ii[1:, 1:] = sub.cumsum(0).cumsum(1)
    xs = np.arange(x0, x1 + 1, stride) - x0
    ys = np.arange(y0, y1 + 1, stride) - y0
    a, b = np.meshgrid(ys, xs, indexing="ij")
    inside = ii[a + size, b + size] - ii[a, b + size] - ii[a + size, b] + ii[a, b]
    cover = inside / float(size * size)
    keep = np.argwhere(cover >= min_cover)
    out = [(int(xs[j] + x0), int(ys[i] + y0), float(cover[i, j])) for i, j in keep]
    return sorted(out, key=lambda p: (-p[2], p[1], p[0]))


def select_windows(
    positions: Sequence[tuple[int, int, float]],
    size: int = WINDOW,
    max_overlap: float = MAX_OVERLAP,
    max_windows: int | None = MAX_WINDOWS,
) -> list[tuple[int, int, float]]:
    """Greedy choice of distinct windows: best cover first, skipping any that overlaps a chosen
    one by more than `max_overlap` of a window's area. At most `max_windows` (None: no limit)."""
    chosen: list[tuple[int, int, float]] = []
    for x, y, c in positions:
        if max_windows is not None and len(chosen) >= max_windows:
            break
        ok = True
        for cx, cy, _ in chosen:
            ix = max(0, size - abs(x - cx))
            iy = max(0, size - abs(y - cy))
            if ix * iy > max_overlap * size * size:
                ok = False
                break
        if ok:
            chosen.append((x, y, c))
    return chosen


def detail_ratio(
    bbox_w: float,
    bbox_h: float,
    size: int = WINDOW,
    padding: float = CROP_PADDING,
) -> float:
    """How many times more detail a window gives than today's crop (above 1: more).

    Today's crop is the bbox padded by `padding` per side; the CLIP preprocessing shrinks its
    short side to the model input. A window's side is shrunk the same way, so the ratio of the
    two shrink factors is the padded crop's short side over `size`. (Clamping at the photo edge is
    ignored.)
    """
    short = min(bbox_w, bbox_h) * (1 + 2 * padding)
    return float(short) / size
