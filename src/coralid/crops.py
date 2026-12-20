"""Cutting corals out of a photo. All functions expect an RGB array in the mask frame."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from coralid.masks import Rle, decode_rle, decode_segmentation

BACKGROUND_VALUES = {"black": 0, "gray": 128, "white": 255}
CONTEXT_FACTOR = 1.2  # genus plan 2026-12-16, step 3: side = 1.2 x the box's longer side


def _background_value(background: str) -> int:
    try:
        return BACKGROUND_VALUES[background]
    except KeyError:
        raise ValueError(
            f"Unknown background {background!r}; use one of {sorted(BACKGROUND_VALUES)}"
        ) from None


def _padded_bounds(
    shape: tuple[int, ...], bbox: Sequence[float], padding_pct: float
) -> tuple[int, int, int, int]:
    """Return `(y1, y2, x1, x2)` of the padded bbox, clamped to the image."""
    x, y, w, h = map(int, bbox)
    pad_w = int(w * padding_pct)
    pad_h = int(h * padding_pct)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(shape[1], x + w + pad_w)
    y2 = min(shape[0], y + h + pad_h)
    return y1, y2, x1, x2


def bbox_crop(
    img: np.ndarray, bbox: Sequence[float], padding_pct: float = 0.15
) -> np.ndarray | None:
    """Crop the padded bbox out of the image (no mask). Returns None for an empty crop."""
    y1, y2, x1, x2 = _padded_bounds(img.shape, bbox, padding_pct)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop


def masked_crop_stats(
    img: np.ndarray,
    bbox: Sequence[float],
    rle: Rle,
    padding_pct: float = 0.05,
    background: str = "black",
) -> tuple[np.ndarray | None, int]:
    """Cut out one mask and count its visible pixels.

    Returns `(crop, visible_px)`: the padded bbox crop with everything outside the mask set to
    the background value (None if the crop is empty), and the number of pixels in it that
    differ from the background in any channel. Applies no visibility cutoff.
    """
    bg = _background_value(background)
    mask = decode_rle(rle)
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(
            mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    y1, y2, x1, x2 = _padded_bounds(img.shape, bbox, padding_pct)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None, 0
    crop = crop.copy()
    crop[~mask[y1:y2, x1:x2]] = bg
    visible = int(np.any(crop != bg, axis=2).sum())
    return crop, visible


def masked_crop(
    img: np.ndarray,
    bbox: Sequence[float],
    rle: Rle,
    padding_pct: float = 0.05,
    background: str = "black",
    min_visible: int = 500,
) -> np.ndarray | None:
    """The pipeline's crop: the mask on a plain background, padded and clamped.

    Returns None if the crop is empty or has fewer than `min_visible` non-background pixels.
    A mask whose shape differs from the image is resized with nearest-neighbour first.
    """
    crop, visible = masked_crop_stats(img, bbox, rle, padding_pct, background)
    if crop is None or visible < min_visible:
        return None
    return crop


def masked_square_crop(
    img: np.ndarray, bbox: Sequence[float], segmentation: Any
) -> np.ndarray | None:
    """Mask the photo, crop the bbox, and pad to a black square (CM cell 9, for DINO).

    No padding around the bbox and no visibility cutoff. The segmentation may be a compressed
    RLE, an uncompressed RLE or polygons. Returns None for an empty crop.
    """
    height, width = img.shape[:2]
    mask = decode_segmentation(segmentation, height, width)
    if mask.shape != (height, width):
        raise ValueError(f"Mask shape {mask.shape} differs from image shape {(height, width)}")
    masked = cv2.bitwise_and(img, img, mask=mask.astype(np.uint8) * 255)
    x, y, w, h = map(int, bbox)
    x = max(0, x)
    y = max(0, y)
    w = min(w, width - x)
    h = min(h, height - y)
    crop = masked[y : y + h, x : x + w]
    if crop.size == 0:
        return None
    return pad_to_square(crop)


def pad_to_square(crop: np.ndarray, background: str = "black") -> np.ndarray:
    """Pad a crop to a centred square with the background colour.

    The CLIP preprocessing resizes the short side to 224 and centre-crops the long side, so an
    unpadded 3:1 crop loses two thirds of the colony; a square loses nothing.
    """
    h, w = crop.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    value = [_background_value(background)] * 3
    return cv2.copyMakeBorder(
        crop, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=value
    )


# --------------------------------------------------------------------------- context squares


@dataclass(frozen=True)
class SquareWindow:
    """A square in image pixels, `[x0, x0 + side) x [y0, y0 + side)`; it may leave the image."""

    x0: int
    y0: int
    side: int

    def inside(self, shape: Sequence[int]) -> tuple[int, int, int, int]:
        """`(x1, y1, x2, y2)`: the part of the square inside an image of `shape` (may be empty)."""
        height, width = int(shape[0]), int(shape[1])
        x1, y1 = min(max(self.x0, 0), width), min(max(self.y0, 0), height)
        x2 = max(min(self.x0 + self.side, width), x1)
        y2 = max(min(self.y0 + self.side, height), y1)
        return x1, y1, x2, y2

    def padded_share(self, shape: Sequence[int]) -> float:
        """The share of the square's pixels that lie outside the image (filled, not real)."""
        x1, y1, x2, y2 = self.inside(shape)
        return 1.0 - (x2 - x1) * (y2 - y1) / float(self.side * self.side)


def context_square_window(bbox: Sequence[float], factor: float = CONTEXT_FACTOR) -> SquareWindow:
    """The square centred on `bbox` (x, y, w, h), side `factor` x its longer side.

    Side and corner are rounded half up.

    Float boxes are allowed (CoralscapesV2's stored windows hold scaled boxes). The side is at
    least 1 pixel.
    """
    x, y, w, h = (float(v) for v in bbox)
    if w <= 0 or h <= 0:
        raise ValueError(f"empty box {list(bbox)}")
    side = max(1, int(np.floor(factor * max(w, h) + 0.5)))
    cx, cy = x + w / 2.0, y + h / 2.0
    return SquareWindow(
        int(np.floor(cx - side / 2.0 + 0.5)), int(np.floor(cy - side / 2.0 + 0.5)), side
    )


def fill_square(
    region: np.ndarray, window: SquareWindow, shape: Sequence[int], fill: int = 0
) -> np.ndarray:
    """Place `region` (the image's part of `window`, as `window.inside(shape)` gives it) into the
    full square, with `fill` (black by default) where the square leaves the image."""
    x1, y1, x2, y2 = window.inside(shape)
    if region.shape[:2] != (y2 - y1, x2 - x1):
        inside = (y2 - y1, x2 - x1)
        raise ValueError(f"region is {region.shape[:2]}, the window's inside is {inside}")
    channels = region.shape[2:] if region.ndim == 3 else ()
    out = np.full((window.side, window.side, *channels), fill, dtype=region.dtype)
    oy, ox = y1 - window.y0, x1 - window.x0
    out[oy : oy + (y2 - y1), ox : ox + (x2 - x1)] = region
    return out


def context_square(
    img: np.ndarray, bbox: Sequence[float], factor: float = CONTEXT_FACTOR, fill: int = 0
) -> np.ndarray | None:
    """The colony with its real surroundings: the square of `context_square_window`.

    No mask is applied. Where the square leaves the photo it is filled with `fill` (black, the
    pipeline's background value), never with mirrored or stretched pixels, so nothing is
    invented; `SquareWindow.padded_share` says how much. The square is returned whole: encode
    it with `OpenClipEncoder.preprocess_square`, which resizes it to the input size with no
    centre crop. Returns None if the square does not overlap the photo.
    """
    window = context_square_window(bbox, factor)
    x1, y1, x2, y2 = window.inside(img.shape)
    if x2 <= x1 or y2 <= y1:
        return None
    return fill_square(img[y1:y2, x1:x2], window, img.shape, fill)
