"""Focus (blur) measures that look only inside the coral.

The pipeline's blur filter (`filters.laplacian_variance` on the masked crop) also measures the
artificial edge between the mask and the black background, so blurred corals pass it (checked
2026-12-11: the crops a reviewer called blurred were not lower on it, AUC 0.44). The measures
here are computed on the photo itself (real surroundings, no black), and read only at pixels
of the mask eroded away from its outline, so the outline cannot count.

Candidates, chosen later from labelled crops (`docs/experiments/2026-12-11_blur_measures/`):
- `lap_full`: variance of the Laplacian at full resolution;
- `lap_224`, `tenengrad_224`: Laplacian variance and mean squared Sobel gradient after resizing
  the crop so its long side is 224 px, the size the model sees (shrinking hides mild blur);
- `lap_norm_224`, `hf_ratio_224`: the same divided by the crop's own contrast (intensity
  variance), so dark or hazy but sharp crops are not penalised; `hf_ratio_224` is the energy
  left after removing a Gaussian blur (sigma 1.5) relative to that variance;
- `photo_lap`: Laplacian variance of the whole photo at 1024 px (whole-photo focus).

Chosen 2026-12-11 (12 crops a reviewer called blurred vs 77 others, Assaf's 54 hard corals held
out): `lap_norm_224`, AUC 0.79. At a cost of 2 of 54 hard corals it catches only 3 of 12 blurred
crops and flags about 12% of crops, more on smooth genera (Millepora, Porites), so it routes
crops to "unidentifiable" (`route_blurred`) rather than removing them; only the extreme tail
(below `DROP_BELOW`, about 1% of crops, all heavily out of focus) is dropped.

Since 2026-12-14 the gatekeeper (`coralid.gatekeeper`) decides which crops are answered;
`route_blurred` is kept for comparison. `lap_norm_224` is one of the gatekeeper's inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import cv2
import numpy as np
import pandas as pd

from coralid.masks import decode_segmentation

MODEL_SIDE = 224
PHOTO_SIDE = 1024
ERODE_FRAC = 0.04  # erosion radius as a share of the crop's long side
MIN_INNER_PX = 200  # at 224 px; below this the erosion is reduced
FLAG_BELOW = 0.055  # lap_norm_224 below this: "blurred", answered "unidentifiable"
DROP_BELOW = 0.016  # lap_norm_224 below this: "drop", removed from the answers
MIN_INNER_224 = 2000  # interior pixels at 224 px below this: "unknown_small", left as it is
UNIDENTIFIABLE = "unidentifiable"
BLUR_OK, BLUR_FLAGGED, BLUR_DROP = "ok", "blurred", "drop"
BLUR_SMALL, BLUR_UNMEASURED = "unknown_small", "unmeasured"
FOCUS_TABLE = "focus_measures_2026-12-11/focus.parquet"  # under reports_dir, from compute_focus.py
MIN_COVERAGE = 0.99  # share of predicted crops the focus table must cover before routing runs
CROP_MEASURES = (
    "lap_full",
    "lap_224",
    "tenengrad_224",
    "lap_norm_224",
    "hf_ratio_224",
)


def _gray(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)


def _resize_long(img: np.ndarray, side: int, interpolation: int) -> np.ndarray:
    h, w = img.shape[:2]
    f = side / max(h, w)
    size = (max(1, round(w * f)), max(1, round(h * f)))
    return cv2.resize(img, size, interpolation=interpolation)


def inner_mask(mask: np.ndarray, erode_frac: float = ERODE_FRAC, min_px: int = 1) -> np.ndarray:
    """The mask eroded by `erode_frac` of its long side, halved until at least `min_px` remain.

    Falls back to a 1-px erosion, then to the mask itself, for thin or tiny masks.
    """
    m = mask.astype(np.uint8)
    radius = max(1, round(erode_frac * max(m.shape)))
    while True:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        inner = cv2.erode(m, k).astype(bool)
        if inner.sum() >= min_px or radius == 1:
            break
        radius = max(1, radius // 2)
    return inner if inner.any() else mask.astype(bool)


def region(
    img: np.ndarray, bbox: Sequence[float], segmentation: Any
) -> tuple[np.ndarray, np.ndarray] | None:
    """The bbox region of the photo (unmasked) and the mask inside it; None if empty."""
    height, width = img.shape[:2]
    mask = decode_segmentation(segmentation, height, width)
    x, y, w, h = map(int, bbox)
    x, y = max(0, x), max(0, y)
    w, h = min(w, width - x), min(h, height - y)
    if w <= 0 or h <= 0:
        return None
    m = mask[y : y + h, x : x + w].astype(bool)
    if not m.any():
        return None
    return img[y : y + h, x : x + w], m


def _measures_at(gray: np.ndarray, inner: np.ndarray) -> dict[str, float]:
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1)
    resid = gray - cv2.GaussianBlur(gray, (0, 0), 1.5)
    contrast = float(gray[inner].var()) + 1.0
    lap_var = float(lap[inner].var())
    return {
        "lap": lap_var,
        "tenengrad": float((gx[inner] ** 2 + gy[inner] ** 2).mean()),
        "lap_norm": lap_var / contrast,
        "hf_ratio": float((resid[inner] ** 2).mean()) / contrast,
        "contrast": contrast - 1.0,
        "inner_px": float(inner.sum()),
    }


def crop_focus(img: np.ndarray, bbox: Sequence[float], segmentation: Any) -> dict[str, float]:
    """All crop-level focus measures of one mask (NaN if the crop is empty)."""
    r = region(img, bbox, segmentation)
    if r is None:
        return {k: float("nan") for k in (*CROP_MEASURES, "contrast_224", "inner_px_224")}
    crop, mask = r
    full = _measures_at(_gray(crop), inner_mask(mask))
    small = _resize_long(crop, MODEL_SIDE, cv2.INTER_AREA)
    small_mask = _resize_long(mask.astype(np.uint8), MODEL_SIDE, cv2.INTER_NEAREST).astype(bool)
    at224 = _measures_at(_gray(small), inner_mask(small_mask, min_px=MIN_INNER_PX))
    return {
        "lap_full": full["lap"],
        "lap_224": at224["lap"],
        "tenengrad_224": at224["tenengrad"],
        "lap_norm_224": at224["lap_norm"],
        "hf_ratio_224": at224["hf_ratio"],
        "contrast_224": at224["contrast"],
        "inner_px_224": at224["inner_px"],
    }


def photo_focus(img: np.ndarray) -> float:
    """Laplacian variance of the whole photo with its long side at 1024 px."""
    small = _resize_long(img, PHOTO_SIDE, cv2.INTER_AREA)
    return float(cv2.Laplacian(_gray(small), cv2.CV_64F).var())


def focus_table(cfg: Any, image_names: Iterable[str], uids: set[str] | None = None) -> pd.DataFrame:
    """Focus measures for the masks of the given photos (only `uids` if given).

    One row per mask: `uid`, the crop measures, `contrast_224`, `inner_px_224`, `photo_lap`.
    Photos are loaded in their mask JSON's frame.
    """
    from coralid.images import load_in_mask_frame
    from coralid.masks import json_name_for, load_mask_json

    rows = []
    for name in image_names:
        mf = load_mask_json(cfg.json_dir / json_name_for(name))
        img = load_in_mask_frame(cfg.images_dir / name, *mf.frame)
        p = photo_focus(img)
        for coral_id, ann in mf.by_id().items():
            uid = f"{name}#{coral_id}"
            if uids is not None and uid not in uids:
                continue
            rows.append(
                {"uid": uid, **crop_focus(img, ann["bbox"], ann["segmentation"]), "photo_lap": p}
            )
    return pd.DataFrame(rows)


def _uids(df: pd.DataFrame) -> pd.Series:
    """`image_name#coral_id` with normalised keys (stripped name, int id), as in `focus_table`."""
    from coralid.predictions import normalize_keys

    keys = normalize_keys(df[["image_name", "coral_id"]])
    return pd.Series(
        (keys["image_name"] + "#" + keys["coral_id"].astype(str)).to_numpy(), index=df.index
    )


def blur_status(
    lap_norm_224: Any,
    inner_px_224: Any,
    flag_below: float = FLAG_BELOW,
    drop_below: float = DROP_BELOW,
    min_inner_px: float = MIN_INNER_224,
) -> np.ndarray:
    """One status per crop: "ok", "blurred", "drop", "unknown_small" or "unmeasured" (NaN).

    A crop too small to judge (`inner_px_224 < min_inner_px`) is "unknown_small" whatever its
    value, so a tiny crop is never dropped or routed for blur.
    """
    lap = np.asarray(lap_norm_224, dtype=float)
    inner = np.asarray(inner_px_224, dtype=float)
    out = np.full(lap.shape, BLUR_OK, dtype=object)
    out[lap < flag_below] = BLUR_FLAGGED
    out[lap < drop_below] = BLUR_DROP
    out[inner < min_inner_px] = BLUR_SMALL
    out[np.isnan(lap) | np.isnan(inner)] = BLUR_UNMEASURED
    return out


def route_blurred(
    predictions: pd.DataFrame,
    focus: pd.DataFrame,
    flag_below: float = FLAG_BELOW,
    drop_below: float = DROP_BELOW,
    min_inner_px: float = MIN_INNER_224,
) -> pd.DataFrame:
    """A copy of a predictions table with blur routing applied.

    `focus` is a `focus_table` (`uid`, `lap_norm_224`, `inner_px_224`). Adds `lap_norm_224` and
    `blur_status`; drops "drop" rows; "blurred" rows answer "unidentifiable" in `group_or_genus`
    (created from `predicted_genus` if missing). Apply it after any non-coral call (a gate or a
    head), so a blurred crop is answered "unidentifiable" rather than "not coral": a blurry
    coral is not evidence of a non-coral. Crops with no focus row are "unmeasured" and unchanged.
    """
    out = predictions.copy()
    uid = _uids(out)
    f = focus.drop_duplicates("uid").set_index("uid")
    out["lap_norm_224"] = uid.map(f["lap_norm_224"]).astype(float).to_numpy()
    inner = uid.map(f["inner_px_224"]).astype(float).to_numpy()
    out["blur_status"] = blur_status(
        out["lap_norm_224"], inner, flag_below, drop_below, min_inner_px
    )
    if "group_or_genus" not in out.columns:
        out["group_or_genus"] = out["predicted_genus"]
    out["group_or_genus"] = out["group_or_genus"].astype(object)
    out.loc[out["blur_status"] == BLUR_FLAGGED, "group_or_genus"] = UNIDENTIFIABLE
    return out[out["blur_status"] != BLUR_DROP].reset_index(drop=True)


def full_focus_table(cfg: Any) -> pd.DataFrame | None:
    """The focus table of the whole run (`<reports>/FOCUS_TABLE`), or None if it is not there."""
    from pathlib import Path

    path = Path(cfg.reports_dir) / FOCUS_TABLE
    return pd.read_parquet(path) if path.exists() else None


def route_if_measured(
    predictions: pd.DataFrame, focus: pd.DataFrame | None, min_coverage: float = MIN_COVERAGE
) -> tuple[pd.DataFrame | None, str]:
    """`route_blurred` only when `focus` covers the predictions; else `(None, why it was skipped)`.

    Until the full focus table exists the pipeline is unchanged (the manifest's sharpness
    filter alone), so a notebook can call this before and after the Colab focus run.
    """
    if focus is None or focus.empty:
        return None, f"blur routing skipped: no focus table at <reports>/{FOCUS_TABLE}"
    uid = _uids(predictions)
    covered = float(uid.isin(set(focus["uid"])).mean()) if len(uid) else 0.0
    if covered < min_coverage:
        return None, f"blur routing skipped: the focus table covers {covered:.1%} of the crops"
    out = route_blurred(predictions, focus)
    counts = pd.Series(
        blur_status(
            uid.map(focus.drop_duplicates("uid").set_index("uid")["lap_norm_224"]),
            uid.map(focus.drop_duplicates("uid").set_index("uid")["inner_px_224"]),
        )
    ).value_counts()
    summary = ", ".join(f"{k} {v}" for k, v in counts.items())
    return out, f"blur routing on {len(predictions)} crops: {summary}"
