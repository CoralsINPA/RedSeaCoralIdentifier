"""CoralscapesV2 as an outside check on BioCLIP's genus (design fixed 2026-12-14).

`docs/experiments/2026-12-14_classification_plan/README.md`, option 1. CoralscapesV2 (Hugging Face
`josauder/coralscapesV2`, Apache-2.0) labels every pixel of 2,433 Red Sea video frames with one of
95 classes. Here:

- `class_rule`: what a CoralscapesV2 class may do to an answer (the mapping table of the design):
  restrict BioCLIP to a set of genera, mark a soft coral, nothing (a living class with no
  constraint), or None for classes that are not used (bleached, dead, non-coral).
- `colony_components`: one record per connected region of a used class in a label mask, at least
  the pipeline's minimum area once the frame is scaled to the 2560 px mask frame.
- `channel_stats`, `match_colour`: a global per-channel linear colour shift (CoralscapesV2's mean
  and spread of each channel moved to ours), the same for every region, so colour differences
  between classes are kept (design: `docs/experiments/2026-12-15_bioclip_on_coralscapes/`).
- `region_window`, `decode_window`: a stored copy of one region, so the 6.75 GB of frames need not
  be downloaded again: the square around the region (15% margin, long side at most 640 px) as a
  JPEG, its mask as a PNG, and where it sits in the frame. Any of the pipeline's crops (masked,
  masked square) can be cut again from it.
- `combine`: the combination rule. BioCLIP's genus, unless the CoralscapesV2 classifier is sure
  (p >= 0.5) of a class that restricts the genera: then BioCLIP's best genus inside that set, or
  `not_coral` for a soft coral.

Nothing here downloads data or loads a model; the Colab scripts in the experiment folder do.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from coralid.masks import decode_rle, encode_mask
from coralid.noncoral import NOT_CORAL

REPO_ID = "josauder/coralscapesV2"
FRAME_LONG_SIDE = 2560  # the pipeline's mask frame
MIN_AREA = 25_000  # the pipeline's area filter, in the 2560 frame
THRESHOLD = 0.5  # fixed in the design

GENUS_CLASSES: dict[str, tuple[str, ...]] = {
    "porites alive": ("Porites",),
    "pavona alive": ("Pavona",),
    "galaxea alive": ("Galaxea",),
    "acropora alive": ("Acropora",),
    "table acropora alive": ("Acropora",),
    "pocillopora alive": ("Pocillopora",),
    "stylophora alive": ("Stylophora",),
    "seriatopora alive": ("Seriatopora",),
    "millepora": ("Millepora",),
    "lobophylliidae alive": ("Acanthastrea", "Lobophyllia"),
}
SOFT_CLASSES = (
    "soft coral (malacalcyonacea) alive",
    "xeniidae alive",
    "nephtheidae alive",
    "leather coral alive",
)
FREE_CLASSES = (
    "brain coral alive",
    "massive alive",
    "meandering coral alive",
    "branching coral alive",
    "thin plate/encrusting coral alive",
    "hard coral alive",
    "other coral alive",
    "goniopora alive",
    "fungiidae alive",
    "turbinaria",
)


@dataclass(frozen=True)
class Rule:
    kind: str  # "genera", "soft" or "free"
    genera: tuple[str, ...] = ()


def class_rule(name: str) -> Rule | None:
    """The design's mapping for one CoralscapesV2 class name (None: the class is not used)."""
    key = name.strip().lower()
    if key in GENUS_CLASSES:
        return Rule("genera", GENUS_CLASSES[key])
    if key in SOFT_CLASSES:
        return Rule("soft")
    if key in FREE_CLASSES:
        return Rule("free")
    return None


def used_classes(id2label: Mapping[int, str]) -> dict[int, str]:
    """The ids of the classes the design uses, with their names."""
    return {int(i): n for i, n in id2label.items() if class_rule(n) is not None}


def min_native_area(frame_shape: Sequence[int], min_area: int = MIN_AREA) -> float:
    """`min_area` (2560-px frame) converted to the pixels of a frame of `frame_shape`."""
    scale = FRAME_LONG_SIDE / max(int(frame_shape[0]), int(frame_shape[1]))
    return min_area / scale**2


def colony_components(
    label: np.ndarray, classes: Mapping[int, str], min_area: int = MIN_AREA
) -> list[dict]:
    """One record per connected region (8-connectivity) of each used class in `label`.

    `label` is a 2-D array of class ids. Regions smaller than the pipeline's area filter (scaled
    to this frame) are dropped. Each record: class_id, class_name, bbox [x, y, w, h] (pipeline
    order), area (native pixels) and rle (the region, encoded like the mask JSONs).
    """
    if label.ndim != 2:
        raise ValueError(f"expected a 2-D label mask, got shape {label.shape}")
    floor = min_native_area(label.shape, min_area)
    out = []
    for cid in np.unique(label):
        name = classes.get(int(cid))
        if name is None:
            continue
        mask = (label == cid).astype(np.uint8)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[k])
            if area < floor:
                continue
            out.append(
                {
                    "class_id": int(cid),
                    "class_name": name,
                    "bbox": [x, y, w, h],
                    "area": area,
                    "rle": encode_mask(comp == k),
                }
            )
    return out


def combine(
    probs: pd.DataFrame,
    bioclip_answer: pd.Series,
    cs_class: pd.Series,
    cs_p: pd.Series,
    threshold: float = THRESHOLD,
) -> pd.DataFrame:
    """The combination rule, row by row.

    `probs`: BioCLIP's genus probabilities (one column per genus, after the merge).
    `bioclip_answer`: the answer so far (a genus, or a set-aside word such as `not_coral`;
    set-aside rows are left alone). `cs_class`, `cs_p`: the CoralscapesV2 classifier's top class
    and probability. Returns `answer` and `answer_source` (`bioclip` or `coralscapes`).
    """
    genera = set(probs.columns)
    answer = bioclip_answer.astype(object).copy()
    source = pd.Series("bioclip", index=probs.index, dtype=object)
    for i in probs.index:
        if answer[i] not in genera or not (cs_p[i] >= threshold):
            continue
        rule = class_rule(str(cs_class[i]))
        if rule is None or rule.kind == "free":
            continue
        if rule.kind == "soft":
            new = NOT_CORAL
        else:
            allowed = [g for g in rule.genera if g in genera]
            if not allowed:
                continue
            new = str(probs.loc[i, allowed].astype(float).idxmax())
        if new != answer[i]:
            answer[i], source[i] = new, "coralscapes"
    return pd.DataFrame({"answer": answer, "answer_source": source}, index=probs.index)


def channel_stats(images: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> np.ndarray:
    """Per-channel mean and standard deviation of the masked pixels, pooled: shape (2, 3)."""
    total = np.zeros(3)
    total_sq = np.zeros(3)
    n = 0
    for image, mask in zip(images, masks, strict=True):
        px = np.asarray(image)[np.asarray(mask).astype(bool)][:, :3].astype(np.float64)
        total += px.sum(axis=0)
        total_sq += (px**2).sum(axis=0)
        n += len(px)
    if n == 0:
        raise ValueError("no masked pixels")
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean**2, 1e-12))
    return np.stack([mean, std])


def match_colour(image: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """`image` (uint8 RGB) shifted channel by channel from `source` stats to `target` stats.

    `source` and `target` are `channel_stats` outputs. The same linear map applies to every
    pixel, so it keeps the colour differences between regions.
    """
    img = np.asarray(image)[..., :3].astype(np.float32)
    scale = (target[1] / source[1]).astype(np.float32)
    out = (img - source[0].astype(np.float32)) * scale + target[0].astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


WINDOW_MARGIN = 0.15
WINDOW_MAX_SIDE = 640


def region_window(
    frame: np.ndarray,
    rle: dict,
    bbox: Sequence[int],
    margin: float = WINDOW_MARGIN,
    max_side: int = WINDOW_MAX_SIDE,
    jpeg_quality: int = 92,
) -> dict:
    """The stored copy of one region: a square window around `bbox` (x, y, w, h) in `frame`.

    Returns `window` [x0, y0, x1, y1] (frame pixels, clipped), `scale` (stored / frame
    pixels), `bbox_window` (the bbox in stored pixels), `jpeg` (the window, RGB) and `mask_png`
    (the region inside the window, 0 / 255).
    """
    x, y, w, h = (int(v) for v in bbox)
    side = int(round(max(w, h) * (1 + 2 * margin)))
    cx, cy = x + w / 2, y + h / 2
    H, W = frame.shape[:2]
    x0, y0 = max(0, int(round(cx - side / 2))), max(0, int(round(cy - side / 2)))
    x1, y1 = min(W, x0 + side), min(H, y0 + side)
    img = np.ascontiguousarray(frame[y0:y1, x0:x1, :3])
    mask = decode_rle(rle).astype(np.uint8)[y0:y1, x0:x1] * 255
    scale = min(1.0, max_side / max(img.shape[:2]))
    if scale < 1.0:
        size = (max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
    ok1, jpg = cv2.imencode(
        ".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    )
    ok2, png = cv2.imencode(".png", mask)
    if not (ok1 and ok2):
        raise ValueError("could not encode the window")
    bw = [(x - x0) * scale, (y - y0) * scale, w * scale, h * scale]
    return {
        "window": [x0, y0, x1, y1],
        "scale": float(scale),
        "bbox_window": [float(v) for v in bw],
        "jpeg": jpg.tobytes(),
        "mask_png": png.tobytes(),
    }


def decode_window(jpeg: bytes, mask_png: bytes) -> tuple[np.ndarray, np.ndarray]:
    """The stored window as an RGB uint8 image and a boolean mask of the region."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    mask = cv2.imdecode(np.frombuffer(mask_png, np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), mask > 127
