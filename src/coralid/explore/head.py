"""DinoVdeau's own classifier on our crops (round 4, 2026-12-11; exploration, not the pipeline).

DinoVdeau was trained on reef photos resized to 518 x 518, not on masked crops, so this module
cuts each kept mask three ways and scores all of them, to find the one the head reads best:

- `masked_square`: the mask on black, padded to a square (what the October DINO job used);
- `bbox`: the padded bounding box, surroundings included;
- `blurred`: the padded bounding box with everything outside the mask blurred.

The non-coral margin of a crop is its highest non-coral class score minus its highest coral class
score (`coralid.explore.dino.DINOVDEAU_CORAL`). `separation` is the AUC of that margin between two
groups of crops (e.g. the substrate cluster against the coral clusters): 1.0 separates them fully,
0.5 not at all.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from coralid.config import Config
from coralid.crops import _padded_bounds, bbox_crop, masked_square_crop
from coralid.explore.dino import DINOVDEAU_CORAL
from coralid.images import load_in_mask_frame
from coralid.masks import decode_segmentation, json_name_for, load_mask_json

VARIANTS = ("masked_square", "bbox", "blurred")


def blurred_crop(
    img: np.ndarray, bbox: Sequence[float], segmentation: Any, padding_pct: float = 0.15
) -> np.ndarray | None:
    """The padded bbox, sharp inside the mask and strongly blurred outside it."""
    import cv2

    y1, y2, x1, x2 = _padded_bounds(img.shape, bbox, padding_pct)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    mask = decode_segmentation(segmentation, img.shape[0], img.shape[1])[y1:y2, x1:x2]
    k = max(3, (min(crop.shape[:2]) // 6) | 1)
    return np.where(mask[..., None], crop, cv2.GaussianBlur(crop, (k, k), 0))


def cut(variant: str, img: np.ndarray, anno: dict[str, Any]) -> np.ndarray | None:
    if variant == "masked_square":
        return masked_square_crop(img, anno["bbox"], anno["segmentation"])
    if variant == "bbox":
        return bbox_crop(img, anno["bbox"], 0.15)
    if variant == "blurred":
        return blurred_crop(img, anno["bbox"], anno["segmentation"])
    raise ValueError(f"Unknown crop variant {variant!r}; choose from {VARIANTS}")


def _scores(classifier: Any, images: list[np.ndarray]) -> np.ndarray:
    from PIL import Image

    out = []
    for i in range(0, len(images), classifier.batch_size):
        chunk = [
            classifier.preprocess(Image.fromarray(a)) for a in images[i : i + classifier.batch_size]
        ]
        out.append(classifier.encode_images(chunk))
    return np.concatenate(out) if out else np.zeros((0, len(classifier.labels)), np.float32)


def score_crops(
    cfg: Config, uids: Iterable[str], classifier: Any, variants: Sequence[str] = VARIANTS
) -> pd.DataFrame:
    """Class scores of each crop (`IMG_4033.JPG#14`) and variant: `uid, variant, <labels>`."""
    by_photo: dict[str, list[int]] = {}
    for uid in uids:
        name, coral_id = uid.rsplit("#", 1)
        by_photo.setdefault(name, []).append(int(coral_id))
    rows, images = [], []
    for name, ids in by_photo.items():
        mask_file = load_mask_json(cfg.json_dir / json_name_for(name))
        img = load_in_mask_frame(cfg.images_dir / name, *mask_file.frame)
        annos = mask_file.by_id()
        for coral_id in ids:
            for variant in variants:
                crop = cut(variant, img, annos[coral_id])
                if crop is not None:
                    rows.append((f"{name}#{coral_id}", variant))
                    images.append(crop)
    table = pd.DataFrame(rows, columns=["uid", "variant"])
    return pd.concat(
        [table, pd.DataFrame(_scores(classifier, images), columns=classifier.labels)], axis=1
    )


def photo_scores(cfg: Config, image_names: Iterable[str], classifier: Any) -> pd.DataFrame:
    """Class scores of whole photos (the input DinoVdeau was trained on): the sanity check."""
    names = list(image_names)
    frames = [load_mask_json(cfg.json_dir / json_name_for(n)).frame for n in names]
    images = [
        load_in_mask_frame(cfg.images_dir / n, *f) for n, f in zip(names, frames, strict=True)
    ]
    return pd.DataFrame(_scores(classifier, images), columns=classifier.labels, index=names)


def noncoral_margin(scores: pd.DataFrame) -> pd.Series:
    """Highest non-coral class score minus highest coral class score, per row."""
    labels = [c for c in scores.columns if c not in ("uid", "variant")]
    coral = [c for c in labels if c in DINOVDEAU_CORAL]
    other = [c for c in labels if c not in DINOVDEAU_CORAL]
    return scores[other].max(axis=1) - scores[coral].max(axis=1)


def separation(positive: Sequence[float], negative: Sequence[float]) -> float:
    """AUC: the chance a random positive scores above a random negative (ties count half)."""
    pos, neg = np.asarray(positive, float), np.asarray(negative, float)
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
