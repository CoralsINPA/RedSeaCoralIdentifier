"""Near-duplicate crops: the same colony seen in two photos, found without any labels.

The photos are mostly consecutive frames of a transect (1,698 of the 1,714 have a neighbour with
the next file number), so one colony can appear in two or more overlapping photos. Cross-validation
grouped by photo then puts one view of a colony in the training folds and another in the test
fold, and the held-out score measures recognition of that colony rather than of its genus. The
same duplicates also count one colony twice in the genus mix.

Two label-free ways to find them:

- `embedding_pairs`: cosine similarity of the stored image embeddings (the baseline's
  L2-normalized BioCLIP features, 16,080 x 512); pairs at or above a threshold.
- `dhash` / `hash_pairs`: a 64-bit difference hash of each crop and the Hamming distance; close
  hashes mean near-identical pixels. It needs the crops (photos), so it runs where they are.

Both return a pairs table `uid_a, uid_b, image_a, image_b, score`. `photo_groups` joins the photos
that share a near-duplicate into one group (union-find): grouping cross-validation by these groups
instead of by photo keeps both views of a colony on the same side. `leaks` counts, for a given
fold assignment, the labeled crops whose near-duplicate sits in another fold.

Nothing here decides a threshold. `similarity_profile` shows how many pairs each threshold gives,
so a threshold is chosen by looking at the pairs (a crop sheet of the top pairs), not guessed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import cv2
import numpy as np
import pandas as pd

PAIR_COLUMNS = ["uid_a", "uid_b", "image_a", "image_b", "score"]


def _image(uid: str) -> str:
    return uid.rpartition("#")[0]


def _normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norm, np.float32(1e-12))


def embedding_pairs(
    uids: Sequence[str],
    X: np.ndarray,
    threshold: float = 0.95,
    *,
    cross_photo: bool = True,
    block: int = 1024,
) -> pd.DataFrame:
    """Pairs of crops whose embeddings have cosine similarity >= `threshold`.

    With `cross_photo` (the default) only pairs from two different photos are kept; otherwise
    pairs within one photo are listed too. Works in blocks of `block` rows, so 16,080 x 512 needs
    about `block * n * 4` bytes at a time. Each pair appears once, best first.
    """
    uids = list(uids)
    if len(uids) != len(X):
        raise ValueError(f"{len(uids)} uids for {len(X)} feature rows")
    Xn = _normalize(X)
    images = np.array([_image(u) for u in uids], dtype=object)
    rows: list[tuple[int, int, float]] = []
    for start in range(0, len(uids), block):
        stop = min(start + block, len(uids))
        sims = Xn[start:stop] @ Xn.T
        for offset in range(stop - start):
            i = start + offset
            hits = np.nonzero(sims[offset, i + 1 :] >= threshold)[0] + i + 1
            for j in hits:
                if cross_photo and images[i] == images[j]:
                    continue
                rows.append((i, int(j), float(sims[offset, j])))
    return _pairs_table(uids, images, rows)


def _pairs_table(
    uids: Sequence[str], images: np.ndarray, rows: list[tuple[int, int, float]]
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "uid_a": [uids[i] for i, _, _ in rows],
            "uid_b": [uids[j] for _, j, _ in rows],
            "image_a": [images[i] for i, _, _ in rows],
            "image_b": [images[j] for _, j, _ in rows],
            "score": [s for _, _, s in rows],
        },
        columns=PAIR_COLUMNS,
    )
    return table.sort_values("score", ascending=False, kind="stable", ignore_index=True)


def similarity_profile(
    uids: Sequence[str],
    X: np.ndarray,
    thresholds: Iterable[float] = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99),
    block: int = 1024,
) -> pd.DataFrame:
    """For each threshold: cross-photo pairs, crops and photos involved, and the largest group."""
    thresholds = sorted(thresholds)
    pairs = embedding_pairs(uids, X, thresholds[0], block=block)
    images = sorted({_image(u) for u in uids})
    out = []
    for t in thresholds:
        part = pairs[pairs["score"] >= t]
        groups = photo_groups(images, part)
        sizes = groups.value_counts()
        out.append(
            {
                "threshold": t,
                "pairs": len(part),
                "crops_involved": len(set(part["uid_a"]) | set(part["uid_b"])),
                "photos_involved": len(set(part["image_a"]) | set(part["image_b"])),
                "photo_groups": int(len(sizes)),
                "largest_group_photos": int(sizes.max()) if len(sizes) else 0,
            }
        )
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- perceptual hash


def dhash(image_rgb: np.ndarray, size: int = 8) -> int:
    """The difference hash of an image: `size * size` bits, one per horizontal gradient sign."""
    gray = cv2.cvtColor(np.asarray(image_rgb, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int(sum(1 << i for i, bit in enumerate(bits) if bit))


def hamming(a: int, b: int) -> int:
    """Number of differing bits of two hashes."""
    return int(bin(a ^ b).count("1"))


def hash_pairs(
    uids: Sequence[str], hashes: Sequence[int], max_distance: int = 6, cross_photo: bool = True
) -> pd.DataFrame:
    """Pairs of crops whose hashes differ in at most `max_distance` bits (score = 1 - d / 64)."""
    uids = list(uids)
    if len(uids) != len(hashes):
        raise ValueError(f"{len(uids)} uids for {len(hashes)} hashes")
    images = np.array([_image(u) for u in uids], dtype=object)
    bits = np.array([[(h >> k) & 1 for k in range(64)] for h in hashes], dtype=np.uint8).reshape(
        len(uids), 64
    )
    rows = []
    for i in range(len(uids)):
        dist = (bits[i + 1 :] != bits[i]).sum(axis=1)
        for j in np.nonzero(dist <= max_distance)[0] + i + 1:
            if cross_photo and images[i] == images[j]:
                continue
            rows.append((i, int(j), 1.0 - float(dist[j - i - 1]) / 64))
    return _pairs_table(uids, images, rows)


# --------------------------------------------------------------------------- groups and leaks


def photo_groups(image_names: Iterable[str], pairs: pd.DataFrame) -> pd.Series:
    """Each photo's group: photos linked by a near-duplicate pair share one (union-find).

    Returns a Series indexed by image name; the group is the alphabetically first photo of the
    group, so the result is stable. Photos with no pair are their own group.
    """
    parent: dict[str, str] = {name: name for name in image_names}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pairs["image_a"], pairs["image_b"], strict=True):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    names = sorted(parent)
    return pd.Series([find(n) for n in names], index=pd.Index(names, name="image_name"))


def leaks(fold_of: Mapping[str, Any], pairs: pd.DataFrame) -> pd.DataFrame:
    """The near-duplicate pairs whose two crops are both labeled and sit in different folds.

    `fold_of` maps a crop uid to its cross-validation fold. Every such pair is a held-out crop
    whose twin was in the training data.
    """
    a, b = pairs["uid_a"].map(fold_of), pairs["uid_b"].map(fold_of)
    both = a.notna() & b.notna()
    return pairs[both & (a != b)].reset_index(drop=True)


def summarize(pairs: pd.DataFrame, n_crops: int, n_photos: int) -> dict[str, Any]:
    """Counts for a printed summary: pairs, crops and photos involved, and photo-number gaps."""
    crops = set(pairs["uid_a"]) | set(pairs["uid_b"])
    photos = set(pairs["image_a"]) | set(pairs["image_b"])
    gaps = [_number_gap(a, b) for a, b in zip(pairs["image_a"], pairs["image_b"], strict=True)]
    known = [g for g in gaps if g is not None]
    return {
        "pairs": len(pairs),
        "crops_involved": len(crops),
        "share_of_crops": len(crops) / n_crops if n_crops else None,
        "photos_involved": len(photos),
        "share_of_photos": len(photos) / n_photos if n_photos else None,
        "pairs_between_neighbouring_photos (number gap <= 2)": sum(1 for g in known if g <= 2),
        "pairs_with_larger_gap": sum(1 for g in known if g > 2),
    }


def _number_gap(a: str, b: str) -> int | None:
    digits_a = "".join(c for c in a if c.isdigit())
    digits_b = "".join(c for c in b if c.isdigit())
    if not digits_a or not digits_b or a[:3] != b[:3]:
        return None
    return abs(int(digits_a) - int(digits_b))
