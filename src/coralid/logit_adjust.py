"""Post-hoc logit adjustment: take ReefNet's training mix out of BioCLIP's genus scores.

Genus plan of 2026-12-16, step 1 (`docs/experiments/2026-12-16_genus_plan/README.md`). Each
genus's logit (100 x cosine, as in `coralid.zero_shot.score`) loses `scale` x the log of its share
among ReefNet's training points of our genera, then the softmax is taken again (Menon et al.
2021, "post-hoc logit adjustment"). Scale 1 decides; scale 0.5 is reported only.

The offsets (`genus_offsets`):
- each genus with a ReefNet count: log(its count / the total count of those genera);
- a genus merged into another (Favia -> Dipsastraea) takes its target's offset, so adjusting
  the merged probability is the same as adjusting both and then merging;
- a genus ReefNet never labels (Millepora) takes the median of the other genera's offsets (as
  assigned, the merged genus included).

Only differences between offsets change the probabilities: the total in the share's denominator
adds the same constant to every logit and cancels in the softmax.

`count_genera` turns ReefNet's label strings into per-genus counts (the genus is the label's first
word); the Colab script of the step reads the labels from Hugging Face `ReefNet/ReefNet-1.0`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from coralid.zero_shot import l2_normalize

ABSENT_FROM_REEFNET = ("Millepora",)  # a hydrocoral: never a ReefNet label
SCALE = 1.0  # decides
REPORTED_SCALE = 0.5  # reported only, never chosen


def logits(
    image_feats: np.ndarray, text_feats: np.ndarray, logit_scale: float = 100.0
) -> np.ndarray:
    """`logit_scale` x cosine similarity, the numbers `zero_shot.score` takes the softmax of."""
    return np.float32(logit_scale) * (l2_normalize(image_feats) @ l2_normalize(text_feats).T)


def softmax(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax in float32, computed as `zero_shot.score` does."""
    x = np.asarray(x, dtype=np.float32)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def count_genera(labels: Iterable[str], genera: Sequence[str]) -> pd.Series:
    """How many labels name each genus of `genera` (the label's first word, any case).

    `"Porites"`, `"porites rus"` and `"Porites_massive"` all count for Porites. Labels naming no
    genus of the list are ignored. Returns a Series in `genera` order (zeros included).
    """
    canonical = {g.lower(): g for g in genera}
    first = (
        pd.Series(list(labels), dtype=object)
        .dropna()
        .astype(str)
        .str.strip()
        .str.split(r"[^A-Za-z]+", n=1, regex=True)
        .str[0]
        .str.lower()
    )
    counts = first.map(canonical).dropna().value_counts()
    return counts.reindex(list(genera), fill_value=0).astype(int)


def genus_offsets(
    counts: Mapping[str, float],
    genera: Sequence[str],
    merges: Mapping[str, str] | None = None,
    absent: Sequence[str] = ABSENT_FROM_REEFNET,
) -> pd.Series:
    """One offset per genus of `genera` (in that order), as in the module docstring.

    `counts`: ReefNet training points per genus. Every genus that is neither merged nor absent
    needs a positive count (else ValueError: a zero count would give an infinite offset).
    """
    merges = dict(merges or {})
    own = [g for g in genera if g not in merges and g not in absent]
    missing = [g for g in own if not counts.get(g, 0) > 0]
    if missing:
        raise ValueError(f"no positive ReefNet count for {missing}")
    for source, target in merges.items():
        if source in genera and target not in own:
            raise ValueError(f"{source} is merged into {target}, which has no offset of its own")
    n = np.array([float(counts[g]) for g in own])
    offsets = pd.Series(np.log(n / n.sum()), index=own)
    for source, target in merges.items():
        if source in genera:
            offsets[source] = offsets[target]
    others = offsets.copy()
    for genus in absent:
        if genus in genera:
            offsets[genus] = float(np.median(others.to_numpy()))
    return offsets.reindex(list(genera)).astype(float)


def adjusted_probs(
    logit_matrix: np.ndarray, offsets: Sequence[float] | pd.Series, scale: float = SCALE
) -> np.ndarray:
    """`softmax(logits - scale x offsets)`; offsets in the logits' column order.

    With `scale=0` this is the plain softmax, identical to `zero_shot.score`.
    """
    off = np.asarray(offsets, dtype=np.float32)
    logit_matrix = np.asarray(logit_matrix, dtype=np.float32)
    if off.shape != (logit_matrix.shape[1],):
        raise ValueError(f"{off.shape[0]} offsets for {logit_matrix.shape[1]} logit columns")
    if not np.all(np.isfinite(off)):
        raise ValueError("offsets must be finite")
    return softmax(logit_matrix - np.float32(scale) * off)
