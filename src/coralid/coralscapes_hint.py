"""The CoralscapesV2 hint for BioCLIP (design: docs/experiments/2026-12-15_coralscapes_classifier/).

A classifier trained on CoralscapesV2's labelled regions gives each crop a label and a probability.
The label is a hint only: when it is sure (`p >= 0.5`) and the label is one of `CHANGING`, BioCLIP's
answer must agree with it (BioCLIP's likeliest genus within the label's genera, or `not_coral` for
soft coral). Every other label, and every set-aside crop, keeps BioCLIP's answer.

Labels are CoralscapesV2's used living classes, with table acropora pooled into acropora and the
four soft-coral classes into "soft coral". A label changes answers only if it has at least 20
test-site regions (fixed in the design), hence Pavona, Seriatopora and Stylophora do not.
Acropora was dropped on 2026-12-15 by the lead, after the design and after looking at the results on
our crops: the "acropora" label took our Goniastrea (84% of confident ones) and some Platygyra.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from coralid.coralscapes import SOFT_CLASSES, class_rule
from coralid.noncoral import NOT_CORAL

SOFT = "soft coral"
THRESHOLD = 0.5
# label -> the genera it allows, or None for soft coral (the answer becomes `not_coral`)
CHANGING: dict[str, tuple[str, ...] | None] = {
    "porites": ("Porites",),
    "pocillopora": ("Pocillopora",),
    "lobophylliidae": ("Acanthastrea", "Lobophyllia"),
    "millepora": ("Millepora",),
    "galaxea": ("Galaxea",),
    SOFT: None,
}
# the labels R1's macro-F1 is computed over (fixed before training; acropora stays in it although it
# no longer changes answers, so the choice criterion is the one fixed in advance)
CHOICE_LABELS = ("porites", "pocillopora", "acropora", "lobophylliidae", "millepora", SOFT)
_POOL = {"table acropora alive": "acropora alive"}


def hint_label(class_name: str) -> str:
    """The classifier label of a CoralscapesV2 class name (raises for a class not used)."""
    key = class_name.strip().lower()
    if class_rule(key) is None:
        raise ValueError(f"class not used by the design: {class_name!r}")
    if key in SOFT_CLASSES:
        return SOFT
    key = _POOL.get(key, key)
    return key.removesuffix(" alive")


def combine_hint(
    probs: pd.DataFrame,
    answer: pd.Series,
    label: pd.Series,
    p: pd.Series,
    threshold: float = THRESHOLD,
) -> pd.DataFrame:
    """The rule, row by row. `probs`: BioCLIP's genus probabilities (after the merge); `answer`: the
    answer so far (a genus, or a set-aside word, left alone); `label`, `p`: the hint and its
    probability. Returns `answer` and `answer_source` (`coralscapes` where the rule changed it)."""
    genera = list(probs.columns)
    out = answer.astype(object).copy()
    source = pd.Series("bioclip", index=probs.index, dtype=object)
    sure = (
        (p.to_numpy() >= threshold)
        & answer.isin(genera).to_numpy()
        & label.isin(list(CHANGING)).to_numpy()
    )
    for i in probs.index[sure]:
        allowed = CHANGING[label[i]]
        if allowed is None:
            new = NOT_CORAL
        else:
            cols = [g for g in allowed if g in genera]
            if not cols:
                continue
            new = str(probs.loc[i, cols].astype(float).idxmax())
        if new != out[i]:
            out[i], source[i] = new, "coralscapes"
    return pd.DataFrame({"answer": out, "answer_source": source}, index=probs.index)


def top_label(proba: np.ndarray, labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """The top label and its probability per row of a (rows x labels) probability array."""
    i = np.asarray(proba).argmax(axis=1)
    return np.asarray(labels, dtype=object)[i], np.asarray(proba)[np.arange(len(i)), i]
