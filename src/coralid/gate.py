"""Non-coral gate: named distractor prompts scored next to the genus prompts.

Label-free round 3 (2026-12-10). The distractors in `configs/genera.yaml` (Red Sea soft corals,
giant clam, sponge, sand, rubble, bare rock, algae) each get one text embedding, the mean of their
phrasings. `p_other` is their summed probability when a crop is scored against the genus prompts
and the distractors together. The genus columns of a prediction table are left as they are: a
softmax over more classes keeps the ratios between the genera. `apply_gate` answers "other" when
`p_other` exceeds the threshold, which is fixed in advance and never tuned on the expert set.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from coralid.zero_shot import l2_normalize, score

OTHER = "other"


def distractor_features(encoder, distractors: Mapping[str, Sequence[str]]) -> np.ndarray:
    """One normalized text embedding per distractor: the mean of its normalized phrasings."""
    rows = [
        l2_normalize(encoder.encode_texts(list(texts))).mean(axis=0)
        for texts in distractors.values()
    ]
    return l2_normalize(np.stack(rows))


def p_other(
    image_feats: np.ndarray,
    genus_text: np.ndarray,
    other_text: np.ndarray,
    logit_scale: float = 100.0,
) -> np.ndarray:
    """The summed probability of the distractors, scored together with the genera."""
    probs = score(image_feats, np.vstack([genus_text, other_text]), logit_scale)
    return probs[:, len(genus_text) :].sum(axis=1)


def apply_gate(predictions: pd.DataFrame, p: np.ndarray, threshold: float) -> pd.DataFrame:
    """Add `p_other`; `group_or_genus` becomes "other" where it exceeds `threshold`."""
    out = predictions.copy()
    out["p_other"] = np.asarray(p, dtype=np.float32)
    answer = out["group_or_genus"] if "group_or_genus" in out.columns else out["predicted_genus"]
    out["group_or_genus"] = np.where(out["p_other"] > threshold, OTHER, answer)
    return out
