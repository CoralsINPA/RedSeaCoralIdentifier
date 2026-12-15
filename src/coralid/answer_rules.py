"""Answer rules on top of BioCLIP's probabilities (tried 2026-12-15; not applied by default).

Design: `docs/experiments/2026-12-15_answer_rules/README.md`. Both rules keep the output a genus:

- `suppress_unless_confident`: an answer in a suspect set (e.g. Pavona, Millepora) stands only
  if its probability reaches a threshold; otherwise the answer is BioCLIP's best genus outside
  the set.
- `prior_correction`: every genus's probability is multiplied by (survey share / BioCLIP's
  average probability for that genus on our crops) and renormalised, which removes BioCLIP's
  habit of giving some genera far more often than the survey supports.

Rows whose answer is not a genus (`not_coral`, `unidentifiable`) are left alone.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np
import pandas as pd


def suppress_unless_confident(
    probs: pd.DataFrame, answer: pd.Series, suspect: Iterable[str], threshold: float
) -> pd.Series:
    """`answer`, with suspect answers below `threshold` replaced by the best other genus."""
    suspect = [g for g in suspect if g in probs.columns]
    others = [g for g in probs.columns if g not in suspect]
    if not suspect or not others:
        raise ValueError("need at least one suspect genus and one other genus")
    out = answer.astype(object).copy()
    p = probs.to_numpy(dtype=float)
    col = {g: i for i, g in enumerate(probs.columns)}
    for k, g in enumerate(answer.to_numpy()):
        if g in suspect and p[k, col[g]] < threshold:
            out.iloc[k] = str(probs[others].iloc[k].idxmax())
    return out


def prior_weights(mean_probs: Mapping[str, float], prior: Mapping[str, float]) -> pd.Series:
    """Per-genus weights prior / mean BioCLIP probability, for the genera present in both."""
    genera = [g for g in mean_probs if g in prior]
    q = pd.Series({g: float(mean_probs[g]) for g in genera})
    pi = pd.Series({g: float(prior[g]) for g in genera})
    if (q <= 0).any() or (pi < 0).any():
        raise ValueError("mean probabilities must be > 0 and prior shares >= 0")
    return (pi / pi.sum()) / (q / q.sum())


def prior_correction(probs: pd.DataFrame, answer: pd.Series, weights: pd.Series) -> pd.Series:
    """`answer` recomputed from probabilities reweighted by `weights` (genus answers only)."""
    cols = [g for g in probs.columns if g in weights.index]
    reweighted = probs[cols].to_numpy(dtype=float) * weights[cols].to_numpy()
    best = np.array(cols, dtype=object)[reweighted.argmax(axis=1)]
    genus_rows = answer.isin(probs.columns).to_numpy()
    out = answer.astype(object).copy()
    out[genus_rows] = best[genus_rows]
    return out
