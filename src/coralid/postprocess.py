"""After scoring: merge genera and answer look-alikes as a group (`configs/genera.yaml`).

Both work on a saved predictions table, on CPU, and return a new table; nothing is re-encoded.

- `merge_genera`: add a genus's probability to another's (Favia -> Dipsastraea) and recompute
  `predicted_genus, confidence, runner_up, margin`. The merged genus's column is dropped.
- `add_group_answer`: a `group_or_genus` column. It holds the group name when the top genus is in
  a group and leads the group's next member by less than the cut-off, else the genus.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from coralid.zero_shot import META_COLUMNS, predictions_table

_DERIVED = ("predicted_genus", "confidence", "runner_up", "margin", "group_or_genus")


def genus_columns(predictions: pd.DataFrame) -> list[str]:
    """The probability columns of a predictions table, in their order."""
    return [c for c in predictions.columns if c not in META_COLUMNS and c not in _DERIVED]


def merge_genera(predictions: pd.DataFrame, merges: Mapping[str, str]) -> pd.DataFrame:
    """A new table where each `merges` key's probability is added to its value's."""
    probs = predictions[genus_columns(predictions)].copy()
    for source, target in merges.items():
        if source in probs and target in probs:
            probs[target] = probs[target] + probs.pop(source)
    return predictions_table(predictions[META_COLUMNS], probs.to_numpy(), list(probs.columns))


def add_group_answer(
    predictions: pd.DataFrame, groups: Mapping[str, Sequence[str]], cutoff: float
) -> pd.DataFrame:
    """A copy with `group_or_genus`: the group when its top member leads the next by < cutoff."""
    out = predictions.copy()
    answer = out["predicted_genus"].astype(object).copy()
    for name, members in groups.items():
        cols = [g for g in members if g in out.columns]
        if len(cols) < 2:
            continue
        ranked = np.sort(out[cols].to_numpy(), axis=1)
        lead = ranked[:, -1] - ranked[:, -2]
        hit = out["predicted_genus"].isin(cols).to_numpy() & (lead < cutoff)
        answer[hit] = name
    out["group_or_genus"] = answer
    return out


def grouped_accuracy(
    joined: pd.DataFrame, groups: Mapping[str, Sequence[str]]
) -> dict[str, int]:
    """Counts over expert rows (`status == "in_set"`): exact genus, right group, wrong."""
    rows = joined[joined["status"] == "in_set"]
    member_of = {g: name for name, members in groups.items() for g in members}
    exact = rows["group_or_genus"] == rows["expert_genus"]
    group = (rows["group_or_genus"] != rows["predicted_genus"]) & (
        rows["expert_genus"].map(member_of) == rows["group_or_genus"]
    )
    return {
        "n": len(rows),
        "exact_genus": int(exact.sum()),
        "right_group": int(group.sum()),
        "wrong": int(len(rows) - exact.sum() - group.sum()),
    }
