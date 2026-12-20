"""After scoring: merge genera and answer look-alikes as a group (`configs/genera.yaml`).

Both work on a saved predictions table, on CPU, and return a new table; nothing is re-encoded.

- `merge_genera`: add a genus's probability to another's (Favia -> Dipsastraea) and recompute
  `predicted_genus, confidence, runner_up, margin`. The merged genus's column is dropped.
- `add_group_answer`: a `group_or_genus` column (the answer) and an uncertainty flag. A close call
  is a top genus in a look-alike group that leads the group's next member by less than the
  cut-off. With `mode="flag"` (the default in `genera.yaml` since 2026-12-14: the output must be a
  genus) the answer stays the genus and `uncertain` / `uncertain_group` mark the close call; with
  `mode="answer"` (the rule of 2026-12-07) the group name replaces the genus.
- `set_aside_unsure`: a genus listed in `min_confidence` is answered only when its probability
  reaches the listed value; below it the answer becomes "unidentifiable" (Pavona at 0.95, decided
  2026-12-15 by the lead, docs/experiments/2026-12-15_answer_rules/).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from coralid.focus import UNIDENTIFIABLE
from coralid.genera import GeneraConfig, load_genera
from coralid.noncoral import NOT_CORAL
from coralid.zero_shot import META_COLUMNS, predictions_table

_DERIVED = (
    "predicted_genus",
    "confidence",
    "runner_up",
    "margin",
    "group_or_genus",
    "uncertain",
    "uncertain_group",
    "low_reliability",
)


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
    predictions: pd.DataFrame,
    groups: Mapping[str, Sequence[str]],
    cutoff: float,
    mode: str = "answer",
) -> pd.DataFrame:
    """A copy with `group_or_genus`, `uncertain` and `uncertain_group`.

    A close call: the top genus is in a group and leads the group's next member by < cutoff.
    `uncertain` is True there and `uncertain_group` holds the group's name (else None). The answer
    `group_or_genus` is the genus with `mode="flag"`, the group name with `mode="answer"`.
    """
    if mode not in ("answer", "flag"):
        raise ValueError(f"mode must be 'answer' or 'flag', got '{mode}'")
    out = predictions.copy()
    answer = out["predicted_genus"].astype(object).copy()
    flagged = pd.Series([None] * len(out), index=out.index, dtype=object)
    for name, members in groups.items():
        cols = [g for g in members if g in out.columns]
        if len(cols) < 2:
            continue
        ranked = np.sort(out[cols].to_numpy(), axis=1)
        lead = ranked[:, -1] - ranked[:, -2]
        hit = out["predicted_genus"].isin(cols).to_numpy() & (lead < cutoff)
        flagged[hit] = name
        if mode == "answer":
            answer[hit] = name
    out["group_or_genus"] = answer
    out["uncertain"] = flagged.notna().to_numpy()
    out["uncertain_group"] = flagged.to_numpy()
    return out


def answered(predictions: pd.DataFrame) -> pd.DataFrame:
    """The rows that give a genus answer: without "unidentifiable" (blur) and "not_coral" rows.

    Use it before comparing a genus mix with the survey, so set-aside crops do not count.
    """
    answer = predictions.get("group_or_genus", predictions["predicted_genus"])
    return predictions[~answer.isin([UNIDENTIFIABLE, NOT_CORAL])]


def grouped_accuracy(joined: pd.DataFrame, groups: Mapping[str, Sequence[str]]) -> dict[str, int]:
    """Counts over expert rows (`status == "in_set"`).

    `exact_genus`, `right_group`, `unidentifiable` (set aside by blur routing, not a mistake),
    `not_coral` (a coral the non-coral call set aside: a miss, counted apart from wrong genera),
    `no_answer` (no prediction left, e.g. removed by blur routing) and `wrong` (the rest).
    """
    rows = joined[joined["status"] == "in_set"]
    member_of = {g: name for name, members in groups.items() for g in members}
    answer = rows.get("group_or_genus", rows["predicted_genus"])
    exact = answer == rows["expert_genus"]
    group = (answer != rows["predicted_genus"]) & (rows["expert_genus"].map(member_of) == answer)
    unidentifiable = answer == UNIDENTIFIABLE
    not_coral = answer == NOT_CORAL
    no_answer = answer.isna()
    return {
        "n": len(rows),
        "exact_genus": int(exact.sum()),
        "right_group": int(group.sum()),
        "unidentifiable": int(unidentifiable.sum()),
        "not_coral": int(not_coral.sum()),
        "no_answer": int(no_answer.sum()),
        "wrong": int(len(rows) - (exact | group | unidentifiable | not_coral | no_answer).sum()),
    }


def fixed_and_broken(
    before: pd.DataFrame, after: pd.DataFrame, groups: Mapping[str, Sequence[str]]
) -> pd.DataFrame:
    """Expert rows (`status == "in_set"`) whose answer turned right (`fixed`) or wrong (`broken`).

    Both are `EvaluationReport.joined` tables of the same expert rows. The answer is
    `group_or_genus` if present, else `predicted_genus`; the expert's genus or its group is right.
    """
    member_of = {g: name for name, members in groups.items() for g in members}

    def right(joined: pd.DataFrame) -> pd.Series:
        rows = joined[joined["status"] == "in_set"].set_index(["image_name", "coral_id"])
        answer = rows.get("group_or_genus", rows["predicted_genus"])
        return (answer == rows["expert_genus"]) | (answer == rows["expert_genus"].map(member_of))

    b, a = right(before), right(after)
    changed = a[a != b.reindex(a.index)]
    rows = after[after["status"] == "in_set"].set_index(["image_name", "coral_id"])
    out = rows.loc[changed.index, ["expert_genus", "predicted_genus"]]
    return out.assign(change=["fixed" if v else "broken" for v in changed])


def finalize(predictions: pd.DataFrame, genera: GeneraConfig | None = None) -> pd.DataFrame:
    """The merges and groups of `genera.yaml` applied to a predictions table."""
    g = genera or load_genera()
    merged = merge_genera(predictions, g.merges)
    out = add_group_answer(merged, g.groups, g.group_cutoff, g.group_mode)
    out = set_aside_unsure(out, g.min_confidence)
    return mark_low_reliability(out, g.low_reliability)


def set_aside_unsure(
    predictions: pd.DataFrame, min_confidence: Mapping[str, float]
) -> pd.DataFrame:
    """A copy where an answer naming a genus of `min_confidence` whose probability is below the
    listed value becomes "unidentifiable" (set aside, like a blurred crop). Other rows unchanged."""
    out = predictions.copy()
    if not min_confidence:
        return out
    if "group_or_genus" not in out.columns:
        out["group_or_genus"] = out["predicted_genus"]
    out["group_or_genus"] = out["group_or_genus"].astype(object)
    for genus, least in min_confidence.items():
        if genus not in out.columns:
            continue
        unsure = (out["group_or_genus"] == genus) & (out[genus] < least)
        out.loc[unsure, "group_or_genus"] = UNIDENTIFIABLE
    return out


def mark_low_reliability(predictions: pd.DataFrame, low: Sequence[str]) -> pd.DataFrame:
    """Add `low_reliability`: True where the answer is a genus listed in `genera.yaml`
    `low_reliability` (mostly wrong on random crops, blind check 2026-12-14). The answer is kept."""
    out = predictions.copy()
    answer = out.get("group_or_genus", out["predicted_genus"])
    out["low_reliability"] = answer.isin(list(low))
    return out


def low_reliability_share(predictions: pd.DataFrame, low: Sequence[str]) -> float:
    """The share of genus answers (`answered`) that fall on a low-reliability genus."""
    rows = answered(predictions)
    if rows.empty:
        return float("nan")
    return float(rows.get("group_or_genus", rows["predicted_genus"]).isin(list(low)).mean())
