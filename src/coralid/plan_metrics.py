"""The measurements K1-K10 of the genus plan (`docs/experiments/2026-12-16_genus_plan/`).

Every number, today's baseline included, is computed by these functions from probabilities, so
the baseline and each variant are scored by the same code (nothing is copied from the docs).

CoralscapesV2 (stage 1; every region gets its top genus after the Favia merge, no gatekeeper and
no Pavona rule: `coralscapes_answers`):
- K1 `k1_right_share`: per class with at least 40 regions, the share whose top genus is right;
  then the mean over those classes (8: Porites, Acropora, Pocillopora, Lobophylliidae, Millepora,
  Stylophora, Galaxea, Pavona).
- K2 `k2_class_change`: the per-class change; guard: no class falls more than 10 points.
- K3 `k3_precision`: for each of the 8 genera (Lobophyllia and Acanthastrea together), the share
  of its answers that fall on its class; then the mean; guard: falls no more than 5 points.
- K4 `k4_unnamed`: brain coral, massive, encrusting and the soft corals: the share answered
  Pavona, Millepora or Echinopora; for brain coral also the share answered Platygyra. Reported.
- K10 `mean_top_probability`. Reported.

Eilat (stage 2; gatekeeper frozen, the Pavona and close-call rules run unchanged: `eilat_table`):
- K5 `survey_distance_of`: total variation distance of the genus answers' mix to the survey;
  guard: rises no more than 0.02.
- K6 `churn`: the share of today's genus answers whose answer changes (to another genus, or set
  aside: "unidentifiable" after the Pavona rule), with a from-to table. Crops set aside today
  that get a genus answer are counted apart (`newly_answered`), not in the share, but they do
  count toward the 40% trigger (`trigger_share`; the lead, 2026-12-16). Under 2%: too small,
  record and stop. Over 40%: K7 first.
- K7 `k7_sample`: 24 random changed crops for the picture sheet (read, not computed here).
- K9 `k9_shares`: Pavona's share of genus answers and the close-call rate (`uncertain`).

`stage1_verdict` and `stage2_verdict` apply the plan's pass rules; they take the bars as fixed
arguments with the plan's values as defaults and never change them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from coralid.coralscapes import class_rule
from coralid.gatekeeper import route_gatekeeper
from coralid.postprocess import finalize, merge_genera
from coralid.predictions import distribution_vs_ground_truth
from coralid.zero_shot import META_COLUMNS, predictions_table

# K1's classes: name -> the CoralscapesV2 classes pooled in it (as on 2026-12-15).
GENUS_CLASS_GROUPS: dict[str, tuple[str, ...]] = {
    "porites": ("porites alive",),
    "pavona": ("pavona alive",),
    "galaxea": ("galaxea alive",),
    "acropora": ("acropora alive", "table acropora alive"),
    "pocillopora": ("pocillopora alive",),
    "stylophora": ("stylophora alive",),
    "seriatopora": ("seriatopora alive",),
    "millepora": ("millepora",),
    "lobophylliidae": ("lobophylliidae alive",),
}
MIN_REGIONS = 40
EXPECTED_K1_CLASSES = (
    "acropora",
    "galaxea",
    "lobophylliidae",
    "millepora",
    "pavona",
    "pocillopora",
    "porites",
    "stylophora",
)
UNNAMED_CLASSES: dict[str, tuple[str, ...]] = {
    "brain coral": ("brain coral alive",),
    "massive": ("massive alive",),
    "encrusting": ("thin plate/encrusting coral alive",),
    "soft corals": (
        "soft coral (malacalcyonacea) alive",
        "xeniidae alive",
        "nephtheidae alive",
        "leather coral alive",
    ),
}
FALLBACKS = ("Pavona", "Millepora", "Echinopora")

# The plan's bars (fixed; never re-tuned after a result).
K1_GAIN_STEPS_1_2 = 0.05
K1_GAIN_STEP_3 = 0.10
K2_MAX_DROP = 0.10
K3_MAX_DROP = 0.05
K5_MAX_RISE = 0.02
K6_TOO_SMALL = 0.02
K6_LOOK_FIRST = 0.40
K7_SAMPLE = 24
K9_PAVONA_LOOK = 0.01


def _group_genera(name: str) -> tuple[str, ...]:
    return class_rule(GENUS_CLASS_GROUPS[name][0]).genera


# --------------------------------------------------------------------------- CoralscapesV2


def coralscapes_answers(
    probs: np.ndarray, genera: Sequence[str], merges: Mapping[str, str]
) -> pd.DataFrame:
    """Top genus per region after the merges (no group answer, no Pavona rule, no gatekeeper).

    Returns `predicted_genus` and `confidence` (the merged top probability), row-aligned.
    """
    meta = pd.DataFrame(
        {"image_name": "r", "coral_id": np.arange(len(probs)), "bbox": None, "area": 0}
    )
    table = merge_genera(predictions_table(meta, probs, genera), merges)
    return table[["predicted_genus", "confidence"]].reset_index(drop=True)


def k1_right_share(
    answers: pd.Series, cs_class: pd.Series, min_regions: int = MIN_REGIONS
) -> tuple[pd.DataFrame, float]:
    """K1: per class (at least `min_regions` regions) n, right, share; and the mean share."""
    answers, cs_class = answers.reset_index(drop=True), cs_class.reset_index(drop=True)
    rows = []
    for name, classes in GENUS_CLASS_GROUPS.items():
        inside = cs_class.isin(classes)
        n = int(inside.sum())
        if n < min_regions:
            continue
        right = int(answers[inside].isin(_group_genera(name)).sum())
        rows.append({"class": name, "n": n, "right": right, "share": right / n})
    table = pd.DataFrame(rows).set_index("class").sort_index()
    return table, float(table["share"].mean()) if len(table) else float("nan")


def k2_class_change(
    before: pd.DataFrame, after: pd.DataFrame, max_drop: float = K2_MAX_DROP
) -> tuple[pd.DataFrame, bool]:
    """K2: `after - before` per K1 class; holds if no class falls more than `max_drop`."""
    if list(before.index) != list(after.index):
        raise ValueError("K1 tables of different classes")
    table = pd.DataFrame({"before": before["share"], "after": after["share"]}, index=before.index)
    table["change"] = table["after"] - table["before"]
    return table, bool((table["change"] >= -max_drop - 1e-12).all())


def k3_precision(
    answers: pd.Series, cs_class: pd.Series, classes: Sequence[str] = EXPECTED_K1_CLASSES
) -> tuple[pd.DataFrame, float]:
    """K3: per genus group of `classes`, its answers and the share of them on its class.

    A group with no answer has precision NaN and is left out of the mean (its count shows it).
    """
    answers, cs_class = answers.reset_index(drop=True), cs_class.reset_index(drop=True)
    rows = []
    for name in classes:
        said = answers.isin(_group_genera(name))
        n = int(said.sum())
        right = int((said & cs_class.isin(GENUS_CLASS_GROUPS[name])).sum())
        rows.append(
            {"genus": name, "answers": n, "right": right, "precision": right / n if n else np.nan}
        )
    table = pd.DataFrame(rows).set_index("genus")
    table.attrs["no_answers"] = [g for g in table.index if table.loc[g, "answers"] == 0]
    return table, float(table["precision"].mean())


def k4_unnamed(answers: pd.Series, cs_class: pd.Series) -> pd.DataFrame:
    """K4: per unnamed class group, the share answered Pavona, Millepora or Echinopora (each and
    together) and, for brain coral, Platygyra."""
    answers, cs_class = answers.reset_index(drop=True), cs_class.reset_index(drop=True)
    rows = []
    for name, classes in UNNAMED_CLASSES.items():
        a = answers[cs_class.isin(classes)]
        row = {"class": name, "n": len(a)}
        for g in FALLBACKS:
            row[g] = float((a == g).mean()) if len(a) else np.nan
        row["fallbacks"] = float(a.isin(FALLBACKS).mean()) if len(a) else np.nan
        row["Platygyra"] = (
            float((a == "Platygyra").mean()) if name == "brain coral" and len(a) else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows).set_index("class")


def mean_top_probability(probs: np.ndarray | pd.Series) -> float:
    """K10: the mean of each row's largest probability (or of a confidence column)."""
    a = np.asarray(probs, dtype=float)
    return float((a.max(axis=1) if a.ndim == 2 else a).mean())


def stage1_verdict(
    k1_before: float,
    k1_after: float,
    k2_holds: bool,
    k3_before: float,
    k3_after: float,
    min_gain: float = K1_GAIN_STEPS_1_2,
    k3_max_drop: float = K3_MAX_DROP,
) -> dict[str, object]:
    """Stage 1: K1 rises at least `min_gain`, K2 holds, K3's mean falls no more than
    `k3_max_drop`."""
    gain = k1_after - k1_before
    k3_holds = (k3_after - k3_before) >= -k3_max_drop - 1e-12
    ok = gain >= min_gain - 1e-12 and k2_holds and k3_holds
    return {
        "k1_gain": gain,
        "k1_ok": gain >= min_gain - 1e-12,
        "k2_holds": k2_holds,
        "k3_change": k3_after - k3_before,
        "k3_holds": k3_holds,
        "passed": bool(ok),
    }


# --------------------------------------------------------------------------- Eilat


def eilat_table(
    meta: pd.DataFrame,
    probs: np.ndarray,
    genera: Sequence[str],
    usable_scores: pd.DataFrame,
    genera_config=None,
) -> pd.DataFrame:
    """The final answers of a variant on our crops, with today's gatekeeper decisions frozen.

    `meta`: `image_name, coral_id, bbox, area` row-aligned with `probs` (all kept crops).
    `finalize` (merge, close-call flag, Pavona rule, low-reliability flag) runs unchanged, then
    `route_gatekeeper` with the stored score table, which does not read the new probabilities.
    """
    table = predictions_table(meta[META_COLUMNS], probs, genera)
    return route_gatekeeper(finalize(table, genera_config), usable_scores)


def genus_answers(table: pd.DataFrame, genera: Sequence[str]) -> pd.DataFrame:
    """The rows of an `eilat_table` whose answer is a genus of `genera`."""
    return table[table["group_or_genus"].isin(list(genera))]


def survey_distance_of(
    table: pd.DataFrame,
    genera: Sequence[str],
    gt_path: str | Path,
    label_set: str | Sequence[str],
    merges: Mapping[str, str],
) -> float:
    """K5: total variation distance between the genus answers' mix and the survey's.

    The final answer (`group_or_genus`) is counted, not `predicted_genus`.
    """
    rows = genus_answers(table, genera).copy()
    rows["predicted_genus"] = rows["group_or_genus"]
    mix = distribution_vs_ground_truth(rows, gt_path, label_set, merges)
    return float(0.5 * (mix["predicted_share"] - mix["survey_share"]).abs().sum())


def _keyed(table: pd.DataFrame) -> pd.Series:
    key = table["image_name"].astype(str) + "#" + table["coral_id"].astype(int).astype(str)
    return pd.Series(table["group_or_genus"].astype(object).to_numpy(), index=key)


def churn(before: pd.DataFrame, after: pd.DataFrame, genera: Sequence[str]) -> dict[str, object]:
    """K6 between two `eilat_table`s of the same crops.

    `share`: changed answers among today's genus answers; `from_to`: counts of (before, after)
    among them; `newly_answered`: crops that were not a genus answer and now are; `changed_uids`;
    `trigger_share`: (changed + newly answered) / today's genus answers, the share the 40% K7
    trigger reads (the lead, 2026-12-16, before any run).
    """
    b, a = _keyed(before), _keyed(after)
    if set(b.index) != set(a.index):
        raise ValueError("the two tables hold different crops")
    a = a.reindex(b.index)
    was = b.isin(list(genera))
    changed = was & (a != b)
    from_to = (
        pd.DataFrame({"from": b[changed], "to": a[changed]})
        .value_counts()
        .rename("n")
        .reset_index()
    )
    n_was = int(was.sum())
    newly = int((~was & a.isin(list(genera))).sum())
    return {
        "genus_answers_before": n_was,
        "changed": int(changed.sum()),
        "share": float(changed.sum() / n_was) if n_was else float("nan"),
        "newly_answered": newly,
        "trigger_share": float((changed.sum() + newly) / n_was) if n_was else float("nan"),
        "from_to": from_to,
        "changed_uids": list(b.index[changed]),
    }


def k7_sample(changed_uids: Sequence[str], n: int = K7_SAMPLE, seed: int = 20261216) -> list[str]:
    """K7: `n` random changed crops (all of them if fewer), in a reproducible order."""
    uids = sorted(changed_uids)
    if len(uids) <= n:
        return uids
    rng = np.random.default_rng(seed)
    return [uids[i] for i in sorted(rng.choice(len(uids), n, replace=False))]


def k9_shares(table: pd.DataFrame, genera: Sequence[str]) -> dict[str, float]:
    """K9: Pavona's share of genus answers and the close-call (`uncertain`) rate among them."""
    rows = genus_answers(table, genera)
    if rows.empty:
        return {"pavona_share": float("nan"), "close_call_rate": float("nan"), "n": 0}
    return {
        "pavona_share": float((rows["group_or_genus"] == "Pavona").mean()),
        "close_call_rate": float(rows["uncertain"].astype(bool).mean()),
        "n": len(rows),
    }


def stage2_verdict(
    k5_before: float,
    k5_after: float,
    churn_share: float,
    k7_clash_share: float | None = None,
    k5_max_rise: float = K5_MAX_RISE,
    trigger_share: float | None = None,
) -> dict[str, object]:
    """Stage 2 by the plan's rules. `churn_share` decides the 2% rule; `trigger_share` (default:
    `churn_share`) decides the 40% K7 trigger.

    `status`: "stopped: churn under 2%" (too small to matter), "K7 needed" (churn over 40% and
    no K7 reading yet), "stopped: K7" (more than a third of K7's crops clash), "failed: K5", or
    "passed".
    """
    k5_ok = (k5_after - k5_before) <= k5_max_rise + 1e-12
    trigger = churn_share if trigger_share is None else trigger_share
    if churn_share < K6_TOO_SMALL:
        status = "stopped: churn under 2%"
    elif trigger > K6_LOOK_FIRST and k7_clash_share is None:
        status = "K7 needed"
    elif trigger > K6_LOOK_FIRST and k7_clash_share > 1 / 3:
        status = "stopped: K7"
    elif not k5_ok:
        status = "failed: K5"
    else:
        status = "passed"
    return {"k5_change": k5_after - k5_before, "k5_holds": k5_ok, "status": status}


def mix_distance(a: pd.Series, b: pd.Series, genera: Sequence[str]) -> float:
    """Total variation distance between the genus mixes of two answer series (0 to 1), over
    `genera` (answers outside them are ignored): the survey-distance measure between two groups."""
    pa = a[a.isin(list(genera))].value_counts(normalize=True).reindex(list(genera), fill_value=0)
    pb = b[b.isin(list(genera))].value_counts(normalize=True).reindex(list(genera), fill_value=0)
    return float(0.5 * (pa - pb).abs().sum())
