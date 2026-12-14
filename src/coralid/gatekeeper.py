"""The gatekeeper: one classifier decides which crops get a genus answer (adopted 2026-12-14).

It replaces the two earlier steps, the non-coral call (`coralid.noncoral`) and blur routing
(`coralid.focus.route_blurred`), which stay in the package for comparison. The classifier is a
multinomial logistic regression with three outcomes (usable living hard coral, not usable,
blurred) on 1,061 inputs per crop: DINOv2-large embeddings of the masked square crop,
DinoVdeau's 31 head scores, log `lap_norm_224`, CoralSCOP's `predicted_iou` and
`stability_score`, log mask area, BioCLIP's confidence and margin. It was trained on 320 labelled
crops (the blind check and the coral audit) and is the average of 100 cross-validation fold
models. The line on P(not usable) answers 70.9% of the run, the share the two earlier steps
answered (`docs/experiments/2026-12-14_usable_classifier/`, rules 1 and 2).

Its scores reach the pipeline as a table made in Colab by
`docs/experiments/2026-12-14_usable_classifier/train_usable.py` into `<reports>/USABLE_TABLE`:
`uid` (`image_name#coral_id`), `p_not_usable`, `p_usable`, `p_non_usable`, `p_blurred`.

A crop above the line is set aside: "not_coral" when the classifier rates "not usable" most
likely (dead coral, soft coral, clam, rock, other: not living hard coral), else "unidentifiable"
(too blurred). Evidence: on 200 fresh crops at equal coverage, usable coral among answers 62.8%
against 55.8% for the two earlier steps (not blind; README, "The lead's review"); on Assaf's
51 landscape rows, 35 exact, 1 set aside, 15 wrong (against 34, 2, 15).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from coralid.focus import UNIDENTIFIABLE
from coralid.noncoral import NOT_CORAL, _uids

USABLE_LINE = 0.8929078819680858  # P(not usable) above this: set aside (line.json, as computed)
USABLE_TABLE = "usable_classifier_2026-12-14/usable_scores.parquet"  # under reports_dir
MIN_COVERAGE = 0.99  # share of predicted crops the score table must cover before routing runs
GATE_ANSWER, GATE_NOT_USABLE, GATE_BLURRED, GATE_UNSCORED = (
    "answer",
    "not_usable",
    "blurred",
    "unscored",
)


def gate_status(
    p_not_usable: Any, p_non_usable: Any, p_blurred: Any, line: float = USABLE_LINE
) -> np.ndarray:
    """One status per crop: "answer", "not_usable", "blurred", or "unscored" (NaN score).

    A crop above the line is "not_usable" if the classifier rates not usable more likely than
    blurred, else "blurred".
    """
    p = np.asarray(p_not_usable, dtype=float)
    non = np.asarray(p_non_usable, dtype=float)
    blur = np.asarray(p_blurred, dtype=float)
    out = np.full(p.shape, GATE_ANSWER, dtype=object)
    above = p > line
    out[above & (non >= blur)] = GATE_NOT_USABLE
    out[above & (non < blur)] = GATE_BLURRED
    out[np.isnan(p)] = GATE_UNSCORED
    return out


def route_gatekeeper(
    predictions: pd.DataFrame, scores: pd.DataFrame, line: float = USABLE_LINE
) -> pd.DataFrame:
    """A copy of a predictions table with the gatekeeper applied.

    `scores` has `uid`, `p_not_usable`, `p_non_usable` and `p_blurred`. Adds `p_not_usable` and
    `gate_status`; set-aside rows answer "not_coral" or "unidentifiable" in `group_or_genus`
    (created from `predicted_genus` if missing). No row is removed; unscored crops are unchanged.
    """
    out = predictions.copy()
    table = scores.drop_duplicates("uid").set_index("uid")
    uid = _uids(out)
    for col in ("p_not_usable", "p_non_usable", "p_blurred"):
        out[col] = uid.map(table[col]).astype(float).to_numpy()
    out["gate_status"] = gate_status(
        out["p_not_usable"], out["p_non_usable"], out["p_blurred"], line
    )
    if "group_or_genus" not in out.columns:
        out["group_or_genus"] = out["predicted_genus"]
    out["group_or_genus"] = out["group_or_genus"].astype(object)
    out.loc[out["gate_status"] == GATE_NOT_USABLE, "group_or_genus"] = NOT_CORAL
    out.loc[out["gate_status"] == GATE_BLURRED, "group_or_genus"] = UNIDENTIFIABLE
    return out


def full_usable_table(cfg: Any) -> pd.DataFrame | None:
    """The gatekeeper's score table (`<reports>/USABLE_TABLE`), or None if it is not there."""
    path = Path(cfg.reports_dir) / USABLE_TABLE
    return pd.read_parquet(path) if path.exists() else None


def route_gatekeeper_if_scored(
    predictions: pd.DataFrame,
    scores: pd.DataFrame | None,
    min_coverage: float = MIN_COVERAGE,
) -> tuple[pd.DataFrame | None, str]:
    """`route_gatekeeper` only when `scores` covers the predictions; else `(None, why skipped)`."""
    if scores is None or scores.empty:
        return None, f"gatekeeper skipped: no score table at <reports>/{USABLE_TABLE}"
    uid = _uids(predictions)
    covered = float(uid.isin(set(scores["uid"])).mean()) if len(uid) else 0.0
    if covered < min_coverage:
        return None, f"gatekeeper skipped: the score table covers {covered:.1%} of the crops"
    out = route_gatekeeper(predictions, scores)
    counts = out["gate_status"].value_counts()
    summary = ", ".join(f"{k} {v}" for k, v in counts.items())
    return out, f"gatekeeper on {len(predictions)} crops: {summary}"
