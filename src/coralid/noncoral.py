"""The non-coral call: crops DinoVdeau's own head reads as non-coral answer "not_coral".

DinoVdeau (a DINOv2-large reef model with its own 31-class head) is run in the exploration
package (`coralid.explore.head`), which no pipeline module may import. Its scores reach the
pipeline as a table: `uid` (`image_name#coral_id`) and `dinovdeau_margin`, the highest non-coral
class score minus the highest coral class score, on the masked square crop. The table is made
by `docs/experiments/2026-12-12_noncoral/score_margins.py` (Colab, GPU) into
`<reports>/MARGIN_TABLE`.

The line comes from the 120-crop coral audit, by a rule fixed before any answer
(`docs/experiments/2026-12-11_coral_audit/`, Results): the loosest margin with at most 5%
(weighted) of hard + soft corals above it, on crops not answered too blurred. Margin AUC 0.82,
bootstrap 90% 0.41-0.58; it catches about 22% of non-corals (mostly dead coral). Scored once on
Assaf's set afterwards: 1 of 54 hard corals above it (also blur-flagged), 9 of 16 unidentifiable.

Apply it before blur routing (`coralid.focus.route_blurred`): a blurred crop then answers
"unidentifiable", since a blurry coral is not evidence of a non-coral.

Since 2026-12-14 the gatekeeper (`coralid.gatekeeper`) replaces this call and blur routing;
both are kept for comparison. The DinoVdeau head scores are among the gatekeeper's inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NONCORAL_ABOVE = 0.580078125  # margin above this: "not_coral" (the audit's line, as computed)
NOT_CORAL = "not_coral"
CORAL_OK, CORAL_FLAGGED, CORAL_UNSCORED = "coral", "not_coral", "unscored"
MARGIN_TABLE = "dinovdeau_margins_2026-12-12/margins.parquet"  # under reports_dir
MIN_COVERAGE = 0.99  # share of predicted crops the margin table must cover before routing runs


def _uids(df: pd.DataFrame) -> pd.Series:
    """`image_name#coral_id` with normalised keys, as in the margin and focus tables."""
    from coralid.predictions import normalize_keys

    keys = normalize_keys(df[["image_name", "coral_id"]])
    return pd.Series(
        (keys["image_name"] + "#" + keys["coral_id"].astype(str)).to_numpy(), index=df.index
    )


def noncoral_status(margin: Any, above: float = NONCORAL_ABOVE) -> np.ndarray:
    """One status per crop: "coral", "not_coral", or "unscored" (NaN margin)."""
    m = np.asarray(margin, dtype=float)
    out = np.full(m.shape, CORAL_OK, dtype=object)
    out[m > above] = CORAL_FLAGGED
    out[np.isnan(m)] = CORAL_UNSCORED
    return out


def route_noncoral(
    predictions: pd.DataFrame, margins: pd.DataFrame, above: float = NONCORAL_ABOVE
) -> pd.DataFrame:
    """A copy of a predictions table with the non-coral call applied.

    `margins` has `uid` and `dinovdeau_margin`. Adds `dinovdeau_margin` and `noncoral_status`;
    "not_coral" rows answer "not_coral" in `group_or_genus` (created from `predicted_genus` if
    missing). No row is removed, and crops with no margin are "unscored" and unchanged.
    """
    out = predictions.copy()
    m = margins.drop_duplicates("uid").set_index("uid")["dinovdeau_margin"]
    out["dinovdeau_margin"] = _uids(out).map(m).astype(float).to_numpy()
    out["noncoral_status"] = noncoral_status(out["dinovdeau_margin"], above)
    if "group_or_genus" not in out.columns:
        out["group_or_genus"] = out["predicted_genus"]
    out["group_or_genus"] = out["group_or_genus"].astype(object)
    out.loc[out["noncoral_status"] == CORAL_FLAGGED, "group_or_genus"] = NOT_CORAL
    return out


def full_margin_table(cfg: Any) -> pd.DataFrame | None:
    """The margin table of the whole run (`<reports>/MARGIN_TABLE`), or None if it is not there."""
    path = Path(cfg.reports_dir) / MARGIN_TABLE
    return pd.read_parquet(path) if path.exists() else None


def route_noncoral_if_scored(
    predictions: pd.DataFrame,
    margins: pd.DataFrame | None,
    min_coverage: float = MIN_COVERAGE,
) -> tuple[pd.DataFrame | None, str]:
    """`route_noncoral` only when `margins` covers the predictions; else `(None, why skipped)`."""
    if margins is None or margins.empty:
        return None, f"non-coral call skipped: no margin table at <reports>/{MARGIN_TABLE}"
    uid = _uids(predictions)
    covered = float(uid.isin(set(margins["uid"])).mean()) if len(uid) else 0.0
    if covered < min_coverage:
        return None, f"non-coral call skipped: the margin table covers {covered:.1%} of the crops"
    out = route_noncoral(predictions, margins)
    counts = out["noncoral_status"].value_counts()
    summary = ", ".join(f"{k} {v}" for k, v in counts.items())
    return out, f"non-coral call on {len(predictions)} crops: {summary}"
