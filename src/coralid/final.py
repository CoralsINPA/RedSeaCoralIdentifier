"""The final answers: one table per run with every adopted rule applied (December 2026).

This is the pipeline's last step and its only output for users. It takes the 20-genus zero-shot
baseline (`coralid.baseline`), applies the decisions adopted by the lead (see
`docs/output_decisions.md` and `docs/final_pipeline.md`) in their fixed order, and adds nothing
new:

1. Favia's probability merged into Dipsastraea (`postprocess.merge_genera`);
2. close calls inside look-alike groups flagged `uncertain`, the genus kept as the answer;
3. Pavona answered only at P >= 0.95, else "unidentifiable" (`postprocess.set_aside_unsure`);
4. Pavona, Montipora, Echinopora and Leptastrea answers flagged `low_reliability`;
5. the gatekeeper (`coralid.gatekeeper`): crops above its line answer "not_coral" or
   "unidentifiable" from its stored score table.

`final_table` returns one row per kept crop with a plain `answer` column (a genus,
"not_coral" or "unidentifiable") and the flags that qualify it. `genus_mix`, `per_photo_counts`
and `final_summary` describe it; `write_final` saves all of it into a new folder.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from coralid.focus import UNIDENTIFIABLE
from coralid.gatekeeper import GATE_UNSCORED, route_gatekeeper
from coralid.genera import GeneraConfig, load_genera
from coralid.noncoral import NOT_CORAL
from coralid.postprocess import finalize
from coralid.predictions import distribution_vs_ground_truth

GENUS, SET_ASIDE_NOT_CORAL, SET_ASIDE_UNSURE = "genus", "not_coral", "unidentifiable"
TABLE_COLUMNS = [
    "image_name",
    "coral_id",
    "bbox",
    "area",
    "answer",
    "answer_kind",
    "confidence",
    "uncertain",
    "uncertain_group",
    "low_reliability",
    "gate_status",
    "p_not_usable",
    "top_genus",
]
README_TEXT = """Final answers of the coral genus pipeline (coralid {version}, commit {commit}).

final_answers.csv / .parquet: one row per kept crop (mask) of the run.
  image_name, coral_id  the photo and the mask's id in its mask JSON (key: image_name#coral_id)
  bbox, area            the mask's box [x, y, w, h] and area, in the mask frame (long side 2560)
  answer                a genus, "not_coral" (not living hard coral: dead or soft coral, clam,
                        rock) or "unidentifiable" (too blurred, or an unsure Pavona)
  answer_kind           genus / not_coral / unidentifiable
  confidence            BioCLIP's probability of its top genus (Favia merged into Dipsastraea)
  uncertain             True: a close call inside a look-alike group (uncertain_group names it);
                        the genus is still the answer
  low_reliability       True for Pavona, Montipora, Echinopora and Leptastrea answers: often wrong
                        (mostly dead coral named as a genus in the blind check)
  gate_status           the gatekeeper: answer / not_usable / blurred
  p_not_usable          the gatekeeper's probability that the crop is not usable coral
  top_genus             BioCLIP's top genus before any rule (for reference only)
genus_mix.csv: the genus answers' mix against the survey counts (shares within the 19 genera).
per_photo_counts.csv: per photo, the number of answers of each genus and of each set-aside kind.
summary.json: counts and the survey distance (total variation distance, 0 to 1).

What the answers are worth (docs/final_pipeline.md): about 63% of genus answers fall on usable
living hard coral (200 crops, not blind); on the expert's 51 landscape crops 35 are named exactly,
1 is set aside, 15 are wrong. The massive look-alike genera (Dipsastraea, Favites, Goniastrea,
Leptastrea, Cyphastrea, Platygyra) are the least reliable names; use per-genus counts with care.
"""


def final_table(
    predictions: pd.DataFrame,
    usable_scores: pd.DataFrame,
    genera: GeneraConfig | None = None,
) -> pd.DataFrame:
    """One row per crop with every adopted rule applied, in the column order `TABLE_COLUMNS`.

    `predictions`: the baseline's predictions table (one row per kept crop, the 20 genus
    probabilities). `usable_scores`: the gatekeeper's score table. Raises if any crop has no
    gatekeeper score (the gatekeeper must decide every crop of a final table).
    """
    g = genera or load_genera()
    top = predictions["predicted_genus"].to_numpy()
    routed = route_gatekeeper(finalize(predictions, g), usable_scores)
    unscored = int((routed["gate_status"] == GATE_UNSCORED).sum())
    if unscored:
        raise ValueError(f"{unscored} crop(s) have no gatekeeper score; no final table without it")
    out = routed.copy()
    out["answer"] = out["group_or_genus"].astype(object)
    out["answer_kind"] = GENUS
    out.loc[out["answer"] == NOT_CORAL, "answer_kind"] = SET_ASIDE_NOT_CORAL
    out.loc[out["answer"] == UNIDENTIFIABLE, "answer_kind"] = SET_ASIDE_UNSURE
    genus_rows = out["answer_kind"] == GENUS
    out["uncertain"] = out["uncertain"].astype(bool) & genus_rows
    out["low_reliability"] = out["low_reliability"].astype(bool) & genus_rows
    group = out["uncertain_group"].astype(object)
    out["uncertain_group"] = [
        g if keep else None for g, keep in zip(group, out["uncertain"], strict=True)
    ]
    out["top_genus"] = top
    return out[TABLE_COLUMNS].reset_index(drop=True)


def genus_answers(table: pd.DataFrame) -> pd.DataFrame:
    """The rows of a final table whose answer is a genus."""
    return table[table["answer_kind"] == GENUS]


def genus_mix(
    table: pd.DataFrame,
    gt_path: str | Path | None,
    label_set: str | Sequence[str],
    merges: Mapping[str, str],
) -> pd.DataFrame:
    """The genus answers' mix, against the survey counts when `gt_path` is given."""
    rows = genus_answers(table).assign(predicted_genus=lambda d: d["answer"])
    if gt_path is None:
        counts = rows["answer"].value_counts()
        return pd.DataFrame({"predicted_n": counts, "predicted_share": counts / counts.sum()})
    return distribution_vs_ground_truth(rows, gt_path, label_set, dict(merges))


def per_photo_counts(table: pd.DataFrame) -> pd.DataFrame:
    """Per photo: the number of answers of each genus and of each set-aside kind (wide)."""
    counts = table.groupby(["image_name", "answer"]).size().unstack(fill_value=0)
    first = [c for c in (SET_ASIDE_NOT_CORAL, SET_ASIDE_UNSURE) if c in counts.columns]
    genera = sorted(c for c in counts.columns if c not in first)
    out = counts[genera + first]
    out.insert(0, "genus_answers", out[genera].sum(axis=1))
    out.insert(0, "crops", counts.sum(axis=1))
    return out.reset_index()


def final_summary(table: pd.DataFrame, mix: pd.DataFrame | None = None) -> dict[str, Any]:
    """Counts of the final table and, with a survey mix, the survey distance."""
    kinds = table["answer_kind"].value_counts()
    genus = genus_answers(table)
    out: dict[str, Any] = {
        "crops": len(table),
        "photos": int(table["image_name"].nunique()),
        "genus_answers": int(kinds.get(GENUS, 0)),
        "not_coral": int(kinds.get(SET_ASIDE_NOT_CORAL, 0)),
        "unidentifiable": int(kinds.get(SET_ASIDE_UNSURE, 0)),
        "gatekeeper_answered": int((table["gate_status"] == "answer").sum()),
        "uncertain_share_of_genus_answers": float(genus["uncertain"].mean()) if len(genus) else 0.0,
        "low_reliability_share_of_genus_answers": (
            float(genus["low_reliability"].mean()) if len(genus) else 0.0
        ),
    }
    if mix is not None and "survey_share" in mix.columns:
        out["survey_distance"] = float(
            0.5 * (mix["predicted_share"] - mix["survey_share"]).abs().sum()
        )
    return out


@dataclass(frozen=True)
class FinalOutput:
    """What `write_final` saved, and where."""

    folder: Path
    summary: dict[str, Any]
    files: list[Path] = field(default_factory=list)


def write_final(
    folder: Path,
    table: pd.DataFrame,
    mix: pd.DataFrame,
    summary: Mapping[str, Any],
    provenance: Mapping[str, Any],
) -> FinalOutput:
    """Save the final table (CSV and parquet), the genus mix, per-photo counts, the summary with
    its provenance, and a README into `folder` (which must be new and empty)."""
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} is not empty; final answers are never overwritten")
    folder.mkdir(parents=True, exist_ok=True)
    files = []
    csv = table.assign(bbox=table["bbox"].map(_bbox_text))
    files.append(_write(folder / "final_answers.csv", lambda p: csv.to_csv(p, index=False)))
    files.append(_write(folder / "final_answers.parquet", lambda p: _parquet(table, p)))
    files.append(_write(folder / "genus_mix.csv", lambda p: mix.to_csv(p)))
    per_photo = per_photo_counts(table)
    files.append(
        _write(folder / "per_photo_counts.csv", lambda p: per_photo.to_csv(p, index=False))
    )
    meta = {**dict(summary), "provenance": dict(provenance)}
    files.append(
        _write(folder / "summary.json", lambda p: p.write_text(json.dumps(meta, indent=1)))
    )
    text = README_TEXT.format(
        version=provenance.get("coralid", "?"), commit=provenance.get("commit", "?")
    )
    files.append(_write(folder / "README.txt", lambda p: p.write_text(text)))
    return FinalOutput(folder, dict(summary), files)


def _bbox_text(bbox: Any) -> str:
    try:
        return "[" + ", ".join(f"{float(v):g}" for v in bbox) + "]"
    except TypeError:
        return ""


def _parquet(table: pd.DataFrame, path: Path) -> None:
    table.assign(
        bbox=table["bbox"].map(lambda b: [float(v) for v in b] if b is not None else None)
    ).to_parquet(path, index=False)


def _write(path: Path, writer: Any) -> Path:
    writer(path)
    return path
