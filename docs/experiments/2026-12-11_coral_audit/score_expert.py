"""Score the audit's two cut-offs once on Assaf's expert set (run after both lines were fixed).

Usage: python score_expert.py <dir> BLUR_LINE DINO_LINE
<dir> holds Drive files: predictions.parquet (<run>/predictions/finetuned-bioclip__taxonomy_v1__
hard20__all.parquet), manifest.parquet, assaf_expert_test_set.csv, focus.parquet
(<reports>/focus_measures_2026-12-11/) and expert_scores.parquet (<reports>/dinovdeau_head_expert_
2026-12-11/, DinoVdeau margins). Uses the notebook's own code path (02_zero_shot, cell a2).
The 0.055 row only re-checks the earlier, already-recorded result (docs/blur_filter.md).
"""

import sys
from pathlib import Path

import pandas as pd

from coralid.evaluation import evaluate, load_expert_set
from coralid.focus import route_blurred
from coralid.genera import load_genera
from coralid.orientation import add_orientation
from coralid.postprocess import finalize, grouped_accuracy

d, blur_line, dino_line = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
g = load_genera()
pred = finalize(pd.read_parquet(d / "predictions.parquet"))
expert = add_orientation(
    load_expert_set(d / "assaf_expert_test_set.csv", "hard20"), pd.read_parquet(d / "manifest.parquet")
)
landscape = expert[expert["orientation"] == "landscape"]
focus = pd.read_parquet(d / "focus.parquet")

rows = {"merged+groups": grouped_accuracy(evaluate(pred, landscape, "hard20").joined, g.groups)}
for line in (0.055, blur_line):
    routed = route_blurred(pred, focus, flag_below=line)
    j = evaluate(routed, landscape, "hard20").joined
    rows[f"+blur < {line:.3f}"] = grouped_accuracy(j, g.groups)
    if line == blur_line:
        set_aside = j[(j["status"] == "in_set") & (j["group_or_genus"] == "unidentifiable")]
print("Expert landscape rows (in set):")
print(pd.DataFrame(rows).T.to_string())
cols = [c for c in ("uid", "image_name", "coral_id", "expert_genus", "predicted_genus") if c in set_aside]
print(f"\nin-set rows set aside by the blur line {blur_line:.3f}:")
print(set_aside[cols].to_string(index=False))

# blur line on all 77 rows by Assaf's category
e = pd.read_parquet(d / "expert_scores.parquet")
e = e[e["variant"] == "masked_square"].merge(focus[["uid", "lap_norm_224"]], on="uid", how="left")
e["blur_flag"] = e["lap_norm_224"] < blur_line
e["dino_flag"] = e["margin"] > dino_line
soft = {"Cladiella", "Litophyton", "Sinularia"}
e["category"] = e["status"].where(~e["expert_raw"].isin(soft), "soft coral")
print(f"\nAll 77 rows, flags by Assaf's category (blur < {blur_line:.3f}, DinoVdeau margin > {dino_line}):")
print(e.groupby("category")[["blur_flag", "dino_flag"]].agg(["sum", "count"]).to_string())
print("\nhard corals (in set) flagged as non-coral by DinoVdeau:")
print(e[(e["status"] == "in_set") & e["dino_flag"]][["uid", "expert_raw", "margin"]].to_string(index=False))
