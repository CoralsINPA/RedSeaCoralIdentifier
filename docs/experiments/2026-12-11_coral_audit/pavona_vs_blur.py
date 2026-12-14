"""Is Pavona the model's answer for blurred crops? (2026-12-12)

Usage: python pavona_vs_blur.py items.parquet answers.csv predictions.parquet focus.parquet
"""

import sys

import pandas as pd

from coralid.postprocess import finalize

items, answers, preds, focus = sys.argv[1:5]
p = finalize(pd.read_parquet(preds))
p["uid"] = p["image_name"].astype(str) + "#" + p["coral_id"].astype(str)
a = pd.read_csv(answers).merge(pd.read_parquet(items), on="uid").merge(p[["uid", "group_or_genus"]], on="uid")
a["pavona"] = a["group_or_genus"] == "Pavona"
print("Audit, by sharpness answer (n, Pavona calls, weighted Pavona rate %):")
for s, g in a.groupby("sharp"):
    print(f"  {s:8s} n={len(g):3d} pavona={g['pavona'].sum():2d} rate={100 * g['weight'][g['pavona']].sum() / g['weight'].sum():.1f}")
print("Audit, Pavona calls by what:", a[a["pavona"]]["what"].value_counts().to_dict())

m = p.merge(pd.read_parquet(focus)[["uid", "lap_norm_224"]], on="uid")
m["decile"] = pd.qcut(m["lap_norm_224"], 10, labels=False)
print("\nFull run, Pavona share (%) by lap_norm_224 decile (0 = blurriest):")
print(m.groupby("decile")["group_or_genus"].apply(lambda s: round(100 * (s == "Pavona").mean(), 1)).to_string())
print("\nmedian confidence: Pavona", m[m["group_or_genus"] == "Pavona"]["confidence"].median().round(3),
      "others", m[m["group_or_genus"] != "Pavona"]["confidence"].median().round(3))
