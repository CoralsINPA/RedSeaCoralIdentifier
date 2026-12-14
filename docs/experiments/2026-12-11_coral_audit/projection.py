"""Projected effect of each choice on the full run, from the audit's weighted random sample.

Usage: python projection.py items.parquet answers.csv predictions.parquet
"Good" answer = a genus given on a living hard coral not answered "too blurred".
Precision = weighted share of the answered crops that are good. Bootstrap within strata.
"""

import sys

import numpy as np
import pandas as pd

from coralid.postprocess import finalize

items, answers, preds = sys.argv[1:4]
a = pd.read_csv(answers).merge(pd.read_parquet(items), on="uid")
p = finalize(pd.read_parquet(preds))
p["uid"] = p["image_name"].astype(str) + "#" + p["coral_id"].astype(str)
a = a.merge(p[["uid", "group_or_genus"]].rename(columns={"group_or_genus": "pred"}), on="uid")
a["good"] = (a["what"] == "hard") & (a["sharp"] != "blurred")
a["dino"] = a["dinovdeau_margin"] > 0.58
a["blur"] = a["sharp"] == "blurred"
a["pavona"] = a["pred"] == "Pavona"


def stats(b):
    w = b["weight"]
    one = np.ones(len(b), bool)

    def prec(keep):
        return w[keep & b["good"]].sum() / w[keep].sum()

    return {
        "precision today": prec(one),
        "+ DinoVdeau 0.58": prec(~b["dino"]),
        "+ blur 0.055": prec(b["lap_norm_224"] >= 0.055),
        "+ DinoVdeau + blur 0.055": prec(~b["dino"] & (b["lap_norm_224"] >= 0.055)),
        "+ perfect blur": prec(~b["blur"]),
        "+ DinoVdeau + perfect blur": prec(~b["dino"] & ~b["blur"]),
        "Pavona share today": w[b["pavona"]].sum() / w.sum(),
        "Pavona share + DinoVdeau + perfect blur": w[b["pavona"] & ~b["dino"] & ~b["blur"]].sum() / w.sum(),
    }


rng = np.random.default_rng(1)
boot = pd.DataFrame(
    [
        stats(a.groupby("stratum", group_keys=False).apply(lambda g: g.sample(len(g), replace=True, random_state=rng.integers(1e9))))
        for _ in range(2000)
    ]
)
out = pd.DataFrame({"point": pd.Series(stats(a)), "p5": boot.quantile(0.05), "p95": boot.quantile(0.95)}) * 100
print(out.round(1).to_string())
