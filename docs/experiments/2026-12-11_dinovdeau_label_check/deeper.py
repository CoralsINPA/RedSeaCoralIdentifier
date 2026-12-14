"""Follow-up on the finished review: where the head's margin separates coral from non-coral,
and whether the crops the reviewer called blurred are low on the manifest's sharpness.

Usage: python deeper.py answers_2026-12-11_final.csv <manifest.parquet>
The manifest is Drive <run>/manifest/manifest.parquet (column `sharpness` = Laplacian variance
of the masked crop, the pipeline's blur measure; keep threshold 80).
"""

import sys

import numpy as np
import pandas as pd
from summarize import load


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg)))


def main(answers_csv, manifest_path):
    a = load(answers_csv)
    a["blurred_note"] = a.note.fillna("").str.contains("blur", case=False)
    c = a[a.coral.isin(["coral", "not"])]

    def sep(df, name):
        print(f"{name}: n coral {int((df.coral == 'coral').sum())}, n not {int((df.coral == 'not').sum())}, "
              f"AUC margin (not vs coral) {auc(df[df.coral == 'not'].margin, df[df.coral == 'coral'].margin):.3f}")

    sep(c, "all clear calls")
    sep(c[c.cluster.notna()], "cluster sample only")
    sep(c[c.why.str.startswith("coral cluster")], "within coral clusters")
    sep(c[~c.blurred_note], "clear calls without a blur note")
    print("\nnon-coral kinds (notes):",
          c[c.coral == "not"].note.fillna("").str.contains("clam").map({True: "clam", False: "dead coral / other"}).value_counts().to_dict())

    m = pd.read_parquet(manifest_path)[["uid", "sharpness", "keep"]]
    kept = m[m.keep]
    pct = kept.sharpness.rank(pct=True)
    kept = kept.assign(sharp_pct=pct)
    b = a.merge(kept[["uid", "sharpness", "sharp_pct"]], on="uid", how="left")
    print("\nreviewed crops found in the manifest's kept crops:", int(b.sharpness.notna().sum()), "of", len(b))
    print("sharpness percentile (among all 16,080 kept crops), by the reviewer's blur note:")
    print(b.groupby("blurred_note").sharp_pct.describe()[["count", "min", "25%", "50%", "75%", "max"]].round(2).to_string())
    print("AUC sharpness (not blurred vs blurred):",
          round(auc(b[~b.blurred_note].sharpness.dropna(), b[b.blurred_note].sharpness.dropna()), 3))
    print("\nblur-noted crops:")
    print(b[b.blurred_note][["uid", "coral", "why", "margin", "sharpness", "sharp_pct"]]
          .sort_values("sharp_pct").round(2).to_string(index=False))
    print("\nkept-crop sharpness percentiles 1/5/10/25/50:",
          np.percentile(kept.sharpness, [1, 5, 10, 25, 50]).round(0).tolist())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
