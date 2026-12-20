# Colab cell (CPU), step 0b of notebooks/explore/full_res_patches.ipynb, after step 0. Needs `cfg`.
# Reads only step 0's tables (step0_windows.parquet, step0_photo_sizes.csv); runs no model.
# Question: how many genus answers are ENLARGED today (the padded crop's short side in the mask
# frame is under the model's 224 px), and how much real detail cutting the same crop from the
# original photo would add. Rule fixed before running: README.md, "Step 0b".
# Writes step0b_by_genus.csv into <reports>/full_res_patches_2026-12-16/.
import numpy as np
import pandas as pd

from coralid.patches import CROP_PADDING, MODEL_INPUT

GO_SHARE = 0.20  # go if at least this share of genus answers (all, or the look-alike genera) gains
GAIN_LINE = 1.3  # ... at least this much real detail

folder = cfg.reports_dir / "full_res_patches_2026-12-16"
win = pd.read_parquet(folder / "step0_windows.parquet")
sz = pd.read_csv(folder / "step0_photo_sizes.csv")
sz["image_name"] = sz["image_name"].astype(str).str.strip()
win["image_name"] = win["uid"].str.rsplit("#", n=1).str[0]
d = win.merge(sz[["image_name", "scale"]], on="image_name", how="left", validate="m:1")
if d["scale"].isna().any():
    raise ValueError(f"{int(d['scale'].isna().sum())} crops have no photo size")

padded = d["short_side"] * (1 + 2 * CROP_PADDING)  # today's crop short side, mask-frame px
d["enlarged_today"] = padded < MODEL_INPUT
# real pixels reaching the model: today min(padded, 224); from the original min(padded*scale, 224)
d["gain"] = np.minimum(padded * d["scale"], MODEL_INPUT) / np.minimum(padded, MODEL_INPUT)

LOOKALIKE = ["Dipsastraea", "Favites", "Goniastrea", "Leptastrea", "Cyphastrea", "Acanthastrea",
             "Lobophyllia"]


def summary(x):
    return pd.Series(
        {
            "crops": len(x),
            "share_enlarged_today": x["enlarged_today"].mean(),
            f"share_gain_{GAIN_LINE}x": (x["gain"] >= GAIN_LINE).mean(),
            "median_gain_if_enlarged": x.loc[x["enlarged_today"], "gain"].median(),
        }
    )


tab = d.groupby("answer").apply(summary).sort_values("crops", ascending=False)
tab.loc["ALL"] = summary(d)
tab.loc["LOOK-ALIKE (7 genera)"] = summary(d[d["answer"].isin(LOOKALIKE)])
tab.to_csv(folder / "step0b_by_genus.csv")
with pd.option_context("display.width", 200):
    print(tab.round(3).to_string())
col = f"share_gain_{GAIN_LINE}x"
best = max(tab.loc["ALL", col], tab.loc["LOOK-ALIKE (7 genera)", col])
print(
    f"\nGenus answers gaining >= {GAIN_LINE}x real detail from the original photo: all "
    f"{tab.loc['ALL', col]:.1%}, look-alike {tab.loc['LOOK-ALIKE (7 genera)', col]:.1%} -> "
    f"{'GO (design the original-photo crop)' if best >= GO_SHARE else 'STOP'} "
    f"(rule: at least {GO_SHARE:.0%} in either)"
)
