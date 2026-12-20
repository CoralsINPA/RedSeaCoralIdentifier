# Colab cell (CPU), step 0 of notebooks/explore/full_res_patches.ipynb, after its setup and config
# cells. Needs `cfg`. Design and the go / stop rule: README.md in this folder (fixed before running).
# Descriptive only: runs no model and reads no expert labels.
# Writes into <reports>/full_res_patches_2026-12-16/:
#   step0_windows.parquet   one row per genus answer: answer, windows, detail ratio, short side
#   step0_summary.csv       the same by answered genus
#   step0_photo_sizes.csv   each photo's original size against its mask frame
import time

import numpy as np
import pandas as pd
from PIL import Image

from coralid.baseline import load_baseline
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.manifest import read_manifest
from coralid.masks import decode_segmentation, json_name_for, load_mask_json
from coralid.noncoral import _uids
from coralid.patches import WINDOW, detail_ratio, select_windows, window_positions
from coralid.postprocess import finalize

GO_SHARE = 0.25  # go if at least this share of genus answers holds one window or more

folder = cfg.reports_dir / "full_res_patches_2026-12-16"
folder.mkdir(exist_ok=True)
g = load_genera()
merges = dict(g.merges)
GENERA = [x for x in g.genera("hard20") if x not in merges]
LOOKALIKE = sorted({m for members in g.groups.values() for m in members})

scores = full_usable_table(cfg)
if scores is None:
    raise FileNotFoundError("the gatekeeper's score table is missing")
now = route_gatekeeper(finalize(load_baseline(cfg).predictions, g), scores).reset_index(drop=True)
now["uid"] = _uids(now).to_numpy()
ans = now.loc[now["group_or_genus"].isin(GENERA), ["uid", "coral_id", "group_or_genus"]]
man = read_manifest(cfg.manifest_path)
man["uid"] = _uids(man).to_numpy()
cols = ["uid", "image_name", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
ans = ans.merge(man[cols], on="uid", how="left", validate="1:1")
if ans["bbox_w"].isna().any():
    raise ValueError(f"{int(ans['bbox_w'].isna().sum())} answers have no manifest row")
print(f"genus answers today: {len(ans)} on {ans['image_name'].nunique()} photos")

rows = []
t0 = time.time()
for i, (name, grp) in enumerate(ans.groupby("image_name")):
    mf = load_mask_json(cfg.json_dir / json_name_for(name))
    by = mf.by_id()
    for r in grp.itertuples():
        mask = decode_segmentation(by[int(r.coral_id)]["segmentation"], mf.height, mf.width)
        pos = window_positions(mask, (r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h))
        rows.append(
            {
                "uid": r.uid,
                "answer": r.group_or_genus,
                "n_windows": len(select_windows(pos)),
                "short_side": int(min(r.bbox_w, r.bbox_h)),
                "detail_ratio": detail_ratio(r.bbox_w, r.bbox_h),
            }
        )
    if i % 200 == 0:
        print(f"  {i} photos, {len(rows)} crops, {time.time() - t0:.0f} s")
win = pd.DataFrame(rows)
win.to_parquet(folder / "step0_windows.parquet")


def summary(d):
    return pd.Series(
        {
            "crops": len(d),
            "share_1plus_windows": (d["n_windows"] >= 1).mean(),
            "share_2plus_windows": (d["n_windows"] >= 2).mean(),
            "median_windows": d["n_windows"].median(),
            "median_short_side_px": d["short_side"].median(),
            "share_more_detail": (d["detail_ratio"] > 1).mean(),
            "share_1_5x_more_detail": (d["detail_ratio"] > 1.5).mean(),
        }
    )


tab = win.groupby("answer").apply(summary).sort_values("crops", ascending=False)
tab.loc["ALL"] = summary(win)
tab.loc["LOOK-ALIKE (7 genera)"] = summary(win[win["answer"].isin(LOOKALIKE)])
tab.to_csv(folder / "step0_summary.csv")
with pd.option_context("display.width", 200, "display.max_columns", 20):
    print((tab.round(3)).to_string())

share = (win["n_windows"] >= 1).mean()
print(
    f"\nWindow {WINDOW} px, cover >= 0.8: {share:.1%} of genus answers hold at least one window "
    f"-> {'GO' if share >= GO_SHARE else 'STOP'} (rule: at least {GO_SHARE:.0%})"
)

# Original photo sizes (header only) against the mask frame.
frames = man.groupby("image_name")[["frame_w", "frame_h"]].first()
sizes = []
for name, fr in frames.iterrows():
    with Image.open(cfg.images_dir / name) as im:
        w, h = im.size
    sizes.append({"image_name": name, "orig_w": w, "orig_h": h, "frame_w": fr.frame_w,
                  "frame_h": fr.frame_h})
sz = pd.DataFrame(sizes)
sz["scale"] = np.maximum(sz["orig_w"], sz["orig_h"]) / np.maximum(sz["frame_w"], sz["frame_h"])
sz.to_csv(folder / "step0_photo_sizes.csv", index=False)
print("\noriginal long side (photos):")
print(np.maximum(sz["orig_w"], sz["orig_h"]).value_counts().sort_index().to_string())
print(f"photos larger than their mask frame: {(sz['scale'] > 1.001).sum()} of {len(sz)}; "
      f"median scale {sz['scale'].median():.2f}")
print("folder:", folder)
