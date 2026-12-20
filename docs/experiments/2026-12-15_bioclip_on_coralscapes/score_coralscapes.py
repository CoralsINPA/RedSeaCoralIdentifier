# Colab cell (T4), after the bootstrap and config cells of notebooks/02_zero_shot.ipynb
# (BRANCH = "feat/classification"). Needs `cfg`. Design: README.md in this folder (fixed).
# Scores CoralscapesV2's living-coral regions with the pipeline's BioCLIP, raw and colour-matched.
import io
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from coralid.baseline import load_baseline
from coralid.coralscapes import REPO_ID, channel_stats, class_rule, match_colour
from coralid.crops import masked_crop
from coralid.encoders import load_encoder
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.images import load_in_mask_frame
from coralid.masks import decode_rle, decode_segmentation, json_name_for, load_mask_json
from coralid.postprocess import finalize
from coralid.reports import new_report_folder
from coralid.zero_shot import build_text_features, l2_normalize, predictions_table, score

SEED, N_STATS, LOCAL, BATCH = 20261215, 500, "/content/coralscapes_v2", 128
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
comp = pd.read_parquet(cfg.reports_dir / "coralscapes_v2_crops_2026-12-14" / "components.parquet")
comp["rle"] = comp["rle"].map(json.loads)
comp = comp.reset_index(drop=True)
print(len(comp), "regions")
paths = {f: hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=LOCAL) for f in sorted(comp["file"].unique())}


def frame(cell):
    data = cell["bytes"] if isinstance(cell, dict) else cell
    return np.array(Image.open(io.BytesIO(data)).convert("RGB"))


def frames_of(f, rows):
    col = pq.read_table(paths[f], columns=["image"]).column("image")
    return {r: frame(col[int(r)].as_py()) for r in rows}


# --- colour stats (500 + 500, fixed seed) ------------------------------------------------------
rng = np.random.default_rng(SEED)
pick = comp.iloc[rng.choice(len(comp), N_STATS, replace=False)]
imgs, masks = [], []
for f, g in pick.groupby("file"):
    fr = frames_of(f, set(g["row"]))
    for _, r in g.iterrows():
        imgs.append(fr[r["row"]])
        masks.append(decode_rle(r["rle"]).astype(bool))
src = channel_stats(imgs, masks)
ours_all = route_gatekeeper(finalize(load_baseline(cfg).predictions), full_usable_table(cfg))
ours_ans = ours_all[ours_all["group_or_genus"].isin(load_genera().genera("hard20"))]
ours_pick = ours_ans.sample(N_STATS, random_state=SEED)
imgs, masks = [], []
for name, g in ours_pick.groupby("image_name"):
    mf = load_mask_json(cfg.json_dir / json_name_for(name))
    im = load_in_mask_frame(cfg.images_dir / name, mf.width, mf.height)
    by = mf.by_id()
    for cid in g["coral_id"]:
        imgs.append(im)
        masks.append(decode_segmentation(by[int(cid)]["segmentation"], *im.shape[:2]).astype(bool))
tgt = channel_stats(imgs, masks)
del imgs, masks
print("CoralscapesV2 mean/std per channel:", src.round(1).tolist())
print("ours           mean/std per channel:", tgt.round(1).tolist())

# --- score both versions -----------------------------------------------------------------------
zs, crops = cfg.zero_shot, cfg.crops
enc = load_encoder(zs.model)
text = build_text_features(enc, zs.label_set, zs.prompt_format, zs.prompt_set)
genera = load_genera().genera(zs.label_set)
feats = {"raw": {}, "matched": {}}
skipped = 0
for f, g in comp.groupby("file"):
    fr = frames_of(f, set(g["row"]))
    items = {"raw": [], "matched": []}
    keys = []
    for i, r in g.iterrows():
        im = fr[r["row"]]
        versions = {"raw": im, "matched": match_colour(im, src, tgt)}
        cut = {
            k: masked_crop(v, r["bbox"], r["rle"], padding_pct=crops.padding_pct,
                           background=crops.background, min_visible=crops.min_visible)
            for k, v in versions.items()
        }
        if cut["raw"] is None or cut["matched"] is None:
            skipped += 1
            continue
        keys.append(i)
        for k in items:
            items[k].append(enc.preprocess(Image.fromarray(cut[k])))
    for k in items:
        X = [enc.encode_images(items[k][j : j + BATCH]) for j in range(0, len(items[k]), BATCH)]
        if X:
            for i, x in zip(keys, l2_normalize(np.vstack(X)), strict=True):
                feats[k][i] = x
    print(f, len(keys), "scored")
print("skipped (too few visible pixels):", skipped)

folder = new_report_folder(cfg.reports_dir, "bioclip_on_coralscapes")
idx = sorted(feats["raw"])
meta = pd.DataFrame({
    "image_name": [f"{comp.at[i, 'file']}#{comp.at[i, 'row']}" for i in idx],
    "coral_id": idx, "bbox": [comp.at[i, "bbox"] for i in idx], "area": [comp.at[i, "area"] for i in idx],
})
preds = {}
for k in feats:
    X = np.vstack([feats[k][i] for i in idx])
    np.savez_compressed(folder / f"bioclip_features_{k}.npz", region=np.array(idx), X=X.astype(np.float32))
    p = finalize(predictions_table(meta, score(X, text, zs.logit_scale), genera))
    p["cs_class"] = comp.loc[idx, "class_name"].to_numpy()
    p["split"] = comp.loc[idx, "split"].to_numpy()
    p.to_parquet(folder / f"predictions_{k}.parquet")
    preds[k] = p


# --- the fixed numbers -------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


GENUS_GROUPS = {
    "porites": ["porites alive"], "pavona": ["pavona alive"], "galaxea": ["galaxea alive"],
    "acropora": ["acropora alive", "table acropora alive"], "pocillopora": ["pocillopora alive"],
    "stylophora": ["stylophora alive"], "seriatopora": ["seriatopora alive"], "millepora": ["millepora"],
    "lobophylliidae": ["lobophylliidae alive"],
}
rows = []
for name, classes in GENUS_GROUPS.items():
    allowed = class_rule(classes[0]).genera
    for k, p in preds.items():
        sub = p[p["cs_class"].isin(classes)]
        hit = int(sub["group_or_genus"].isin(allowed).sum())
        lo, hi = wilson(hit, len(sub))
        rows.append({"class": name, "version": k, "n": len(sub), "right": hit,
                     "share": round(hit / max(len(sub), 1), 3), "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
recall = pd.DataFrame(rows)
recall.to_csv(folder / "1_recall_by_genus_class.csv", index=False)
print("\n1. Right genus, by CoralscapesV2 genus class\n", recall.pivot(index="class", columns="version", values=["n", "share", "ci_low", "ci_high"]).to_string())

top = []
for k, p in preds.items():
    for c, g in p.groupby("cs_class"):
        vc = g["group_or_genus"].value_counts(normalize=True).head(3)
        top.append({"cs_class": c, "version": k, "n": len(g),
                    "top3": "; ".join(f"{a} {b:.2f}" for a, b in vc.items())})
top = pd.DataFrame(top)
top.to_csv(folder / "2_answers_by_cs_class.csv", index=False)
print("\n2. Most frequent answers per CoralscapesV2 class\n", top.to_string(index=False))

src_rows = []
for k, p in preds.items():
    for gname in ["Pavona", "Porites", "Lobophyllia", "Acanthastrea"]:
        g = p[p["group_or_genus"] == gname]
        vc = g["cs_class"].value_counts(normalize=True).head(5)
        src_rows.append({"answer": gname, "version": k, "n": len(g),
                         "from": "; ".join(f"{a} {b:.2f}" for a, b in vc.items())})
src_df = pd.DataFrame(src_rows)
src_df.to_csv(folder / "3_where_answers_come_from.csv", index=False)
print("\n3. Where answers come from\n", src_df.to_string(index=False))

same = float((preds["raw"]["group_or_genus"].to_numpy() == preds["matched"]["group_or_genus"].to_numpy()).mean())
print(f"\n4. Same answer raw vs colour-matched: {same:.3f}")
print("5. Scored", len(idx), "| skipped", skipped, "| uncertain raw",
      int(preds["raw"]["uncertain"].sum()), "matched", int(preds["matched"]["uncertain"].sum()))
print("folder:", folder)
