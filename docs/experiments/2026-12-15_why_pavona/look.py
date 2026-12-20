# Colab cell (CPU), after the setup and config cells of notebooks/02_zero_shot.ipynb. Needs `cfg`
# and DATA_ROOT. A look, post hoc: trains, tunes and chooses nothing; Assaf's set is not used.
# Question (lead, 2026-12-15): what makes BioCLIP answer Pavona - bad masks, blur, or something else?
# Compares Pavona answers with all other genus answers, on our crops and on CoralscapesV2, and makes
# picture sheets. Writes <reports>/why_pavona_<date>/.
import json

import cv2
import numpy as np
import pandas as pd

from coralid.baseline import load_baseline
from coralid.coralscapes import class_rule, decode_window
from coralid.crops import masked_square_crop
from coralid.focus import full_focus_table
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.images import load_in_mask_frame
from coralid.masks import decode_segmentation, json_name_for, load_mask_json
from coralid.noncoral import _uids
from coralid.postprocess import finalize
from coralid.reports import new_report_folder

g = load_genera()
GENERA = [x for x in g.genera("hard20") if x not in dict(g.merges)]
folder = new_report_folder(cfg.reports_dir, "why_pavona")
rng = np.random.default_rng(0)

# --- our crops: numbers ----------------------------------------------------------------------
ours = route_gatekeeper(finalize(load_baseline(cfg).predictions), full_usable_table(cfg)).reset_index(drop=True)
ours["uid"] = _uids(ours).to_numpy()
ans = ours[ours["group_or_genus"].isin(GENERA)].copy()
P = ans[GENERA].to_numpy()
order = np.argsort(-P, axis=1)
ans["conf"] = P[np.arange(len(P)), order[:, 0]]
ans["margin"] = ans["conf"] - P[np.arange(len(P)), order[:, 1]]
ans["runner_up"] = np.array(GENERA)[order[:, 1]]
ans["p_pavona"] = ans["Pavona"]
focus = full_focus_table(cfg)
ans["lap_norm_224"] = ans["uid"].map(focus.drop_duplicates("uid").set_index("uid")["lap_norm_224"])
man = pd.read_parquet(cfg.manifest_path)
man["uid"] = _uids(man).to_numpy()
man = man.drop_duplicates("uid").set_index("uid")
for c in ("area", "predicted_iou", "stability_score", "aspect", "frame_w", "frame_h"):
    ans[c] = ans["uid"].map(man[c])
ans["area_share"] = ans["area"] / (ans["frame_w"] * ans["frame_h"])
ans["is_pavona"] = ans["group_or_genus"] == "Pavona"
cols = ["conf", "margin", "p_not_usable", "p_non_usable", "p_blurred", "lap_norm_224",
        "area_share", "predicted_iou", "stability_score", "aspect"]
summ = ans.groupby("is_pavona")[cols].median().T.rename(columns={False: "other_answers", True: "pavona"})
summ["n_other"], summ["n_pavona"] = int((~ans["is_pavona"]).sum()), int(ans["is_pavona"].sum())
print("Our answered crops, medians (Pavona answers vs all other genus answers):\n", summ.round(3).to_string())
summ.to_csv(folder / "1_ours_pavona_vs_other_medians.csv")

pav = ans[ans["is_pavona"]]
print("\nPavona answers: runner-up genus\n", pav["runner_up"].value_counts().head(6).to_string())
by_photo = pav.groupby("image_name").size().sort_values(ascending=False)
top10 = by_photo.head(max(1, len(by_photo) // 10)).sum() / len(pav)
print(f"\nPavona answers: {len(pav)} in {len(by_photo)} of {ans['image_name'].nunique()} photos with answers; "
      f"the top 10% of those photos hold {top10:.0%} of them; most in one photo: {by_photo.iloc[0]}")
share = ans.groupby("image_name")["is_pavona"].mean()
print("photos where over half the answers are Pavona:", int((share > 0.5).sum()))
bands = pd.cut(pav["conf"], [0, 0.5, 0.9, 0.99, 1.0])
print("\nPavona answers by confidence:\n", bands.value_counts().sort_index().to_string())

# --- CoralscapesV2: numbers ------------------------------------------------------------------
v2 = pd.read_parquet(cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15" / "predictions_raw.parquet")
store = pd.concat([pd.read_parquet(f"{DATA_ROOT}/external_data/coralscapes_v2/regions_{s}.parquet")
                   for s in ("train", "validation", "test")]).set_index("region_id")
assert v2.index.isin(store.index).all(), "prediction index is not region_id"
v2["kind"] = v2["cs_class"].map(lambda c: class_rule(c).kind if class_rule(c) else "unused")
v2["area"] = store.loc[v2.index, "area"].to_numpy()
v2["pav_ans"] = v2["group_or_genus"] == "Pavona"
v2["real_pav"] = v2["cs_class"] == "pavona alive"
v2["conf"] = v2[GENERA].max(axis=1)


def colour(rid):
    s = store.loc[rid]
    img, m = decode_window(s["jpeg"], s["mask_png"])
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[m]
    return hsv[:, 1].mean(), hsv[:, 2].mean(), float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.CV_64F)[m].var())


hsv = np.array([colour(r) for r in v2.index])
v2["saturation"], v2["brightness"], v2["detail"] = hsv[:, 0], hsv[:, 1], hsv[:, 2]
v2["group"] = np.select([v2["pav_ans"] & v2["real_pav"], v2["pav_ans"], v2["real_pav"]],
                        ["Pavona answer, real Pavona", "Pavona answer, not Pavona", "real Pavona, other answer"],
                        "other answer, not Pavona")
t2 = v2.groupby("group")[["conf", "area", "saturation", "brightness", "detail"]].median()
t2["n"] = v2.groupby("group").size()
print("\nCoralscapesV2 regions, medians:\n", t2.round(2).to_string())
t2.to_csv(folder / "2_v2_medians.csv")
share_pav = v2.groupby("cs_class")["pav_ans"].agg(["size", "mean"]).sort_values("mean", ascending=False)
print("\nCoralscapesV2: share of each class answered Pavona (classes with >= 30 regions)\n",
      share_pav[share_pav["size"] >= 30].round(3).head(12).to_string())
share_pav.to_csv(folder / "3_v2_pavona_share_by_class.csv")


# --- picture sheets --------------------------------------------------------------------------
def tile(a, side=220):
    h, w = a.shape[:2]
    f = side / max(h, w)
    a = cv2.resize(a, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    c = np.full((side, side, 3), 255, np.uint8)
    y, x = (side - a.shape[0]) // 2, (side - a.shape[1]) // 2
    c[y:y + a.shape[0], x:x + a.shape[1]] = a
    return c


def outlined(img, m):
    o = img.copy()
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cnts, -1, (255, 0, 0), max(2, img.shape[1] // 150))
    return o


def sheet(pairs, path, cols=4):
    """pairs: (masked crop, surroundings, caption). Two tiles per item, `cols` items per row."""
    rows = []
    for i in range(0, len(pairs), cols):
        cells = []
        for a, b, cap in pairs[i:i + cols]:
            t = np.hstack([tile(a), tile(b)])
            band = np.full((26, t.shape[1], 3), 255, np.uint8)
            cv2.putText(band, cap[:60], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            cells.append(np.vstack([t, band]))
        while len(cells) < cols:
            cells.append(np.full_like(cells[0], 255))
        rows.append(np.hstack([np.pad(c, ((4, 4), (4, 4), (0, 0)), constant_values=200) for c in cells]))
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def our_pairs(df):
    out = []
    for name, gr in df.groupby("image_name"):
        mf = load_mask_json(cfg.json_dir / json_name_for(name))
        im = load_in_mask_frame(cfg.images_dir / name, mf.width, mf.height)
        by = {int(x["id"]): x for x in mf.annotations}
        for _, r in gr.iterrows():
            a = by[int(r["coral_id"])]
            m = decode_segmentation(a["segmentation"], *im.shape[:2]).astype(bool)
            x, y, w, h = [int(v) for v in a["bbox"]]
            pad = int(0.6 * max(w, h))
            y0, x0 = max(0, y - pad), max(0, x - pad)
            ctx = outlined(im, m)[y0:y + h + pad, x0:x + w + pad]
            out.append((masked_square_crop(im, a["bbox"], a["segmentation"]), ctx,
                        f"p {r['conf']:.2f} | 2nd {r['runner_up']} | blur {r['lap_norm_224']:.2f}"))
    return out


def v2_pairs(df):
    out = []
    for rid, r in df.iterrows():
        s = store.loc[rid]
        img, m = decode_window(s["jpeg"], s["mask_png"])
        crop = np.where(m[..., None], img, 0).astype(np.uint8)
        ys, xs = np.nonzero(m)
        crop = crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        out.append((crop, outlined(img, m), f"{r['cs_class'].replace(' alive', '')} | p {r['conf']:.2f}"))
    return out


pick = lambda d, n: d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)]  # noqa: E731
sheet(our_pairs(pick(pav[pav["conf"] >= 0.9], 16)), folder / "A_ours_pavona_confident.jpg")
sheet(our_pairs(pick(pav[pav["conf"] < 0.9], 16)), folder / "B_ours_pavona_unsure.jpg")
sheet(v2_pairs(pick(v2[v2["pav_ans"] & ~v2["real_pav"]], 20)), folder / "C_v2_false_pavona.jpg")
sheet(v2_pairs(pick(v2[v2["real_pav"]], 16)), folder / "D_v2_real_pavona.jpg")
json.dump({"note": "post-hoc look; see docs/experiments/2026-12-15_why_pavona"}, open(folder / "README.json", "w"))
print("folder:", folder)
