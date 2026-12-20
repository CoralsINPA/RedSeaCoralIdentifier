# Colab cell (CPU), after the setup and config cells. Needs `cfg`. A look by eye (lead, 2026-12-15):
# 24 of our crops whose answer candidate A changes: 12 Platygyra or Goniastrea -> Acropora and
# 12 Acropora -> Pocillopora, one per photo, seed 20261215. Their photos are written to
# `exclude_from_R2.csv` so the later blind pair choices never use them.
import cv2
import numpy as np
import pandas as pd

from coralid.crops import masked_square_crop
from coralid.images import load_in_mask_frame
from coralid.masks import decode_segmentation, json_name_for, load_mask_json

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
a = pd.read_parquet(folder / "A_on_ours_answers.parquet")
changed = a[a["group_or_genus"] != a["today"]]
rng = np.random.default_rng(20261215)


def pick(rows, n):
    rows = rows.iloc[rng.permutation(len(rows))].drop_duplicates("image_name")
    return rows.head(n)


g1 = pick(changed[changed["today"].isin(["Platygyra", "Goniastrea"]) & (changed["group_or_genus"] == "Acropora")], 12)
g2 = pick(changed[(changed["today"] == "Acropora") & (changed["group_or_genus"] == "Pocillopora")
                  & ~changed["image_name"].isin(g1["image_name"])], 12)
print("picked:", len(g1), "massive -> Acropora,", len(g2), "Acropora -> Pocillopora")


def tile(x, side=220):
    h, w = x.shape[:2]
    f = side / max(h, w)
    x = cv2.resize(x, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    c = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - x.shape[0]) // 2, (side - x.shape[1]) // 2
    c[y0:y0 + x.shape[0], x0:x0 + x.shape[1]] = x
    return c


def pairs(df):
    out = []
    for name, gr in df.groupby("image_name"):
        mf = load_mask_json(cfg.json_dir / json_name_for(name))
        im = load_in_mask_frame(cfg.images_dir / name, mf.width, mf.height)
        by = {int(x["id"]): x for x in mf.annotations}
        for _, r in gr.iterrows():
            an = by[int(r["coral_id"])]
            m = decode_segmentation(an["segmentation"], *im.shape[:2]).astype(np.uint8)
            o = im.copy()
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(o, cnts, -1, (255, 0, 0), max(2, im.shape[1] // 150))
            x, y, w, h = [int(v) for v in an["bbox"]]
            pad = int(0.6 * max(w, h))
            ctx = o[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
            out.append((masked_square_crop(im, an["bbox"], an["segmentation"]), ctx,
                        f"{r['today']} -> {r['group_or_genus']} | hint p {r['cs_p']:.2f}"))
    return out


def sheet(items, path, cols=4):
    rows = []
    for i in range(0, len(items), cols):
        cells = []
        for x, ctx, cap in items[i:i + cols]:
            t = np.hstack([tile(x), tile(ctx)])
            band = np.full((26, t.shape[1], 3), 255, np.uint8)
            cv2.putText(band, cap[:60], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
            cells.append(np.vstack([t, band]))
        while len(cells) < cols:
            cells.append(np.full_like(cells[0], 255))
        rows.append(np.hstack([np.pad(c, ((4, 4), (4, 4), (0, 0)), constant_values=200) for c in cells]))
    cv2.imwrite(str(path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


sheet(pairs(g1), folder / "A_look_massive_to_acropora.jpg")
sheet(pairs(g2), folder / "A_look_acropora_to_pocillopora.jpg")
pd.concat([g1, g2])[["image_name", "coral_id", "today", "group_or_genus"]].to_csv(folder / "exclude_from_R2.csv", index=False)
print("folder:", folder)
