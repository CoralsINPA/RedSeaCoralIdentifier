# Colab cell (CPU), after the bootstrap and config cells. Needs `cfg` and STEP_FOLDER (a step's
# report folder holding stage2_changed.csv and stage2_K7_sample_uids.csv). K7 of the genus plan:
# the 24 sampled changed crops, each as the masked crop beside its surroundings (mask outline in
# red), captioned with the old and new names, on one sheet `K7_sheet.jpg` in STEP_FOLDER (a new
# file; refuses to overwrite). Read by Claude for an obvious growth-form clash, then shown to the
# lead. Layout copied from docs/experiments/2026-12-15_coralscapes_classifier/a_sheet.py.
import cv2
import numpy as np
import pandas as pd

from coralid.crops import masked_square_crop
from coralid.images import load_in_mask_frame
from coralid.masks import decode_segmentation, json_name_for, load_mask_json

folder = STEP_FOLDER  # noqa: F821 (set by the caller)
out_path = folder / "K7_sheet.jpg"
if out_path.exists():
    raise SystemExit(f"{out_path} exists; refusing to overwrite it")
changed = pd.read_csv(folder / "stage2_changed.csv").set_index("uid")
uids = pd.read_csv(folder / "stage2_K7_sample_uids.csv")["uid"].tolist()
rows = changed.loc[uids].reset_index()
rows["image_name"] = rows["uid"].str.rsplit("#", n=1).str[0]
rows["coral_id"] = rows["uid"].str.rsplit("#", n=1).str[1].astype(int)


def tile(x, side=220):
    h, w = x.shape[:2]
    f = side / max(h, w)
    x = cv2.resize(x, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    c = np.full((side, side, 3), 255, np.uint8)
    y0, x0 = (side - x.shape[0]) // 2, (side - x.shape[1]) // 2
    c[y0:y0 + x.shape[0], x0:x0 + x.shape[1]] = x
    return c


items = {}
for name, gr in rows.groupby("image_name"):
    mf = load_mask_json(cfg.json_dir / json_name_for(name))  # noqa: F821
    im = load_in_mask_frame(cfg.images_dir / name, mf.width, mf.height)  # noqa: F821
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
        items[r["uid"]] = (masked_square_crop(im, an["bbox"], an["segmentation"]), ctx,
                           f"{r['uid'][-18:]}: {r['before']} -> {r['after']}")
items = [items[u] for u in uids]
sheet_rows, cols = [], 4
for i in range(0, len(items), cols):
    cells = []
    for x, ctx, cap in items[i:i + cols]:
        t = np.hstack([tile(x), tile(ctx)])
        band = np.full((26, t.shape[1], 3), 255, np.uint8)
        cv2.putText(band, cap[:60], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(np.vstack([t, band]))
    while len(cells) < cols:
        cells.append(np.full_like(cells[0], 255))
    sheet_rows.append(np.hstack([np.pad(c, ((4, 4), (4, 4), (0, 0)), constant_values=200) for c in cells]))
cv2.imwrite(str(out_path), cv2.cvtColor(np.vstack(sheet_rows), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
print("K7 sheet:", out_path, "|", len(items), "crops")
