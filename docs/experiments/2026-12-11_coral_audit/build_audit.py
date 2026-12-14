# Colab cell for the second review ("coral audit"), run after the bootstrap and config cells of
# notebooks/02_zero_shot.ipynb with BRANCH = "feat/blur-flag" and EXTRAS = "dino,viz", and after
# compute_focus.py has written <reports>/focus_measures_2026-12-11/focus.parquet. CPU works
# (DinoVdeau on 120 crops: roughly 10-20 min); a GPU is faster. Needs `cfg`, `paths`.
#
# What it does:
# 1. Pool: kept crops with a blur score and at least 2,000 interior pixels at 224 px, on photos
#    that hold none of the crops labelled before (the reviewer's 103-crop page, Assaf's 77 rows).
# 2. One crop per photo, stratified by lap_norm_224 (seed 20261212):
#    45 below 0.055 (flagged now), 30 in 0.055-0.09 (near the line), 45 at 0.09 or more.
#    `weight` = crops in the stratum's pool / crops drawn, for whole-run rates.
# 3. DinoVdeau's head on the masked_square crop of each: the 31 class scores and the margin.
# 4. Two JPEGs per crop (masked as the models see it; box with 40% context), longest side 240.
# Output (a new folder): <reports>/coral_audit_<date>/audit.zip (images + items.json for the
# blind review page: key and uid only) and items.parquet (everything, for the analysis).
import io
import json
import zipfile

import cv2
import numpy as np
import pandas as pd

from coralid.crops import bbox_crop, masked_square_crop
from coralid.evaluation import load_expert_set
from coralid.explore.dino import DinoVdeauClassifier
from coralid.explore.head import noncoral_margin, score_crops
from coralid.focus import FLAG_BELOW, FOCUS_TABLE, MIN_INNER_224
from coralid.images import load_in_mask_frame
from coralid.manifest import read_manifest
from coralid.masks import json_name_for, load_mask_json
from coralid.reports import new_report_folder

SEED, N = 20261212, {"low": 45, "near": 30, "high": 45}
LABEL_CHECK = f"{REPO_DIR}/docs/experiments/2026-12-11_dinovdeau_label_check/items_103.json"

focus = pd.read_parquet(cfg.reports_dir / FOCUS_TABLE)
kept = read_manifest(cfg.manifest_path).query("keep")[["uid", "image_name"]]
used = {u.rsplit("#", 1)[0] for u in pd.DataFrame(json.load(open(LABEL_CHECK)))["uid"]}
used |= set(load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv")["image_name"])
pool = kept.merge(focus[["uid", "lap_norm_224", "inner_px_224"]], on="uid")
pool = pool[(pool.inner_px_224 >= MIN_INNER_224) & ~pool.image_name.isin(used)].copy()
pool["stratum"] = pd.cut(
    pool.lap_norm_224, [-np.inf, FLAG_BELOW, 0.09, np.inf], right=False, labels=list(N)
).astype(str)
rng = np.random.default_rng(SEED)
pool["r"] = rng.random(len(pool))
picks = []
taken: set[str] = set()
for stratum, n in N.items():  # one crop per photo, across strata too
    s = pool[(pool.stratum == stratum) & ~pool.image_name.isin(taken)].sort_values("r")
    s = s.drop_duplicates("image_name").head(n)
    taken |= set(s.image_name)
    picks.append(s.assign(weight=(pool.stratum == stratum).sum() / len(s)))
pick = pd.concat(picks).drop(columns="r").reset_index(drop=True)
print("pool", len(pool), "crops on", pool.image_name.nunique(), "photos | picked", len(pick))
print(pick.stratum.value_counts().to_string())

clf = DinoVdeauClassifier()
sc = score_crops(cfg, pick.uid, clf, variants=("masked_square",)).drop(columns="variant")
sc["dinovdeau_margin"] = noncoral_margin(sc[clf.labels])
pick = pick.merge(sc, on="uid", how="left")
pred = pd.read_parquet(paths.predictions)[["image_name", "coral_id", "predicted_genus", "confidence"]]
pred["uid"] = pred.image_name.astype(str) + "#" + pred.coral_id.astype(int).astype(str)
pick = pick.merge(pred[["uid", "predicted_genus", "confidence"]], on="uid", how="left")


def jpg(a, side=240):
    h, w = a.shape[:2]
    f = side / max(h, w)
    a = cv2.resize(a, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()


pick["key"] = pick.uid.str.replace("#", "_").str.replace(".", "_")
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    for name, g in pick.groupby("image_name"):
        mf = load_mask_json(cfg.json_dir / json_name_for(name))
        im = load_in_mask_frame(cfg.images_dir / name, *mf.frame)
        by = mf.by_id()
        for _, r in g.iterrows():
            a = by[int(r.uid.rsplit("#", 1)[1])]
            z.writestr(f"{r.key}_m.jpg", jpg(masked_square_crop(im, a["bbox"], a["segmentation"])))
            z.writestr(f"{r.key}_c.jpg", jpg(bbox_crop(im, a["bbox"], 0.4)))
    # the page is blind: it gets the key and uid only, in a shuffled order
    order = pick.sample(frac=1, random_state=SEED)[["uid", "key"]]
    z.writestr("items.json", json.dumps(order.to_dict("records")))
folder = new_report_folder(cfg.reports_dir, "coral_audit")
(folder / "audit.zip").write_bytes(buf.getvalue())
pick.to_parquet(folder / "items.parquet")
print(len(pick), "crops |", round(len(buf.getvalue()) / 1e6, 2), "MB |", folder)
