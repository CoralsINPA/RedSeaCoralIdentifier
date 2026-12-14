# Colab cell (CPU is enough), run after the bootstrap and config cells of
# notebooks/02_zero_shot.ipynb (BRANCH = "feat/blur-flag"), once the DinoVdeau margin table covers
# every crop. Needs `cfg`, `paths`, REPO_DIR. Design: README.md (fixed before any crop was drawn).
#
# 1. The output checked: merged+groups predictions with the non-coral call (no blur routing).
#    Stratum "answered" = crops still given a genus or group; stratum "not_coral" = the rest.
# 2. Pool: every kept crop on photos holding none of the crops labelled before (the 103-crop label
#    check, Assaf's 77 rows, the 120-crop coral audit).
# 3. One crop per photo across both strata (seed 20261213): 150 answered, 50 not_coral.
#    `weight` = crops in the stratum's pool / crops drawn.
# 4. Two JPEGs per crop (masked as the models see it; box with 40% context), longest side 240.
# Output (a new folder): <reports>/blind_check_<date>/check.zip (images + items.json for the
# blind page: key and uid only, shuffled) and items.parquet (everything, for the analysis).
import io
import json
import zipfile

import cv2
import numpy as np
import pandas as pd

from coralid.baseline import load_baseline
from coralid.crops import bbox_crop, masked_square_crop
from coralid.evaluation import load_expert_set
from coralid.focus import full_focus_table
from coralid.images import load_in_mask_frame
from coralid.masks import json_name_for, load_mask_json
from coralid.noncoral import NOT_CORAL, _uids, full_margin_table, route_noncoral
from coralid.postprocess import finalize
from coralid.reports import new_report_folder

SEED, N = 20261213, {"answered": 150, "not_coral": 50}
EXP = f"{REPO_DIR}/docs/experiments"

out = route_noncoral(finalize(load_baseline(cfg).predictions), full_margin_table(cfg))
out["uid"] = _uids(out).to_numpy()
focus = full_focus_table(cfg).drop_duplicates("uid").set_index("uid")
out["lap_norm_224"] = out["uid"].map(focus["lap_norm_224"])
out["inner_px_224"] = out["uid"].map(focus["inner_px_224"])
out["stratum"] = np.where(out["group_or_genus"] == NOT_CORAL, "not_coral", "answered")

used = {u.rsplit("#", 1)[0] for u in pd.DataFrame(json.load(open(f"{EXP}/2026-12-11_dinovdeau_label_check/items_103.json")))["uid"]}
used |= set(load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv")["image_name"])
used |= set(pd.read_parquet(cfg.reports_dir / "coral_audit_2026-12-11" / "items.parquet")["image_name"])
pool = out[~out["image_name"].astype(str).isin(used)].copy()
rng = np.random.default_rng(SEED)
pool["r"] = rng.random(len(pool))
picks, taken = [], set()
for stratum, n in N.items():
    s = pool[(pool["stratum"] == stratum) & ~pool["image_name"].isin(taken)].sort_values("r")
    s = s.drop_duplicates("image_name").head(n)
    taken |= set(s["image_name"])
    picks.append(s.assign(weight=(pool["stratum"] == stratum).sum() / len(s)))
cols = ["uid", "image_name", "coral_id", "stratum", "weight", "predicted_genus", "group_or_genus",
        "confidence", "dinovdeau_margin", "lap_norm_224", "inner_px_224"]
pick = pd.concat(picks)[cols].reset_index(drop=True)
print("photos excluded", len(used), "| pool", len(pool), "crops on", pool["image_name"].nunique(), "photos")
print(pool["stratum"].value_counts().to_string(), "\npicked:", pick["stratum"].value_counts().to_dict())


def jpg(a, side=240):
    h, w = a.shape[:2]
    f = side / max(h, w)
    a = cv2.resize(a, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()


pick["key"] = pick["uid"].str.replace("#", "_").str.replace(".", "_")
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    for name, g in pick.groupby("image_name"):
        mf = load_mask_json(cfg.json_dir / json_name_for(name))
        im = load_in_mask_frame(cfg.images_dir / name, *mf.frame)
        by = mf.by_id()
        for _, r in g.iterrows():
            a = by[int(r["coral_id"])]
            z.writestr(f"{r['key']}_m.jpg", jpg(masked_square_crop(im, a["bbox"], a["segmentation"])))
            z.writestr(f"{r['key']}_c.jpg", jpg(bbox_crop(im, a["bbox"], 0.4)))
    order = pick.sample(frac=1, random_state=SEED)[["uid", "key"]]  # blind: key and uid only
    z.writestr("items.json", json.dumps(order.to_dict("records")))
folder = new_report_folder(cfg.reports_dir, "blind_check")
(folder / "check.zip").write_bytes(buf.getvalue())
pick.to_parquet(folder / "items.parquet")
print(len(pick), "crops |", round(len(buf.getvalue()) / 1e6, 2), "MB |", folder)
