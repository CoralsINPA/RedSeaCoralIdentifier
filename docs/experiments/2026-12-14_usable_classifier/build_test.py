# Colab cell (CPU is enough), run after train_usable.py (the model and its line are frozen in
# <reports>/usable_classifier_<date>/). Needs `cfg`, REPO_DIR. Design: README.md.
# The fresh test sample: 200 kept crops, one per photo, uniformly at random (seed 20261214), on
# photos holding none of the crops labelled before (label check, expert set, coral audit, blind
# check). Records for each the adopted pipeline's answer (non-coral call + blur 0.055) and the
# classifier's, for the analysis; the review page shows neither. Writes a new
# <reports>/usable_test_<date>/ with test.zip (images + items.json: key and uid only, shuffled)
# and items.parquet.
import io
import json
import zipfile

import cv2
import numpy as np
import pandas as pd

from coralid.baseline import load_baseline
from coralid.crops import bbox_crop, masked_square_crop
from coralid.evaluation import load_expert_set
from coralid.focus import full_focus_table, route_if_measured
from coralid.images import load_in_mask_frame
from coralid.masks import json_name_for, load_mask_json
from coralid.noncoral import _uids, full_margin_table, route_noncoral
from coralid.postprocess import answered, finalize
from coralid.reports import new_report_folder

SEED, N = 20261214, 200
EXP = f"{REPO_DIR}/docs/experiments"

pred = finalize(load_baseline(cfg).predictions)
pred["uid"] = _uids(pred).to_numpy()
routed, note = route_if_measured(route_noncoral(pred, full_margin_table(cfg)), full_focus_table(cfg))
print(note)
pipeline_answers = set(_uids(answered(routed)))
usable_dir = sorted(cfg.reports_dir.glob("usable_classifier_*"))[-1]
clf = pd.read_parquet(usable_dir / "usable_scores.parquet").set_index("uid")
print("classifier:", usable_dir.name, json.loads((usable_dir / "line.json").read_text()))

used = {u.rsplit("#", 1)[0] for u in pd.DataFrame(json.load(open(f"{EXP}/2026-12-11_dinovdeau_label_check/items_103.json")))["uid"]}
used |= set(load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv")["image_name"])
for folder_name in ("coral_audit_2026-12-11", "blind_check_2026-12-13"):
    used |= set(pd.read_parquet(cfg.reports_dir / folder_name / "items.parquet")["image_name"])
pool = pred[~pred["image_name"].astype(str).isin(used)].copy()
rng = np.random.default_rng(SEED)
pool["r"] = rng.random(len(pool))
pick = pool.sort_values("r").drop_duplicates("image_name").head(N).copy()
pick["weight"] = len(pool) / len(pick)
pick["pipeline_answers"] = pick["uid"].isin(pipeline_answers)
pick["clf_answers"] = pick["uid"].map(clf["answer"]).astype(bool)
pick["p_not_usable"] = pick["uid"].map(clf["p_not_usable"])
pick["reason"] = pick["uid"].map(clf["reason"])
cols = ["uid", "image_name", "coral_id", "weight", "predicted_genus", "group_or_genus", "confidence",
        "pipeline_answers", "clf_answers", "p_not_usable", "reason"]
pick = pick[cols].reset_index(drop=True)
print("photos excluded", len(used), "| pool", len(pool), "crops on", pool["image_name"].nunique(), "photos | picked", len(pick))
print("pipeline answers", pick["pipeline_answers"].mean().round(3), "| classifier answers", pick["clf_answers"].mean().round(3))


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
folder = new_report_folder(cfg.reports_dir, "usable_test")
(folder / "test.zip").write_bytes(buf.getvalue())
pick.to_parquet(folder / "items.parquet")
print(len(pick), "crops |", round(len(buf.getvalue()) / 1e6, 2), "MB |", folder)
