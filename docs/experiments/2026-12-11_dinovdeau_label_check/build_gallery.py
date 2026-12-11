# Recovered verbatim from the Colab scratch cell that built the review gallery (2026-12-11,
# arielle222, T4, branch feat/dinovdeau-head at 9d43b1b). Not a standalone script: it ran after
# the round-4 scratch cell (../2026-12-11_dinovdeau_head/round4_scratch.py), which defines
#   cfg     the run config (coralid.jobs / bootstrap cell),
#   clf     DinoVdeauClassifier(),
#   sample  score_crops(...) on 150 substrate (cluster 8), 65 giant clam (cluster 14) and
#           150 other-cluster crops, three crop variants, merged with group / cluster,
#   es      score_crops(...) on the 77 expert-set rows, with status (in_set / out_of_set /
#           unidentifiable) and expert_raw (Assaf's label) columns.
# Output: <run>/reports/dinovdeau_gallery_2026-12-11/gallery.zip (103 crops, 206 JPEGs and
# items.json; the items.json is committed here as items_103.json).
# scratch (not saved): gallery for a visual check of DinoVdeau's labels
import io, json, zipfile
import cv2, numpy as np, pandas as pd
from coralid.crops import bbox_crop, masked_square_crop
from coralid.explore.head import noncoral_margin
from coralid.images import load_in_mask_frame
from coralid.masks import json_name_for, load_mask_json
from coralid.reports import new_report_folder

V = "masked_square"  # the crop format that did best on the expert set
s = sample[sample.variant == V].copy(); s["margin"] = noncoral_margin(s[clf.labels])
e = es[es.variant == V].copy()
pick = pd.concat([
    s[s.group == "coral clusters"].nlargest(20, "margin").assign(why="coral cluster, head says non-coral"),
    s[s.group == "substrate"].nsmallest(20, "margin").assign(why="substrate cluster, head says coral"),
    s[s.group == "substrate"].nlargest(12, "margin").assign(why="substrate cluster, head agrees"),
    s[s.group == "coral clusters"].nsmallest(12, "margin").assign(why="coral cluster, head agrees"),
    s[s.group == "giant clams"].sample(8, random_state=0).assign(why="giant clam cluster"),
    e[e.status == "in_set"].nlargest(10, "margin").assign(why="expert hard coral, most non-coral by head"),
    e[e.status.isin(["out_of_set", "unidentifiable"])].assign(why="expert soft coral / unidentifiable"),
]).drop_duplicates("uid")
def top(r, k=4):
    t = r[clf.labels].astype(float).sort_values(ascending=False).head(k)
    return [[n, round(float(v), 2)] for n, v in t.items()]
def jpg(a, side=240):
    h, w = a.shape[:2]; f = side / max(h, w)
    a = cv2.resize(a, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
buf = io.BytesIO(); items = []
with zipfile.ZipFile(buf, "w") as z:
    for name, g in pick.assign(img=pick.uid.str.rsplit("#", n=1).str[0]).groupby("img"):
        mf = load_mask_json(cfg.json_dir / json_name_for(name)); im = load_in_mask_frame(cfg.images_dir / name, *mf.frame); by = mf.by_id()
        for _, r in g.iterrows():
            a = by[int(r.uid.rsplit("#", 1)[1])]; k = r.uid.replace("#", "_").replace(".", "_")
            z.writestr(f"{k}_m.jpg", jpg(masked_square_crop(im, a["bbox"], a["segmentation"])))
            z.writestr(f"{k}_c.jpg", jpg(bbox_crop(im, a["bbox"], 0.4)))
            items.append({"uid": r.uid, "key": k, "why": r.why, "margin": round(float(r.margin), 3), "top": top(r),
                          "expert": None if pd.isna(r.get("expert_raw")) else str(r.get("expert_raw"))})
    z.writestr("items.json", json.dumps(items))
folder = new_report_folder(cfg.reports_dir, "dinovdeau_gallery")
(folder / "gallery.zip").write_bytes(buf.getvalue())
print(len(items), "crops |", round(len(buf.getvalue()) / 1e6, 2), "MB |", folder)
print(pick.why.value_counts().to_string())
