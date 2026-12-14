# Colab cell (CPU), run after the bootstrap and config cells of notebooks/02_zero_shot.ipynb
# (BRANCH = "feat/blur-flag"). Needs `cfg`. Looks at Assaf's expert set; trains and tunes nothing.
#
# The wrong genus answers of the adopted output (finalized baseline + the gatekeeper) on the 51
# in-set landscape rows of assaf_expert_test_set.csv, and for each: the expert's genus, the answer,
# the runner-up (after the Favia merge), whether the look-alike group would have been right, the
# gatekeeper's P(usable), the blur measure, CoralSCOP's mask scores, and two pictures (the masked
# crop the models see; the surroundings with the mask outlined).
# Output (a new folder): <reports>/expert_errors_<date>/ errors.csv, sheet.jpg, crops.zip.
import io
import zipfile

import cv2
import numpy as np
import pandas as pd

from coralid.baseline import load_baseline
from coralid.crops import bbox_crop, masked_square_crop
from coralid.evaluation import evaluate, load_expert_set
from coralid.focus import full_focus_table
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.images import load_in_mask_frame
from coralid.masks import decode_segmentation, json_name_for, load_mask_json
from coralid.noncoral import _uids
from coralid.orientation import add_orientation
from coralid.postprocess import finalize, genus_columns
from coralid.reports import new_report_folder

g = load_genera()
member_of = {m: grp for grp, ms in g.groups.items() for m in ms}
fin = finalize(load_baseline(cfg).predictions)
out = route_gatekeeper(fin, full_usable_table(cfg))
out["uid"] = _uids(out).to_numpy()
probs = out[[c for c in genus_columns(fin) if c in g.genera("hard20")]]  # probabilities only
top3 = np.argsort(-probs.to_numpy(), axis=1)[:, :3]
names = np.array(probs.columns)
out["second"], out["third"] = names[top3[:, 1]], names[top3[:, 2]]
pv = probs.to_numpy()
out["p_second"] = pv[np.arange(len(pv)), top3[:, 1]]

expert = load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv")
expert = add_orientation(expert, pd.read_parquet(cfg.manifest_path))
land = expert[expert["orientation"] == "landscape"]
j = evaluate(out, land, "hard20").joined
j = j[j["status"] == "in_set"].copy()
ans = j["group_or_genus"]
exact = ans == j["expert_genus"]
group_ok = ans.map(member_of).notna() & (ans.map(member_of) == j["expert_genus"].map(member_of))
group_ok |= ans == j["expert_genus"].map(member_of)
set_aside = ans.isin(["not_coral", "unidentifiable"])
print(f"in-set landscape rows {len(j)}: exact {int(exact.sum())}, set aside {int(set_aside.sum())}, "
      f"wrong {int((~exact & ~set_aside).sum())}")

w = j[~exact & ~set_aside].copy()
w["uid"] = _uids(w).to_numpy()
extra = out.set_index("uid")
for c in ("confidence", "second", "third", "p_second", "p_not_usable"):
    w[c] = w["uid"].map(extra[c])
w["p_true"] = [extra.loc[u, t] if t in extra.columns else np.nan for u, t in zip(w["uid"], w["expert_genus"])]
w["rank_true"] = [int((extra.loc[u, list(probs.columns)] > extra.loc[u, t]).sum()) + 1
                  if t in probs.columns else -1 for u, t in zip(w["uid"], w["expert_genus"])]
w["group_of_answer"] = w["group_or_genus"].map(member_of)
w["group_of_expert"] = w["expert_genus"].map(member_of)
w["same_group"] = w["group_of_answer"].notna() & (w["group_of_answer"] == w["group_of_expert"])
focus = full_focus_table(cfg)
if focus is not None:
    w["lap_norm_224"] = w["uid"].map(focus.drop_duplicates("uid").set_index("uid")["lap_norm_224"])
man = pd.read_parquet(cfg.manifest_path)
man["uid"] = _uids(man).to_numpy()
for c in ("predicted_iou", "stability_score", "area"):
    if c in man.columns:
        w[c] = w["uid"].map(man.drop_duplicates("uid").set_index("uid")[c])
w = w.sort_values(["group_of_expert", "expert_genus", "uid"], na_position="last").reset_index(drop=True)


def fit(a, side):
    h, wd = a.shape[:2]
    f = side / max(h, wd)
    a = cv2.resize(a, (max(1, int(wd * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    canvas = np.full((side, side, 3), 255, np.uint8)
    y, x = (side - a.shape[0]) // 2, (side - a.shape[1]) // 2
    canvas[y : y + a.shape[0], x : x + a.shape[1]] = a
    return canvas


def jpg(a, q=85):
    return cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


SIDE, rows, buf = 360, [], io.BytesIO()
with zipfile.ZipFile(buf, "w") as z:
    for i, r in w.iterrows():
        mf = load_mask_json(cfg.json_dir / json_name_for(r["image_name"]))
        im = load_in_mask_frame(cfg.images_dir / r["image_name"], mf.width, mf.height)
        a = {int(x["id"]): x for x in mf.annotations}[int(r["coral_id"])]
        m = masked_square_crop(im, a["bbox"], a["segmentation"])
        mask = decode_segmentation(a["segmentation"], *im.shape[:2]).astype(np.uint8)
        outlined = im.copy()
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(outlined, cnts, -1, (255, 255, 0), 6)
        c = bbox_crop(outlined, a["bbox"], 1.0)
        key = f"{i + 1:02d}_{r['uid'].replace('#', '_').replace('.', '_')}"
        z.writestr(f"{key}_masked.jpg", jpg(fit(m, 480)))
        z.writestr(f"{key}_context.jpg", jpg(fit(c, 480)))
        label = np.full((SIDE, SIDE, 3), 255, np.uint8)
        lines = [f"{i + 1}. {r['uid']}", f"expert: {r['expert_genus']}",
                 f"answer: {r['group_or_genus']} {r['confidence']:.2f}",
                 f"2nd: {r['second']} {r['p_second']:.2f}", f"3rd: {r['third']}",
                 f"true genus rank {r['rank_true']} (p {r['p_true']:.3f})",
                 f"same group: {'yes, ' + str(r['group_of_answer']) if r['same_group'] else 'no'}",
                 f"P(not usable) {r['p_not_usable']:.2f}"]
        if "lap_norm_224" in w.columns:
            lines.append(f"blur measure {r['lap_norm_224']:.3f}")
        for k, t in enumerate(lines):
            cv2.putText(label, t, (8, 30 + 38 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
        rows.append(np.hstack([fit(m, SIDE), fit(c, SIDE), label]))
        z.writestr(f"{key}_row.jpg", jpg(rows[-1], 80))
    sheet = np.vstack(rows)
    z.writestr("sheet.jpg", jpg(sheet, 80))
    cols = ["uid", "image_name", "coral_id", "expert_genus", "group_or_genus", "predicted_genus", "confidence",
            "second", "p_second", "third", "p_true", "rank_true", "group_of_answer", "group_of_expert",
            "same_group", "p_not_usable"] + [c for c in ("lap_norm_224", "predicted_iou", "stability_score", "area")
                                             if c in w.columns]
    z.writestr("errors.csv", w[cols].to_csv(index=False))
folder = new_report_folder(cfg.reports_dir, "expert_errors")
(folder / "crops.zip").write_bytes(buf.getvalue())
(folder / "sheet.jpg").write_bytes(jpg(sheet, 80))
w[cols].to_csv(folder / "errors.csv", index=False)
print(w[cols].to_string())
print(len(w), "wrong rows |", round(len(buf.getvalue()) / 1e6, 2), "MB |", folder)
try:  # Colab: also download the zip to this computer
    from google.colab import files

    files.download(str(folder / "crops.zip"))
except ImportError:
    pass
