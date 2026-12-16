# Colab cell (CPU), after c_on_ours.py ran (needs C_on_ours_answers.parquet). Needs `cfg`, DATA_ROOT.
# Step R2 sample, drawn before anyone looks at the crops (design README, step 2 / R2):
# - up to 100 crops whose answer the hint changed, at most 25 per new answer, one per photo,
#   seed 20261215, drawn round-robin across new answers (one per answer per round) until 100;
# - photos excluded: every photo in an earlier labelling sample (<reports>/*/items.parquet),
#   Assaf's photos, and exclude_from_R2.csv (the 24 we looked at);
# - 20 calibration pairs from CoralscapesV2 TEST-site regions whose true answer is one of the two;
# - reference crops: 6 per answer; our crops BioCLIP names with p >= 0.95 where at least 6 exist
#   (so references do not show which model proposed what), else CoralscapesV2 train-site regions.
# Writes r2_items.pkl (what the page shows) and r2_key.csv (which option is which; never shown).
import base64
import io

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from coralid.baseline import load_baseline
from coralid.coralscapes import class_rule, decode_window, match_colour
from coralid.crops import masked_square_crop
from coralid.evaluation import load_expert_set
from coralid.genera import load_genera
from coralid.images import load_in_mask_frame
from coralid.masks import json_name_for, load_mask_json
from coralid.noncoral import NOT_CORAL

SEED, N_MAX, PER_ANSWER, N_CAL, N_REF = 20261215, 100, 25, 20, 6
NOT_CORAL_TEXT = "Not a hard coral (e.g. soft coral)"
SRC = np.array([[93.4, 126.2, 107.7], [50.7, 48.4, 46.5]])
TGT = np.array([[134.7, 133.9, 110.6], [55.5, 52.1, 48.2]])
folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
if (folder / "r2_items.pkl").exists():
    raise FileExistsError("r2_items.pkl exists: the R2 sample is drawn once")
rng = np.random.default_rng(SEED)
g = load_genera()
GENERA = [x for x in g.genera("hard20") if x not in dict(g.merges)]
ans = pd.read_parquet(folder / "C_on_ours_answers.parquet")

# --- exclusions ---------------------------------------------------------------------------------
excl = set()
for f in cfg.reports_dir.glob("*/items.parquet"):
    d = pd.read_parquet(f)
    if "image_name" in d:
        excl |= set(d["image_name"].astype(str))
        print(f"exclude photos of {f.parent.name}: {d['image_name'].nunique()}")
excl |= set(load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv")["image_name"].astype(str))
excl |= set(pd.read_csv(folder / "exclude_from_R2.csv")["image_name"].astype(str))
print("photos excluded in all:", len(excl))

# --- the sample (round-robin across new answers) ------------------------------------------------
pool = ans[(ans["answer_source"] == "coralscapes") & ~ans["image_name"].isin(excl)].copy()
pool = pool.iloc[rng.permutation(len(pool))]
queues = {a: list(gr.index) for a, gr in pool.groupby("group_or_genus", sort=True)}
print("pool of changed crops by new answer:", {a: len(q) for a, q in queues.items()})
picked, photos, taken = [], set(), {a: 0 for a in queues}
while len(picked) < N_MAX and any(queues.values()):
    for a in sorted(queues):
        q = queues[a]
        while q and ans.loc[q[0], "image_name"] in photos:
            q.pop(0)
        if q and taken[a] < PER_ANSWER and len(picked) < N_MAX:
            i = q.pop(0)
            picked.append(i)
            photos.add(ans.loc[i, "image_name"])
            taken[a] += 1
        elif taken[a] >= PER_ANSWER:
            q.clear()
sample = ans.loc[picked]
print("sample by new answer:", sample["group_or_genus"].value_counts().to_dict())


# --- images ---------------------------------------------------------------------------------------
def jpg(a, side):
    h, w = a.shape[:2]
    f = side / max(h, w)
    a = cv2.resize(a, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def outlined(img, m):
    o = img.copy()
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cnts, -1, (255, 0, 0), max(2, img.shape[1] // 150))
    return o


def ours(rows, side=300, context=True):
    out = {}
    for name, gr in rows.groupby("image_name"):
        mf = load_mask_json(cfg.json_dir / json_name_for(name))
        im = load_in_mask_frame(cfg.images_dir / name, mf.width, mf.height)
        by = mf.by_id()
        for i, r in gr.iterrows():
            an = by[int(r["coral_id"])]
            crop = masked_square_crop(im, an["bbox"], an["segmentation"])
            item = {"crop": jpg(crop, side)}
            if context:
                from coralid.masks import decode_segmentation
                m = decode_segmentation(an["segmentation"], *im.shape[:2])
                x, y, w, h = [int(v) for v in an["bbox"]]
                pad = int(0.6 * max(w, h))
                item["context"] = jpg(outlined(im, m)[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad], side)
            out[i] = item
    return out


store = pd.concat([pd.read_parquet(f"{DATA_ROOT}/external_data/coralscapes_v2/regions_{s}.parquet",
                                   columns=["region_id", "split", "class_name", "jpeg", "mask_png"])
                   for s in ("train", "validation", "test")]).set_index("region_id")


def v2(rid, side=300, context=True):
    s = store.loc[rid]
    img, m = decode_window(s["jpeg"], s["mask_png"])
    img = match_colour(img, SRC, TGT)
    ys, xs = np.nonzero(m)
    from coralid.masks import encode_mask
    crop = masked_square_crop(img, [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)],
                              encode_mask(m.astype(np.uint8)))
    item = {"crop": jpg(crop, side)}
    if context:
        item["context"] = jpg(outlined(img, m), side)
    return item


items = []
imgs = ours(sample)
for i, r in sample.iterrows():
    items.append({"kind": "crop", "ref": f"{r['image_name']}#{int(r['coral_id'])}", "a": r["bioclip"], "b": r["group_or_genus"], **imgs[i]})

# --- calibration pairs (CoralscapesV2 test sites) -----------------------------------------------
preds = pd.read_parquet(cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15" / "predictions_matched.parquet").set_index("coral_id")
cal_classes = {"porites alive": "Porites", "pocillopora alive": "Pocillopora", "millepora": "Millepora",
               "galaxea alive": "Galaxea", "soft": NOT_CORAL}
test = store[store["split"] == "test"].copy()
test["key"] = test["class_name"].map(lambda c: "soft" if (class_rule(c) and class_rule(c).kind == "soft") else c)
per = {k: list(rng.permutation(test.index[test["key"] == k])) for k in cal_classes}
cal, k_i = [], 0
keys = list(cal_classes)
while len(cal) < N_CAL:
    k = keys[k_i % len(keys)]
    k_i += 1
    if per[k]:
        cal.append((per[k].pop(0), cal_classes[k]))
others = ["Porites", "Pocillopora", "Millepora", "Galaxea"]
for rid, truth in cal:
    bio = preds.loc[rid, "group_or_genus"] if rid in preds.index else None
    other = bio if (bio in GENERA and bio != truth) else str(rng.choice([o for o in others if o != truth]))
    items.append({"kind": "calibration", "ref": f"cs#{rid}", "a": other, "b": truth, "truth": truth, **v2(rid)})

# --- references per answer ------------------------------------------------------------------------
names = sorted({x for it in items for x in (it["a"], it["b"])})
base = load_baseline(cfg).predictions
used = set(sample["image_name"])
refs = {}
v2_class = {"Porites": "porites alive", "Pocillopora": "pocillopora alive", "Millepora": "millepora",
            "Galaxea": "galaxea alive", "Acanthastrea": "lobophylliidae alive", "Lobophyllia": "lobophylliidae alive"}
for nm in names:
    if nm == NOT_CORAL:
        cand = store[(store["split"] == "train") & store["class_name"].map(lambda c: bool(class_rule(c)) and class_rule(c).kind == "soft")].index
        refs[nm] = [v2(r, 150, False)["crop"] for r in rng.choice(cand, N_REF, replace=False)]
        continue
    ok = base[(base["predicted_genus"] == nm) & (base[nm] >= 0.95) & ~base["image_name"].isin(excl | used)]
    ok = ok.drop_duplicates("image_name")
    if len(ok) >= N_REF:
        pick = ok.iloc[rng.choice(len(ok), N_REF, replace=False)]
        refs[nm] = [v["crop"] for v in ours(pick, 150, False).values()]
    elif nm in v2_class:
        cand = store[(store["split"] == "train") & (store["class_name"] == v2_class[nm])].index
        refs[nm] = [v2(r, 150, False)["crop"] for r in rng.choice(cand, N_REF, replace=False)]
    else:
        refs[nm] = [v["crop"] for v in ours(ok, 150, False).values()]
    print(f"references {nm}: {len(refs[nm])}")

# --- shuffle order and sides; write the page data and the hidden key -----------------------------
order = rng.permutation(len(items))
page, key = [], []
for n, j in enumerate(order):
    it = items[j]
    flip = bool(rng.integers(2))
    opt = [it["b"], it["a"]] if flip else [it["a"], it["b"]]
    page.append({"id": n, "crop": it["crop"], "context": it["context"], "options": opt})
    key.append({"id": n, "kind": it["kind"], "ref": it["ref"], "bioclip_or_other": it["a"],
                "hint_or_truth": it["b"], "option1": opt[0], "option2": opt[1]})
pd.to_pickle({"items": page, "refs": refs, "not_coral_text": NOT_CORAL_TEXT}, folder / "r2_items.pkl")
pd.DataFrame(key).to_csv(folder / "r2_key.csv", index=False)
print(f"R2: {len(page)} pairs ({len(sample)} of our crops + {len(cal)} calibration); folder: {folder}")
