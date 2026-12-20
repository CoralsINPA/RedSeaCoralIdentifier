# Colab cell (CPU), step 1 of option 1 (README.md). Run after the bootstrap and config cells of
# notebooks/02_zero_shot.ipynb (BRANCH = "feat/classification"). Needs `cfg`. Trains nothing.
#
# 1. Downloads CoralscapesV2's labelled frames (data/, 6.75 GB) into /content (not Drive).
# 2. One record per connected region of a used (living coral) class, at least the pipeline's area
#    filter: <reports>/coralscapes_v2_crops_<date>/components.parquet (+ counts by class and split).
# 3. Picture sheets for a look by eye: 20 random regions per used class, cut like our crops
#    (masked, 5% padding), and 20 of our own answered crops per genus the mapping can give.
import io
import json

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image

from coralid.baseline import load_baseline
from coralid.coralscapes import GENUS_CLASSES, REPO_ID, colony_components, used_classes
from coralid.crops import masked_crop
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.images import load_in_mask_frame
from coralid.masks import json_name_for, load_mask_json
from coralid.reports import new_report_folder

SEED, PER_CLASS, LOCAL = 20261214, 20, "/content/coralscapes_v2"
rng = np.random.default_rng(SEED)

# --- 1. download -------------------------------------------------------------------------------
files = sorted(f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.startswith("data/"))
print(len(files), "parquet files:", files)
paths = {f: hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=LOCAL) for f in files}
raw = json.load(open(hf_hub_download(REPO_ID, "id2label.json", repo_type="dataset", local_dir=LOCAL)))
id2label = {int(k): (v["name"] if isinstance(v, dict) else v) for k, v in raw.items()}
rgb2id = {}
for k, v in raw.items():  # only needed if labels come as RGB pictures
    if isinstance(v, dict):
        rgb = v.get("rgb") or v.get("color")
        if isinstance(rgb, (list, tuple)) and len(rgb) == 3:
            rgb2id[tuple(int(c) for c in rgb)] = int(k)
classes = used_classes(id2label)
print(len(id2label), "classes;", len(classes), "used:", sorted(classes.values()))


def decode(cell):
    data = cell["bytes"] if isinstance(cell, dict) else cell
    return np.array(Image.open(io.BytesIO(data)))


def as_ids(label):
    if label.ndim == 2:
        return label
    flat = label[..., :3].reshape(-1, 3)
    out = np.zeros(len(flat), dtype=np.int32)
    for rgb, i in rgb2id.items():
        out[(flat == rgb).all(axis=1)] = i
    return out.reshape(label.shape[:2])


# --- 2. regions --------------------------------------------------------------------------------
records, first = [], True
for f, path in paths.items():
    split = f.split("/")[-1].split("-")[0]
    table = pq.read_table(path, columns=["label"])
    for row, cell in enumerate(table.column("label").to_pylist()):
        label = decode(cell)
        if first:
            print("label dtype", label.dtype, "shape", label.shape, "ids", np.unique(label)[:20])
            first = False
        for c in colony_components(as_ids(label), classes):
            records.append({"split": split, "file": f, "row": row, "frame_shape": list(label.shape[:2]), **c})
    print(f, split, len(table), "frames, regions so far", len(records))
comp = pd.DataFrame(records)
comp["rle"] = comp["rle"].map(json.dumps)
folder = new_report_folder(cfg.reports_dir, "coralscapes_v2_crops")
comp.to_parquet(folder / "components.parquet")
counts = comp.pivot_table(index="class_name", columns="split", values="area", aggfunc="size", fill_value=0)
counts.to_csv(folder / "counts.csv")
print(counts.to_string())

# --- 3. picture sheets -------------------------------------------------------------------------
TILE = 200


def tile(a, text):
    t = np.full((TILE + 22, TILE, 3), 255, np.uint8)
    if a is not None:
        h, w = a.shape[:2]
        s = TILE / max(h, w)
        a = cv2.resize(a, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        t[: a.shape[0], : a.shape[1]] = a
    cv2.putText(t, text[:30], (3, TILE + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def grid(tiles, title, cols=10):
    tiles += [tile(None, "")] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    head = np.full((34, rows[0].shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    return np.vstack([head, *rows])


def save(img, name):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
    (folder / name).write_bytes(buf.tobytes())


picks = pd.concat(g.sample(min(PER_CLASS, len(g)), random_state=SEED) for _, g in comp.groupby("class_name"))
images = {}
for f, g in picks.groupby("file"):
    col = pq.read_table(paths[f], columns=["image"]).column("image")
    for row in sorted(set(g["row"])):
        images[(f, row)] = decode(col[row].as_py())[..., :3]
sheets = []
for name, g in picks.groupby("class_name"):
    tiles = []
    for _, r in g.iterrows():
        im = images[(r["file"], r["row"])]
        if im.shape[:2] != tuple(r["frame_shape"]):
            im = cv2.resize(im, tuple(r["frame_shape"][::-1]))
        tiles.append(tile(masked_crop(im, r["bbox"], json.loads(r["rle"]), min_visible=0), r["split"]))
    sheets.append(grid(tiles, f"CoralscapesV2: {name} ({len(comp[comp.class_name == name])} regions)"))
    save(sheets[-1], f"cs_{name.replace(' ', '_').replace('/', '-')}.jpg")
del images

# our crops: the adopted output (finalize + gatekeeper), 20 random answered crops per genus
from coralid.postprocess import finalize  # noqa: E402

ours = route_gatekeeper(finalize(load_baseline(cfg).predictions), full_usable_table(cfg))
for genus in sorted({g for gs in GENUS_CLASSES.values() for g in gs}):
    g = ours[ours["group_or_genus"] == genus]
    if g.empty:
        print("no answered crop of", genus)
        continue
    g = g.sample(min(PER_CLASS, len(g)), random_state=SEED)
    tiles = []
    for name, rows in g.groupby("image_name"):
        mf = load_mask_json(cfg.json_dir / json_name_for(name))
        im = load_in_mask_frame(cfg.images_dir / name, mf.width, mf.height)
        by = {int(a["id"]): a for a in mf.annotations}
        for _, r in rows.iterrows():
            a = by[int(r["coral_id"])]
            tiles.append(tile(masked_crop(im, a["bbox"], a["segmentation"], min_visible=0), f"{r['confidence']:.2f}"))
    n = int((ours["group_or_genus"] == genus).sum())
    sheets.append(grid(tiles, f"OURS, BioCLIP answers {genus} ({n} crops)"))
    save(sheets[-1], f"ours_{genus}.jpg")
print("sheets saved:", len(sheets), "|", folder)
