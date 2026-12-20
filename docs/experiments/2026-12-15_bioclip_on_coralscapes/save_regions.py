# Colab cell (CPU or GPU), in a runtime where CoralscapesV2's data/ is already in /content
# (downloads only the files that are missing). Needs `cfg` and DATA_ROOT (notebook settings).
#
# A reusable copy of CoralscapesV2's living-coral regions on Drive, so the 6.75 GB of frames is
# never needed again: <DATA_ROOT>/external_data/coralscapes_v2/
#   regions_<split>.parquet  one row per region: ids, class, bbox in the frame, the stored window
#                            (JPEG, long side <= 640, 15% margin) and its mask (PNG) -
#                            coralid.coralscapes.region_window / decode_window
#   id2label.json            CoralscapesV2's class names
#   README.txt               what this is, licence, how it was made
# Never overwrites: stops if the folder already holds a regions file.
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

from coralid.coralscapes import REPO_ID, decode_window, region_window

LOCAL = "/content/coralscapes_v2"
out = Path(DATA_ROOT) / "external_data" / "coralscapes_v2"
if out.exists() and any(out.glob("regions_*.parquet")):
    raise FileExistsError(f"{out} already holds regions files; refusing to overwrite")
out.mkdir(parents=True, exist_ok=True)

comp = pd.read_parquet(cfg.reports_dir / "coralscapes_v2_crops_2026-12-14" / "components.parquet")
comp = comp.reset_index(drop=True)
comp["region_id"] = comp.index
paths = {f: hf_hub_download(REPO_ID, f, repo_type="dataset", local_dir=LOCAL) for f in sorted(comp["file"].unique())}

rows = []
for f, g in comp.groupby("file"):
    col = pq.read_table(paths[f], columns=["image"]).column("image")
    for r, gr in g.groupby("row"):
        cell = col[int(r)].as_py()
        frame = np.array(Image.open(io.BytesIO(cell["bytes"] if isinstance(cell, dict) else cell)).convert("RGB"))
        for _, c in gr.iterrows():
            w = region_window(frame, json.loads(c["rle"]), c["bbox"])
            rows.append({
                "region_id": int(c["region_id"]), "split": c["split"], "file": f, "row": int(r),
                "frame_shape": list(frame.shape[:2]), "class_id": int(c["class_id"]),
                "class_name": c["class_name"], "area": int(c["area"]), "bbox": list(c["bbox"]), **w,
            })
    print(f, "done,", len(rows), "regions")
store = pd.DataFrame(rows)

# check before writing: every region decodes and its mask covers about the right area
bad = 0
for _, s in store.iterrows():
    img, m = decode_window(s["jpeg"], s["mask_png"])
    if img.shape[:2] != m.shape or abs(m.sum() - s["area"] * s["scale"] ** 2) > 0.05 * s["area"] * s["scale"] ** 2 + 50:
        bad += 1
print("regions:", len(store), "| failed the decode / area check:", bad)
if bad:
    raise RuntimeError(f"{bad} regions failed the check; nothing written")

for split, g in store.groupby("split"):
    g.to_parquet(out / f"regions_{split}.parquet", index=False)
shutil.copy(hf_hub_download(REPO_ID, "id2label.json", repo_type="dataset", local_dir=LOCAL), out / "id2label.json")
(out / "README.txt").write_text(
    "CoralscapesV2 (Hugging Face josauder/coralscapesV2, Apache-2.0): its living-coral regions only.\n"
    "One row per connected region of a living coral class at least the pipeline's area floor\n"
    "(25,000 px in the 2560 frame). Made 2026-12-15 by\n"
    "docs/experiments/2026-12-15_bioclip_on_coralscapes/save_regions.py (repo CoralsINPA/RedSeaCoralIdentifier)\n"
    "from <reports>/coralscapes_v2_crops_2026-12-14/components.parquet.\n"
    "Columns: region_id, split, file, row, frame_shape, class_id, class_name, area, bbox (x, y, w, h in the frame),\n"
    "window (x0, y0, x1, y1 in the frame), scale (stored / frame px), bbox_window, jpeg, mask_png.\n"
    "Read with coralid.coralscapes.decode_window(jpeg, mask_png); cut crops with coralid.crops on the window.\n",
    encoding="utf-8",
)
sizes = {p.name: round(p.stat().st_size / 1e6, 1) for p in sorted(out.iterdir())}
print("written:", sizes, "MB | total", round(sum(sizes.values()), 1), "MB |", out)
