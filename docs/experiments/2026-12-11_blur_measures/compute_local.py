# Off-Colab scratch (2026-12-11): coralid.focus measures for the kept crops of a list of photos.
# Usage: python compute_local.py DATA NAMES_FILE OUT.parquet
#   DATA holds manifest.parquet, photos/<image_name> and json/<stem>.json, copied from Drive
#   (<run>/manifest/, the photo folder and the mask JSON folder). NAMES_FILE: one image_name per
#   line. Same measures as compute_focus.py (the Colab cell), plus photo_lap per crop.
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from coralid.focus import crop_focus, photo_focus
from coralid.images import load_in_mask_frame
from coralid.masks import load_mask_json

D = Path(sys.argv[1])
man = pd.read_parquet(D / "manifest.parquet")
KEPT = set(man.loc[man["keep"], "uid"])


def one(name: str) -> list[dict]:
    mf = load_mask_json(D / "json" / (Path(name).stem + ".json"))
    img = load_in_mask_frame(D / "photos" / name, *mf.frame)
    p = photo_focus(img)
    rows = []
    for cid, ann in mf.by_id().items():
        uid = f"{name}#{cid}"
        if uid in KEPT:
            rows.append({"uid": uid, **crop_focus(img, ann["bbox"], ann["segmentation"]), "photo_lap": p})
    return rows


if __name__ == "__main__":
    names = Path(sys.argv[2]).read_text().split()
    with ProcessPoolExecutor(4) as ex:
        rows = [r for rs in ex.map(one, names) for r in rs]
    cols = ["uid", "sharpness", "area", "bbox_w", "bbox_h", "frame_w", "frame_h"]
    f = pd.DataFrame(rows).merge(man[cols], on="uid", how="left")
    f.to_parquet(sys.argv[3])
    print(len(f), "crops from", len(names), "photos ->", sys.argv[3])
