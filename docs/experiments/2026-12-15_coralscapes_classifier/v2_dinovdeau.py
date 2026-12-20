# Colab cell (T4), after setup and config. Needs `cfg`, DATA_ROOT. Step 0 of the design:
# DinoVdeau-large features of the 10,543 stored CoralscapesV2 regions, colour-matched toward our
# photos with the SAME shift as on 2026-12-15 (statistics from that run's log), cut with the SAME
# crop as ours (crops.masked_square_crop). Raw features (not normalized), as ours. Never overwrites.
import time

import numpy as np
import pandas as pd
from PIL import Image

from coralid.coralscapes import decode_window, match_colour
from coralid.crops import masked_square_crop
from coralid.explore.dino import load_dino_encoder
from coralid.masks import encode_mask

SRC = np.array([[93.4, 126.2, 107.7], [50.7, 48.4, 46.5]])  # CoralscapesV2, log of 2026-12-15
TGT = np.array([[134.7, 133.9, 110.6], [55.5, 52.1, 48.2]])  # ours, same log
out = cfg.reports_dir / "coralscapes_classifier_2026-12-15" / "dinovdeau_features_matched.npz"
if out.exists():
    raise FileExistsError(f"{out} exists; refusing to overwrite")

enc = load_dino_encoder("dinovdeau-l")
print("device:", enc.device)

# Parity check: our own crops through this code path must match the stored features of 2026-10-14.
from coralid.explore.embed import load_features  # noqa: E402
from coralid.images import load_in_mask_frame  # noqa: E402
from coralid.masks import json_name_for, load_mask_json  # noqa: E402

ours = load_features(cfg, "dinovdeau-l")
for uid in list(ours.uids)[:3]:
    name, cid = uid.rsplit("#", 1)
    mf = load_mask_json(cfg.json_dir / json_name_for(name))
    im = load_in_mask_frame(cfg.images_dir / name, mf.width, mf.height)
    an = mf.by_id()[int(cid)]
    x = enc.encode_images([enc.preprocess(Image.fromarray(masked_square_crop(im, an["bbox"], an["segmentation"])))])[0]
    ref = ours.features[list(ours.uids).index(uid)]
    cos = float(x @ ref / (np.linalg.norm(x) * np.linalg.norm(ref)))
    print(f"parity {uid}: cosine with the stored feature {cos:.4f}")
    assert cos > 0.99, "this code path does not reproduce our stored DinoVdeau features"

root = f"{DATA_ROOT}/external_data/coralscapes_v2"
regions = pd.concat([pd.read_parquet(f"{root}/regions_{s}.parquet", columns=["region_id", "jpeg", "mask_png"])
                     for s in ("train", "validation", "test")]).sort_values("region_id").reset_index(drop=True)
print(len(regions), "regions")
ids, feats, batch, t0 = [], [], [], time.perf_counter()


def flush():
    if batch:
        feats.append(enc.encode_images([b for _, b in batch]))
        ids.extend(i for i, _ in batch)
        batch.clear()


for n, r in enumerate(regions.itertuples(index=False), 1):
    img, m = decode_window(r.jpeg, r.mask_png)
    ys, xs = np.nonzero(m)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
    crop = masked_square_crop(match_colour(img, SRC, TGT), bbox, encode_mask(m.astype(np.uint8)))
    batch.append((int(r.region_id), enc.preprocess(Image.fromarray(crop))))
    if len(batch) == enc.batch_size:
        flush()
    if n % 1000 == 0:
        print(f"{n} regions, {time.perf_counter() - t0:.0f} s")
flush()
X = np.vstack(feats).astype(np.float32)
np.savez(out, region=np.array(ids), X=X)
print(f"saved {X.shape} to {out} in {time.perf_counter() - t0:.0f} s")
