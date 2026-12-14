# Colab cell (CPU is enough), run after the bootstrap and config cells of
# notebooks/02_zero_shot.ipynb with BRANCH = "feat/dinovdeau-head". Needs `cfg`.
# Computes coralid.focus measures for every kept crop of the manifest, in parts of 100 photos
# (resumable: a part that exists is skipped, none is overwritten), then joins the parts.
# Output: <run>/reports/focus_measures_2026-12-11/focus.parquet (+ parts/).
import time

import pandas as pd

from coralid.focus import focus_table
from coralid.manifest import read_manifest

man = read_manifest(cfg.manifest_path)
kept = man[man["keep"]]
uids = set(kept["uid"])
photos = sorted(kept["image_name"].unique())
out = cfg.reports_dir / "focus_measures_2026-12-11"
(out / "parts").mkdir(parents=True, exist_ok=True)
t0 = time.time()
for i in range(0, len(photos), 100):
    part = out / "parts" / f"part_{i // 100:03d}.parquet"
    if part.exists():
        continue
    focus_table(cfg, photos[i : i + 100], uids).to_parquet(part)
    print(f"{min(i + 100, len(photos))}/{len(photos)} photos, {time.time() - t0:.0f} s", flush=True)
f = pd.concat([pd.read_parquet(p) for p in sorted((out / "parts").glob("part_*.parquet"))])
f = f.merge(kept[["uid", "sharpness"]], on="uid", how="left")
if not (out / "focus.parquet").exists():
    f.to_parquet(out / "focus.parquet")
print(len(f), "crops of", len(uids), "|", out)
print(f.describe().T[["50%"]].round(2).to_string())
