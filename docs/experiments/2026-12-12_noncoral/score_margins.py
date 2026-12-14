# Colab cell (GPU, e.g. a T4), run after the bootstrap and config cells of
# notebooks/02_zero_shot.ipynb with BRANCH = "feat/blur-flag" and EXTRAS = "dino". Needs `cfg`.
# Scores every kept crop of the manifest with DinoVdeau's own head on the masked square crop
# (the same call as the coral audit's build_audit.py) and keeps the non-coral margin, in parts of
# 50 photos (resumable: a part that exists is skipped, none is overwritten), then joins the parts.
# Output: <run>/reports/dinovdeau_margins_2026-12-12/margins.parquet (+ parts/), the table that
# coralid.noncoral.full_margin_table reads.
import time

import pandas as pd

from coralid.explore.dino import DinoVdeauClassifier
from coralid.explore.head import noncoral_margin, score_crops
from coralid.manifest import read_manifest
from coralid.noncoral import MARGIN_TABLE

man = read_manifest(cfg.manifest_path)
kept = man[man["keep"]]
photos = sorted(kept["image_name"].unique())
table = cfg.reports_dir / MARGIN_TABLE
(table.parent / "parts").mkdir(parents=True, exist_ok=True)
clf = DinoVdeauClassifier()
t0 = time.time()
for i in range(0, len(photos), 50):
    part = table.parent / "parts" / f"part_{i // 50:03d}.parquet"
    if part.exists():
        continue
    uids = kept[kept["image_name"].isin(photos[i : i + 50])]["uid"]
    sc = score_crops(cfg, uids, clf, variants=("masked_square",)).drop(columns="variant")
    sc["dinovdeau_margin"] = noncoral_margin(sc[clf.labels])
    sc.to_parquet(part)
    print(f"{min(i + 50, len(photos))}/{len(photos)} photos, {time.time() - t0:.0f} s", flush=True)
m = pd.concat([pd.read_parquet(p) for p in sorted((table.parent / "parts").glob("part_*.parquet"))])
if not table.exists():
    m.to_parquet(table)
print(len(m), "crops of", len(kept), "|", table)
print("share above the line 0.58:", round(float((m["dinovdeau_margin"] > 0.580078125).mean()), 3))
