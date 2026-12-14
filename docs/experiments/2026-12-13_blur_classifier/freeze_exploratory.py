# Colab cell, run in the same session after train_blur.py (and build_check.py): uses its names
# `fold_models`, `design`, `uids_all`, `lines`. NOT part of the pre-registered rules. No score
# cleared rule 1, so nothing was deployed; M2 (DINOv2-L) came closest (+0.095 AUC over
# lap_norm_224, interval -0.020 to +0.210). Before any blind-check label exists, the deployed
# scores of the two embedding candidates (average of their 250 fold models) and their rule-2
# lines are frozen here, so the blind check can test them afterwards as an exploratory result.
# Writes <reports>/blur_classifier_2026-12-13/exploratory_scores.parquet and exploratory_lines.json.
import json

import numpy as np
import pandas as pd

blur_dir = cfg.reports_dir / "blur_classifier_2026-12-13"
frozen = {}
for m in ("M2", "M3"):
    X_all = design(uids_all, m)
    frozen[m] = np.mean([fm.predict_proba(X_all)[:, 1] for fm in fold_models[m]], axis=0)
pd.DataFrame({"uid": uids_all, **frozen}).to_parquet(blur_dir / "exploratory_scores.parquet")
(blur_dir / "exploratory_lines.json").write_text(json.dumps({m: lines[m] for m in frozen}))
for m, s in frozen.items():
    print(f"{m}: line {lines[m]:.4f}, flags {(s > lines[m]).mean():.1%} of the {len(s)} crops")
