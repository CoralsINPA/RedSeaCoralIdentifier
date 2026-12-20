# Colab cell (CPU), after the setup and config cells of notebooks/02_zero_shot.ipynb. Needs `cfg`.
# Design fixed in README.md (this folder) before running.
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.coralscapes import GENUS_CLASSES, SOFT_CLASSES
from coralid.reports import new_report_folder

src = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
f = np.load(src / "bioclip_features_raw.npz")
p = pd.read_parquet(src / "predictions_raw.parquet")
assert len(p) == len(f["X"]), "features and predictions differ in length"
cls = p["cs_class"].str.strip().str.lower().to_numpy()
split = p["split"].to_numpy()
NONE = set(SOFT_CLASSES) | {"turbinaria", "turbinaria alive", "goniopora", "goniopora alive"}
IN = set(GENUS_CLASSES)
y = np.where(np.isin(cls, list(IN)), 0, np.where(np.isin(cls, list(NONE)), 1, -1))
used = y >= 0
print("classes used as 'none':", pd.Series(cls[y == 1]).value_counts().to_dict())
print("regions by split (in / none):",
      {s: (int(((split == s) & (y == 0)).sum()), int(((split == s) & (y == 1)).sum())) for s in ("train", "validation", "test")})

X = f["X"]
tr, va, te = [(split == s) & used for s in ("train", "validation", "test")]
best = None
for C in (0.01, 0.1, 1, 10):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    m.fit(X[tr], y[tr])
    auc = roc_auc_score(y[va], m.predict_proba(X[va])[:, 1])
    print(f"C={C}: validation AUC {auc:.3f}")
    if best is None or auc > best[0]:
        best = (auc, C, m)
auc_va, C, m = best
cut = float(np.quantile(m.predict_proba(X[va & (y == 0)])[:, 1], 0.95))
pt = m.predict_proba(X[te])[:, 1]
yt = y[te]
kept = float((pt[yt == 0] < cut).mean())
caught = float((pt[yt == 1] >= cut).mean())
auc_te = float(roc_auc_score(yt, pt))
strong = kept >= 0.95 and caught >= 0.80
print(f"\nchosen C={C} (validation AUC {auc_va:.3f}); cut-off {cut:.3f}")
print(f"TEST sites: in-list kept {kept:.1%} of {int((yt == 0).sum())}, none caught {caught:.1%} of "
      f"{int((yt == 1).sum())}, AUC {auc_te:.3f} -> {'STRONG SIGNAL' if strong else 'not strong: drop'}")
tc = pd.Series(cls[te])
caught_by = pd.DataFrame({"class": tc[yt == 1].to_numpy(), "caught": pt[yt == 1] >= cut}).groupby("class")["caught"].agg(["size", "mean"])
print("caught on test, by class:\n", caught_by.round(3).to_string())
folder = new_report_folder(cfg.reports_dir, "none_of_these_signal")
pd.DataFrame([{"C": C, "val_auc": auc_va, "cut": cut, "test_kept": kept, "test_caught": caught,
               "test_auc": auc_te, "strong": strong}]).to_csv(folder / "result.csv", index=False)
print("folder:", folder)
