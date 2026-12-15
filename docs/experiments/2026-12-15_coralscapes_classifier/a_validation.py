# Colab cell (CPU), after the setup and config cells of notebooks/02_zero_shot.ipynb. Needs `cfg`.
# Design: README.md (this folder). Candidate A only, VALIDATION sites only: the test sites are not
# read here (they are scored once, for the chosen candidate, after B and C exist).
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.coralscapes_hint import CHOICE_LABELS, hint_label
from coralid.reports import new_report_folder

src = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
f = np.load(src / "bioclip_features_matched.npz")
p = pd.read_parquet(src / "predictions_matched.parquet")
assert len(p) == len(f["X"]) == len(f["region"]), "features and predictions differ"
assert (np.asarray(p["coral_id"]) == f["region"]).all(), "rows are not in the same order"
split = p["split"].to_numpy()
keep = np.isin(split, ["train", "validation"])  # the test sites are dropped before anything else
X, y, split = f["X"][keep], p["cs_class"].map(hint_label).to_numpy()[keep], split[keep]
tr, va = split == "train", split == "validation"
print("train regions:", int(tr.sum()), "| validation regions:", int(va.sum()))
print("validation regions of the choice labels:",
      {lab: int((y[va] == lab).sum()) for lab in CHOICE_LABELS})

rows, models = [], {}
for C in (0.01, 0.1, 1, 10):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    m.fit(X[tr], y[tr])
    pred = m.predict(X[va])
    f1 = f1_score(y[va], pred, labels=list(CHOICE_LABELS), average="macro", zero_division=0)
    rows.append({"C": C, "val_macro_f1": round(float(f1), 4)})
    models[C] = m
t = pd.DataFrame(rows)
best = t.sort_values(["val_macro_f1", "C"], ascending=[False, True]).iloc[0]
C = float(best["C"])
print("\nCandidate A, validation macro-F1 by C:\n", t.to_string(index=False))
print(f"best C = {C} (validation macro-F1 {best['val_macro_f1']:.4f})")

m = models[C]
pred, proba = m.predict(X[va]), m.predict_proba(X[va])
pr, rc, f1s, n = precision_recall_fscore_support(y[va], pred, labels=list(CHOICE_LABELS), zero_division=0)
per = pd.DataFrame({"label": CHOICE_LABELS, "n": n, "precision": pr, "recall": rc, "f1": f1s}).round(3)
pmax = proba.max(axis=1)
sure = pmax >= 0.5
per["sure_n"] = [int(((pred == lab) & sure).sum()) for lab in CHOICE_LABELS]
per["sure_precision"] = [round(float((y[va][(pred == lab) & sure] == lab).mean()), 3) if ((pred == lab) & sure).any() else np.nan
                         for lab in CHOICE_LABELS]
print("\nCandidate A at the best C, validation sites, per label (sure = p >= 0.5):\n", per.to_string(index=False))

folder = new_report_folder(cfg.reports_dir, "coralscapes_classifier")
t.to_csv(folder / "A_validation_by_C.csv", index=False)
per.to_csv(folder / "A_validation_per_label.csv", index=False)
json.dump({"candidate": "A", "C": C, "val_macro_f1": float(best["val_macro_f1"]),
           "note": "validation only; test sites not read"}, open(folder / "A_choice.json", "w"), indent=1)
print("folder:", folder)
