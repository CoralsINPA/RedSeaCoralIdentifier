# Colab cell (CPU or GPU), after setup and config. Needs `cfg`. Step 1 of the design: fit A, B and C
# on the TRAIN sites, score them on the VALIDATION sites, choose by the rule fixed in advance.
# The test sites are dropped before anything else and never read here.
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.coralscapes_hint import CHOICE_LABELS, hint_label

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
src = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
fa = np.load(src / "bioclip_features_matched.npz")
p = pd.read_parquet(src / "predictions_matched.parquet")
assert (np.asarray(p["coral_id"]) == fa["region"]).all()
fb = np.load(folder / "dinovdeau_features_matched.npz")
B = pd.DataFrame(fb["X"], index=fb["region"]).loc[fa["region"]].to_numpy()  # same row order as A
split = p["split"].to_numpy()
keep = np.isin(split, ["train", "validation"])  # test sites dropped here
XA, XB, split = fa["X"][keep], B[keep], split[keep]
y = p["cs_class"].map(hint_label).to_numpy()[keep]
tr, va = split == "train", split == "validation"
labels = sorted(set(y[tr]))


def f1(proba):
    pred = np.asarray(labels, dtype=object)[proba.argmax(axis=1)]
    return float(f1_score(y[va], pred, labels=list(CHOICE_LABELS), average="macro", zero_division=0))


# A: the setting chosen on 2026-12-15 (C from A_choice.json)
C = json.load(open(folder / "A_choice.json"))["C"]
a = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000)).fit(XA[tr], y[tr])
assert list(a.classes_) == labels
PA = a.predict_proba(XA[va])

# B: L2-normalise, PCA on train, cosine nearest neighbours, votes weighted by 1 / train count
Xn = XB / np.linalg.norm(XB, axis=1, keepdims=True)
counts = pd.Series(y[tr]).value_counts()
w_lab = np.array([1.0 / counts[lab] for lab in labels])
lab_idx = {lab: i for i, lab in enumerate(labels)}
ytr_idx = np.array([lab_idx[v] for v in y[tr]])
rows, best_b = [], None
for d in (32, 64, 128):
    pca = PCA(n_components=d, random_state=0).fit(Xn[tr])
    Ztr, Zva = pca.transform(Xn[tr]), pca.transform(Xn[va])
    Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True)
    Zva /= np.linalg.norm(Zva, axis=1, keepdims=True)
    order = np.argsort(-(Zva @ Ztr.T), axis=1)
    for k in (5, 15, 31):
        nb = ytr_idx[order[:, :k]]
        votes = np.zeros((len(nb), len(labels)))
        for j in range(k):
            np.add.at(votes, (np.arange(len(nb)), nb[:, j]), w_lab[nb[:, j]])
        PB = votes / votes.sum(axis=1, keepdims=True)
        s = f1(PB)
        rows.append({"candidate": "B", "d": d, "k": k, "val_macro_f1": round(s, 4)})
        if best_b is None or s > best_b[0] + 1e-12:
            best_b = (s, d, k, PB)
s_a, (s_b, d_b, k_b, PB) = f1(PA), best_b
s_c = f1((PA + PB) / 2)
table = pd.DataFrame(rows)
print("B, validation macro-F1 by setting:\n", table.to_string(index=False))
summary = pd.DataFrame([{"candidate": "A", "setting": f"C={C}", "val_macro_f1": round(s_a, 4)},
                        {"candidate": "B", "setting": f"d={d_b}, k={k_b}", "val_macro_f1": round(s_b, 4)},
                        {"candidate": "C", "setting": "mean of A and B", "val_macro_f1": round(s_c, 4)}])
best = summary["val_macro_f1"].max()
chosen = summary[summary["val_macro_f1"] >= best - 0.01].iloc[0]  # simplest within 0.01: A, B, C order
print("\nvalidation macro-F1 per candidate:\n", summary.to_string(index=False))
print(f"\nCHOSEN: candidate {chosen['candidate']} ({chosen['setting']})")
table.to_csv(folder / "B_validation_by_setting.csv", index=False)
summary.to_csv(folder / "ABC_validation.csv", index=False)
json.dump({"chosen": chosen["candidate"], "A": {"C": C}, "B": {"d": int(d_b), "k": int(k_b)},
           "val_macro_f1": {"A": s_a, "B": s_b, "C": s_c}, "note": "validation only; test sites not read"},
          open(folder / "ABC_choice.json", "w"), indent=1)
