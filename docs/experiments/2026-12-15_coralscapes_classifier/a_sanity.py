# Colab cell (CPU), after a_on_ours.py ran in the same kernel (needs model, labels, f, p, pre, X,
# GENERA, cfg). Did we apply candidate A wrongly? Numbers only; no test sites, no Assaf's set.
import numpy as np
import pandas as pd

from coralid.coralscapes_hint import hint_label, top_label

# 1. Bookkeeping: the same code path on CoralscapesV2's own validation regions must reproduce the
#    validation recall (porites 0.76, pocillopora 0.79, acropora 0.47, ...).
va = (p["split"] == "validation").to_numpy()
lab_va, _ = top_label(model.predict_proba(f["X"][va]), labels)
y_va = p.loc[va, "cs_class"].map(hint_label).to_numpy()
rec = pd.Series({k: float((lab_va[y_va == k] == k).mean()) for k in ["porites", "pocillopora", "acropora", "lobophylliidae", "millepora", "soft coral"]})
print("1. validation recall through the same code path:\n", rec.round(2).to_string())

# 2. Are our features on the same footing? Norms, and similarity to the nearest CoralscapesV2 region.
tr = (p["split"] == "train").to_numpy()
V = f["X"][tr]
rng = np.random.default_rng(0)
idx = rng.choice(len(X), 2000, replace=False)
near_ours = (X[idx] @ V.T).max(axis=1)
vi = rng.choice(np.flatnonzero(va), min(500, int(va.sum())), replace=False)
near_v2 = (f["X"][vi] @ V.T).max(axis=1)
print(f"\n2. feature norms: ours {np.linalg.norm(X, axis=1).mean():.3f}, CoralscapesV2 {np.linalg.norm(V, axis=1).mean():.3f}")
print(f"   similarity to the nearest CoralscapesV2 train region (median): our crops {np.median(near_ours):.3f}, "
      f"CoralscapesV2 validation regions {np.median(near_v2):.3f}")

# 3. Where does A put our crops that BioCLIP names with confidence >= 0.95?
conf = pre[GENERA].max(axis=1)
rows = []
for gname in ["Acropora", "Platygyra", "Goniastrea", "Porites", "Pocillopora", "Stylophora", "Millepora", "Dipsastraea"]:
    m = (pre["group_or_genus"] == gname) & (conf >= 0.95)
    if m.sum() < 10:
        continue
    vc = pre.loc[m, "cs_label"].value_counts(normalize=True).head(3)
    rows.append({"BioCLIP genus (p >= 0.95)": gname, "n": int(m.sum()),
                 "A's top labels": ", ".join(f"{k} {v:.0%}" for k, v in vc.items())})
print("\n3. our confident BioCLIP answers, and A's label for them:\n", pd.DataFrame(rows).to_string(index=False))
