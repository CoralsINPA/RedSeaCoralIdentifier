# Off-Colab scratch (2026-12-11): which blur measure separates the crops a reviewer called blurred,
# where to cut, and what the cut costs. Steps 1-5 of the blur plan, on two local samples.
# Usage: python -W ignore analyse_local.py DATA REPO
#   DATA: focus_labelled_photos.parquet and focus_random150.parquet (compute_local.py on the 107
#   photos that hold labelled crops and on 150 random other photos, seed 20261211),
#   expert.csv (assaf_expert_test_set.csv), baseline.parquet
#   (<run>/predictions/finetuned-bioclip__taxonomy_v1__hard20__all.parquet),
#   expert_scores.parquet and sample_scores.parquet (DinoVdeau head, round 4).
#   REPO: this repository (reads the reviewer's answers from ../2026-12-11_dinovdeau_label_check/).
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

D, REPO = Path(sys.argv[1]), Path(sys.argv[2])
CUT, TAIL, MIN_INNER = 0.055, 0.016, 2000
SOFT = {"Cladiella", "Sinularia", "Litophyton"}

# ---- data: measures, labels ----
F = pd.concat(
    [
        pd.read_parquet(D / "focus_labelled_photos.parquet").assign(set="labelled_photos"),
        pd.read_parquet(D / "focus_random150.parquet").assign(set="random150"),
    ],
    ignore_index=True,
)
F["image_name"] = F.uid.str.split("#").str[0]
F["ratio_photo"] = F.lap_224 / F.photo_lap  # crop sharpness relative to its whole photo
for m in ["lap_224", "lap_norm_224", "hf_ratio_224", "tenengrad_224"]:  # relative to photo median
    F[f"rel_{m}"] = F[m] / F.groupby("image_name")[m].transform("median")
ans = pd.read_csv(REPO / "docs/experiments/2026-12-11_dinovdeau_label_check/answers_2026-12-11_final.csv")
ans["blur"] = ans.note.fillna("").str.contains("blur", case=False)
e = pd.read_csv(D / "expert.csv")
e["uid"] = e.image_name + "#" + e.coral_id.astype(str)
e["hard"] = e.expert_genus.notna() & ~e.expert_genus.isin(SOFT) & e.is_correct.isin(["correct", "incorrect"])
F["blur"] = F.uid.map(ans.set_index("uid").blur)
F["hard_expert"] = F.uid.isin(set(e.loc[e.hard, "uid"]))
F["tune"] = F.blur.notna() & ~F.hard_expert  # expert hard corals are held out of tuning
F["y"] = F.blur.astype(float)
B = pd.read_parquet(D / "baseline.parquet")
B["uid"] = B.image_name + "#" + B.coral_id.astype(str)
F = F.merge(B[["uid", "predicted_genus"]], on="uid", how="left")
A = F.drop_duplicates("uid").copy()
# size-adjusted versions: residual of log(measure) on log(interior pixels)
X = np.c_[np.ones(len(A)), np.log(A.inner_px_224)]
for m in ["lap_norm_224", "hf_ratio_224", "lap_224"]:
    b = np.linalg.lstsq(X, np.log(A[m]), rcond=None)[0]
    F[m + "_sz"] = np.log(F[m]) - (b[0] + b[1] * np.log(F.inner_px_224))
S = pd.concat([pd.read_parquet(D / "expert_scores.parquet"), pd.read_parquet(D / "sample_scores.parquet")])
for v in S.variant.unique():
    F["head_blurred_" + v] = F.uid.map(S[S.variant == v].drop_duplicates("uid").set_index("uid")["Blurred"])
A = F.drop_duplicates("uid").copy()
T = F[F.tune].copy()
H = A[A.hard_expert]
R = A[A.set == "random150"]
print(f"crops: {len(A)} ({(A.set == 'labelled_photos').sum()} labelled photos, {len(R)} random)")
print(f"tuning: {int(T.y.sum())} blurred vs {int((T.y == 0).sum())} others; held-out hard corals {len(H)}")


def auc_ci(y, s, n=2000, seed=0):
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    bs = [
        roc_auc_score(y[i], s[i])
        for i in (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(n))
    ]
    return roc_auc_score(y, s), *np.percentile(bs, [2.5, 97.5])


# ---- step 3: rank measures (blurred = low value) ----
MEAS = [
    "sharpness", "lap_full", "lap_224", "tenengrad_224", "lap_norm_224", "hf_ratio_224",
    "contrast_224", "photo_lap", "ratio_photo", "rel_lap_224", "rel_lap_norm_224",
    "rel_hf_ratio_224", "rel_tenengrad_224", "lap_norm_224_sz", "hf_ratio_224_sz", "lap_224_sz",
]  # fmt: skip
rows = [(m, *auc_ci(T.y, -T[m])) for m in MEAS]
for c in [c for c in F if c.startswith("head_blurred_")]:
    t = T[T[c].notna()]
    rows.append((c + f" (n={len(t)})", *auc_ci(t.y, t[c])))
auc = pd.DataFrame(rows, columns=["measure", "auc", "lo95", "hi95"]).sort_values("auc", ascending=False)
print("\nAUC, blurred vs other answers\n" + auc.round(3).to_string(index=False))

# ---- step 2: size and genus ----
print("\nsize: AUC of small area alone", round(roc_auc_score(T.y, -T.area), 3),
      "| inner px alone", round(roc_auc_score(T.y, -T.inner_px_224), 3))  # fmt: skip
print("lap_norm_224 vs inner px, Spearman", round(A.lap_norm_224.rank().corr(A.inner_px_224.rank()), 3))
print(A.groupby(pd.qcut(A.inner_px_224, 5), observed=True).lap_norm_224.median().round(3).to_string())
T["big"] = T.inner_px_224 > T.inner_px_224.median()
for big, d in T.groupby("big"):
    print("within", "big" if big else "small", "half:", int(d.y.sum()), "blurred, AUC",
          round(roc_auc_score(d.y, -d.lap_norm_224), 3))  # fmt: skip
print(f"inner px < {MIN_INNER}: {(A.inner_px_224 < MIN_INNER).sum()} of {len(A)}; smallest blurred",
      int(T[T.y == 1].inner_px_224.min()))  # fmt: skip
g = A.groupby("predicted_genus").agg(
    n=("uid", "size"), median=("lap_norm_224", "median"), flagged=("lap_norm_224", lambda s: (s < CUT).mean())
)
print("\nlap_norm_224 by predicted genus (n >= 30)\n" + g[g.n >= 30].sort_values("median").round(3).to_string())

# ---- step 4: does a small logistic regression beat the best single measure? (leave-one-out) ----
for combo in [
    ["lap_norm_224", "photo_lap"], ["lap_norm_224", "hf_ratio_224"], ["lap_norm_224", "inner_px_224"],
    ["lap_norm_224", "photo_lap", "inner_px_224"], ["lap_norm_224", "rel_lap_norm_224"],
]:  # fmt: skip
    Xc, y, p = np.log(T[combo].values), T.y.values, np.zeros(len(T))
    for i in range(len(y)):
        k = np.arange(len(y)) != i
        lr = LogisticRegression(C=1.0, class_weight="balanced").fit(Xc[k], y[k])
        p[i] = lr.predict_proba(Xc[i : i + 1])[0, 1]
    print("LOO logistic", combo, round(roc_auc_score(y, p), 3))

# ---- step 5: cut-offs ----
print("\nlowest hard corals:\n" + H.nsmallest(4, "lap_norm_224")[["uid", "lap_norm_224", "predicted_genus"]].to_string())
rows = []
for m in ["lap_norm_224", "lap_norm_224_sz", "hf_ratio_224", "hf_ratio_224_sz", "lap_224", "tenengrad_224",
          "lap_full", "rel_lap_norm_224", "ratio_photo", "photo_lap", "sharpness"]:  # fmt: skip
    t = np.sort(H[m].values)[2] - 1e-12  # flags exactly the 2 lowest hard corals
    rows.append((m, f"{(T[T.y == 1][m] < t).sum()}/12", f"{(T[T.y == 0][m] < t).sum()}/77", f"{(R[m] < t).mean():.1%}"))
print("\nat the cut-off that flags 2 of 54 hard corals\n" + pd.DataFrame(
    rows, columns=["measure", "blur recall", "others flagged", "random crops flagged"]).to_string(index=False))  # fmt: skip
for t in [TAIL, CUT, 0.08, 0.10]:
    print(f"lap_norm_224 < {t}: hard {(H.lap_norm_224 < t).sum()}/54, blurred {(T[T.y == 1].lap_norm_224 < t).sum()}/12, "
          f"others {(T[T.y == 0].lap_norm_224 < t).sum()}/77, random {(R.lap_norm_224 < t).mean():.1%}")  # fmt: skip
print("random-crop quantiles", R.lap_norm_224.quantile([0.005, 0.01, 0.02, 0.05, 0.1]).round(4).to_dict())
auc.to_csv(Path(sys.argv[0]).with_name("measure_auc_2026-12-11.csv"), index=False, float_format="%.3f")
F.to_parquet(D / "focus_all_joined.parquet")  # input of audit_grid.py
