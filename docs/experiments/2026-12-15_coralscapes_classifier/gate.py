# Colab cell (CPU or GPU), after setup and config. Needs `cfg`. Step 2 of the design: the test-site
# gate, ONCE, for the candidate chosen on validation (ABC_choice.json). Refuses to run a second time.
# Gate: (a) mean right-genus share over porites, pocillopora, lobophylliidae, millepora, galaxea rises
# by >= 10 points over BioCLIP alone; (b) >= 80% of the test regions sent to not_coral are soft coral.
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.coralscapes import class_rule
from coralid.coralscapes_hint import CHANGING, combine_hint, hint_label, top_label
from coralid.genera import load_genera
from coralid.noncoral import NOT_CORAL

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
done = folder / "test_gate.json"
if done.exists():
    raise FileExistsError(f"{done} exists: the test sites were already scored once; not scoring again")
choice = json.load(open(folder / "ABC_choice.json"))
cand = choice["chosen"]
assert "acropora" not in CHANGING
src = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
fa = np.load(src / "bioclip_features_matched.npz")
p = pd.read_parquet(src / "predictions_matched.parquet")
assert (np.asarray(p["coral_id"]) == fa["region"]).all()
fb = np.load(folder / "dinovdeau_features_matched.npz")
XB = pd.DataFrame(fb["X"], index=fb["region"]).loc[fa["region"]].to_numpy()
split = p["split"].to_numpy()
tr, te = split == "train", split == "test"
y = p["cs_class"].map(hint_label).to_numpy()
labels = sorted(set(y[tr]))
print(f"candidate {cand}; train {int(tr.sum())}, test {int(te.sum())} regions")


def proba_a():
    m = make_pipeline(StandardScaler(), LogisticRegression(C=choice["A"]["C"], class_weight="balanced", max_iter=5000))
    m.fit(fa["X"][tr], y[tr])
    assert list(m.classes_) == labels
    return m.predict_proba(fa["X"][te])


def proba_b():
    d, k = choice["B"]["d"], choice["B"]["k"]
    Xn = XB / np.linalg.norm(XB, axis=1, keepdims=True)
    pca = PCA(n_components=d, random_state=0).fit(Xn[tr])
    Ztr, Zte = pca.transform(Xn[tr]), pca.transform(Xn[te])
    Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True)
    Zte /= np.linalg.norm(Zte, axis=1, keepdims=True)
    counts = pd.Series(y[tr]).value_counts()
    w = np.array([1.0 / counts[lab] for lab in labels])
    idx = {lab: i for i, lab in enumerate(labels)}
    ytr = np.array([idx[v] for v in y[tr]])
    nb = ytr[np.argsort(-(Zte @ Ztr.T), axis=1)[:, :k]]
    votes = np.zeros((len(nb), len(labels)))
    for j in range(k):
        np.add.at(votes, (np.arange(len(nb)), nb[:, j]), w[nb[:, j]])
    return votes / votes.sum(axis=1, keepdims=True)


P = {"A": proba_a, "B": proba_b, "C": lambda: (proba_a() + proba_b()) / 2}[cand]()
lab, prob = top_label(P, labels)
t = p.loc[te].reset_index(drop=True)
gg = load_genera()
GENERA = [x for x in gg.genera("hard20") if x not in dict(gg.merges)]
assert set(GENERA) <= set(t.columns)
hint = combine_hint(t[GENERA], t["group_or_genus"], pd.Series(lab), pd.Series(prob))

rows = []
for name, cls in {"porites": ["porites alive"], "pocillopora": ["pocillopora alive"],
                  "lobophylliidae": ["lobophylliidae alive"], "millepora": ["millepora"],
                  "galaxea": ["galaxea alive"]}.items():
    m = t["cs_class"].isin(cls).to_numpy()
    ok = class_rule(cls[0]).genera
    b, h = t.loc[m, "group_or_genus"].isin(ok), hint.loc[m, "answer"].isin(ok)
    rows.append({"class": name, "n": int(m.sum()), "BioCLIP alone": round(float(b.mean()), 3),
                 "with hint": round(float(h.mean()), 3), "turned right": int((~b & h).sum()),
                 "turned wrong": int((b & ~h).sum())})
g = pd.DataFrame(rows)
gain = float((g["with hint"] - g["BioCLIP alone"]).mean())
nc = (hint["answer"] == NOT_CORAL).to_numpy()
soft = t["cs_class"].map(lambda c: (class_rule(c).kind if class_rule(c) else "") == "soft").to_numpy()
soft_share = float((nc & soft).sum() / max(1, nc.sum()))
ok_a, ok_b = gain >= 0.10, soft_share >= 0.80
print("\nTEST sites, share given a right genus:\n", g.to_string(index=False))
print(f"(a) mean gain over the five: {100 * gain:.1f} points (bar 10) -> {'PASS' if ok_a else 'FAIL'}")
print(f"(b) sent to not_coral: {int(nc.sum())}, soft coral {int((nc & soft).sum())} = {soft_share:.0%} (bar 80%) -> {'PASS' if ok_b else 'FAIL'}")
ch = (hint["answer"] != t["group_or_genus"]).to_numpy()
print(f"test regions whose answer the hint changes: {int(ch.sum())} of {len(t)}")
per = []
for L in [*CHANGING]:
    yt = (y[te] == L)
    pr = (lab == L) & (prob >= 0.5)
    per.append({"label": L, "test regions": int(yt.sum()), "sure hints": int(pr.sum()),
                "precision when sure": round(float(yt[pr].mean()), 3) if pr.any() else np.nan,
                "recall when sure": round(float(pr[yt].mean()), 3) if yt.any() else np.nan})
print("\nper label that changes answers (sure = p >= 0.5):\n", pd.DataFrame(per).to_string(index=False))
verdict = "PASS" if (ok_a and ok_b) else "FAIL"
print(f"\nGATE: {verdict}")
g.to_csv(folder / "test_gate_by_class.csv", index=False)
pd.DataFrame(per).to_csv(folder / "test_gate_per_label.csv", index=False)
json.dump({"candidate": cand, "gain_points": 100 * gain, "not_coral_soft_share": soft_share,
           "a": ok_a, "b": ok_b, "verdict": verdict}, open(done, "w"), indent=1)
