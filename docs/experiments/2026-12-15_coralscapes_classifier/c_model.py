"""Candidate C (mean of A and B), fitted on the CoralscapesV2 TRAIN sites only, as chosen in
ABC_choice.json. Imported by c_on_ours.py and build_r2.py (exec'd in Colab; needs `cfg`)."""
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.coralscapes_hint import hint_label


def fit_c(cfg):
    folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
    choice = json.load(open(folder / "ABC_choice.json"))
    assert choice["chosen"] == "C", choice
    src = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
    fa = np.load(src / "bioclip_features_matched.npz")
    p = pd.read_parquet(src / "predictions_matched.parquet")
    assert (np.asarray(p["coral_id"]) == fa["region"]).all()
    fb = np.load(folder / "dinovdeau_features_matched.npz")
    XB = pd.DataFrame(fb["X"], index=fb["region"]).loc[fa["region"]].to_numpy()
    tr = (p["split"] == "train").to_numpy()
    y = p["cs_class"].map(hint_label).to_numpy()
    labels = sorted(set(y[tr]))
    a = make_pipeline(StandardScaler(), LogisticRegression(C=choice["A"]["C"], class_weight="balanced", max_iter=5000))
    a.fit(fa["X"][tr], y[tr])
    assert list(a.classes_) == labels
    d, k = choice["B"]["d"], choice["B"]["k"]
    Xn = XB[tr] / np.linalg.norm(XB[tr], axis=1, keepdims=True)
    pca = PCA(n_components=d, random_state=0).fit(Xn)
    Ztr = pca.transform(Xn)
    Ztr /= np.linalg.norm(Ztr, axis=1, keepdims=True)
    counts = pd.Series(y[tr]).value_counts()
    w = np.array([1.0 / counts[lab] for lab in labels])
    idx = {lab: i for i, lab in enumerate(labels)}
    ytr = np.array([idx[v] for v in y[tr]])

    def proba(xa, xb):
        pa = a.predict_proba(xa)
        z = pca.transform(xb / np.linalg.norm(xb, axis=1, keepdims=True))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        votes = np.zeros((len(z), len(labels)))
        for s in range(0, len(z), 2000):  # in blocks, to keep memory small
            nb = ytr[np.argsort(-(z[s:s + 2000] @ Ztr.T), axis=1)[:, :k]]
            for j in range(k):
                np.add.at(votes, (np.arange(s, s + len(nb)), nb[:, j]), w[nb[:, j]])
        return (pa + votes / votes.sum(axis=1, keepdims=True)) / 2

    return proba, labels
