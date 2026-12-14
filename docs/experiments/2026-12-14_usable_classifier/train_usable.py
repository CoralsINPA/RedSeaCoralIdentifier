# Colab cell (CPU is enough), run after the bootstrap and config cells of
# notebooks/02_zero_shot.ipynb (BRANCH = "feat/blur-flag", EXTRAS = "dino"). Needs `cfg`, REPO_DIR;
# scikit-learn (preinstalled in Colab). Implements rules 1 and 2 of README.md, fixed and committed
# before this ran. Writes a new <reports>/usable_classifier_<date>/ (nothing overwritten).
import io
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.baseline import load_baseline
from coralid.explore.embed import load_features
from coralid.focus import full_focus_table
from coralid.manifest import read_manifest
from coralid.noncoral import _uids, full_margin_table
from coralid.reports import new_report_folder

SEED, N_SPLITS, N_REPEATS = 20261214, 5, 20
C_GRID = np.logspace(-4, 1, 11)
ANSWERED_SHARE = 0.709  # the adopted pipeline (non-coral call + blur 0.055) on the full run
CLASSES = ["usable", "non_usable", "blurred"]
EXP = f"{REPO_DIR}/docs/experiments"

out = io.StringIO()


def say(*parts):
    print(*parts)
    print(*parts, file=out)


def outcome(what, sharp):
    if sharp == "blurred" or what == "unsure":
        return "blurred"
    return "usable" if what == "hard" else "non_usable"


# ---- the 320 labelled crops, each sample's weights normalised to sum to 1
blind = pd.read_csv(f"{EXP}/2026-12-13_blind_check/answers_lead.csv").merge(
    pd.read_parquet(cfg.reports_dir / "blind_check_2026-12-13" / "items.parquet")[["uid", "weight"]],
    on="uid",
)
audit = pd.read_csv(f"{EXP}/2026-12-11_coral_audit/answers.csv").merge(
    pd.read_parquet(cfg.reports_dir / "coral_audit_2026-12-11" / "items.parquet")[["uid", "weight"]],
    on="uid",
)
lab = pd.concat([blind.assign(sample="blind"), audit.assign(sample="audit")], ignore_index=True)
lab = lab[["uid", "what", "sharp", "weight", "sample"]]
assert lab["uid"].is_unique and len(lab) == 320, (len(lab), lab["uid"].duplicated().sum())
lab["y"] = [CLASSES.index(outcome(w_, s_)) for w_, s_ in zip(lab["what"], lab["sharp"])]
lab["w"] = lab["weight"] / lab.groupby("sample")["weight"].transform("sum")
y, w = lab["y"].to_numpy(), lab["w"].to_numpy()
say("labelled crops:", len(lab), "|", pd.crosstab(lab["sample"], lab["y"].map(dict(enumerate(CLASSES)))).to_dict())

# ---- inputs for every kept crop
base = load_baseline(cfg)
uids_all = _uids(base.predictions).to_numpy()
mt = full_margin_table(cfg).drop_duplicates("uid").set_index("uid")
heads = [c for c in mt.columns if c != "dinovdeau_margin"]
assert len(heads) == 31, heads
focus = full_focus_table(cfg).drop_duplicates("uid").set_index("uid")
dres = load_features(cfg, "dinovdeau-l")
dino = pd.DataFrame(dres.features, index=dres.uids)
# free signals (amended 2026-12-14, before training): CoralSCOP's own mask scores, the mask area,
# BioCLIP's confidence and its gap to the runner-up
man = read_manifest(cfg.manifest_path).drop_duplicates("uid").set_index("uid")
clip = base.predictions[["confidence", "margin"]].set_axis(uids_all).groupby(level=0).first()
FREE_MAN, FREE_CLIP = ["predicted_iou", "stability_score"], ["confidence", "margin"]
for name, index in (("margins", mt.index), ("focus", focus.index), ("DINOv2-L", dino.index),
                    ("manifest", man.index), ("BioCLIP", clip.index)):
    missing = (set(uids_all) | set(lab["uid"])) - set(index)
    assert not missing, f"{name}: {len(missing)} crops missing, e.g. {sorted(missing)[:3]}"


def design(uids, which):
    small = np.hstack([
        mt.loc[uids, heads].to_numpy(),
        np.log(focus.loc[uids, ["lap_norm_224"]].to_numpy(float)),
        man.loc[uids, FREE_MAN].to_numpy(float),
        np.log(man.loc[uids, ["area"]].to_numpy(float)),
        clip.loc[uids, FREE_CLIP].to_numpy(float),
    ])
    parts = {"U0": [small], "U1": [dino.loc[uids].to_numpy()], "U2": [small, dino.loc[uids].to_numpy()]}[which]
    return np.hstack(parts).astype(np.float64)


def make_model():
    inner = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    lr = LogisticRegressionCV(Cs=C_GRID, cv=inner, scoring="neg_log_loss", max_iter=5000, n_jobs=-1)
    return make_pipeline(StandardScaler(), lr)


def wauc(yy, s, ww):
    p, n = yy == 1, yy == 0
    gt = (s[p][:, None] > s[n][None, :]) + 0.5 * (s[p][:, None] == s[n][None, :])
    return float((ww[p][:, None] * ww[n][None, :] * gt).sum() / (ww[p].sum() * ww[n].sum()))


# ---- rule 1: out-of-fold scores, the choice
outer = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
not_usable = (y != 0).astype(int)
fold_models, oof, auc = {}, {}, {}
for m in ("U0", "U1", "U2"):
    X = design(lab["uid"], m)
    total, hits = np.zeros((len(lab), 3)), np.zeros(len(lab))
    fold_models[m] = []
    for train, test in outer.split(X, y):
        model = make_model().fit(X[train], y[train])
        total[test] += model.predict_proba(X[test])
        hits[test] += 1
        fold_models[m].append(model)
    oof[m] = total / hits[:, None]
    s = 1 - oof[m][:, 0]
    blind_rows = (lab["sample"] == "blind").to_numpy()
    auc[m] = wauc(not_usable, s, w)
    say(f"{m}: OOF AUC not usable vs usable {auc[m]:.3f} | blind crops only "
        f"{wauc(not_usable[blind_rows], s[blind_rows], w[blind_rows]):.3f} | median C "
        f"{np.median([fm[-1].C_[0] for fm in fold_models[m]]):.4g}")
chosen = max(auc, key=auc.get)
say("Rule 1, chosen:", chosen)

# ---- rule 2: deployed score on every crop, the line that answers ANSWERED_SHARE of the run
X_all = design(uids_all, chosen)
proba = np.mean([fm.predict_proba(X_all) for fm in fold_models[chosen]], axis=0)
score = 1 - proba[:, 0]
line = float(np.quantile(score, ANSWERED_SHARE))
answer = score <= line
say(f"Rule 2: line {line:.4f} on P(not usable); answers {answer.mean():.1%} of {len(score)} crops")
reason = np.array(CLASSES)[proba.argmax(1)]
say("set-aside crops by most likely reason:", pd.Series(reason[~answer]).value_counts().to_dict())

folder = new_report_folder(cfg.reports_dir, "usable_classifier")
table = pd.DataFrame({"uid": uids_all, "p_not_usable": score, "answer": answer, "reason": reason})
for i, c in enumerate(CLASSES):
    table["p_" + c] = proba[:, i]
table.to_parquet(folder / "usable_scores.parquet")
(folder / "line.json").write_text(json.dumps({"model": chosen, "line": line, "answered_share": ANSWERED_SHARE}))
oof_table = lab[["uid", "sample", "y", "w"]].copy()
for m in oof:
    oof_table[m] = 1 - oof[m][:, 0]
oof_table.to_csv(folder / "oof_scores.csv", index=False)
(folder / "summary.txt").write_text(out.getvalue())
print("Saved (a new folder):", folder)
