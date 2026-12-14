# Colab cell (CPU is enough), run after the bootstrap and config cells of
# notebooks/02_zero_shot.ipynb (BRANCH = "feat/blur-flag"). Needs `cfg` and REPO_DIR; scikit-learn
# (preinstalled in Colab). Implements the design and the rules in README.md, which were fixed and
# committed before this ran. Writes a new <reports>/blur_classifier_<date>/ (nothing overwritten):
# summary.txt, oof_scores.csv (the 120 audit crops) and, if a score is chosen, blur_scores.parquet
# (uid, blur_score, blur_flag for every kept crop); the once-only expert and genus-mix check is in
# summary.txt.
import io

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.baseline import load_baseline
from coralid.evaluation import evaluate, load_expert_set
from coralid.explore.embed import load_features
from coralid.focus import UNIDENTIFIABLE, full_focus_table
from coralid.genera import load_genera
from coralid.manifest import read_manifest
from coralid.noncoral import _uids, full_margin_table, route_noncoral
from coralid.orientation import add_orientation
from coralid.postprocess import answered, finalize, grouped_accuracy
from coralid.predictions import distribution_vs_ground_truth
from coralid.reports import new_report_folder

SEED, N_SPLITS, N_REPEATS, N_BOOT = 20261213, 5, 50, 2000
C_GRID = np.logspace(-4, 1, 11)
KEEP_BUDGET, MIN_GAIN = 0.05, 0.05  # rule 2 (cut-off) and rule 1 (choice), README
FITTED = ("M1", "M2", "M3")
B0, B1 = "B0 lap_norm_224", "B1 1-confidence"

out = io.StringIO()


def say(*parts):
    print(*parts)
    print(*parts, file=out)


# ---- the 120 audit answers and their inputs
audit = f"{REPO_DIR}/docs/experiments/2026-12-11_coral_audit"
items = pd.read_parquet(cfg.reports_dir / "coral_audit_2026-12-11" / "items.parquet")
a = pd.read_csv(f"{audit}/answers.csv").merge(items[["uid", "stratum", "weight"]], on="uid")
a["y"] = ((a["sharp"] == "blurred") | (a["what"] == "unsure")).astype(int)
y, w, strata = a["y"].to_numpy(), a["weight"].to_numpy(float), a["stratum"].to_numpy()
keep = y == 0
blurred = (a["sharp"] == "blurred").to_numpy()
say(f"audit crops {len(a)}: positive (too blurred or can't tell) {y.sum()}, keep {keep.sum()}")

base = load_baseline(cfg)
bio = pd.DataFrame(base.features, index=base.uids)
dres = load_features(cfg, "dinovdeau-l")
dino = pd.DataFrame(dres.features, index=dres.uids)
focus = full_focus_table(cfg).drop_duplicates("uid").set_index("uid")
uids_all = _uids(base.predictions).to_numpy()
conf = pd.Series(base.predictions["confidence"].to_numpy(float), index=uids_all)
for name, index in (("BioCLIP", bio.index), ("DINOv2-L", dino.index), ("focus", focus.index)):
    missing = set(a["uid"]) | set(uids_all)
    missing -= set(index)
    assert not missing, f"{name}: {len(missing)} crops missing, e.g. {sorted(missing)[:3]}"


def design(uids, which):
    """Feature matrix of a fitted candidate for these crops."""
    b, d = bio.loc[uids].to_numpy(), dino.loc[uids].to_numpy()
    log_lap = np.log(focus.loc[uids, "lap_norm_224"].to_numpy(float))[:, None]
    parts = {"M1": [b], "M2": [d], "M3": [b, d, log_lap]}[which]
    return np.hstack(parts).astype(np.float64)


def make_model():
    inner = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    lr = LogisticRegressionCV(Cs=C_GRID, cv=inner, scoring="neg_log_loss", max_iter=5000, n_jobs=-1)
    return make_pipeline(StandardScaler(), lr)


def wauc(yy, s, ww):
    """AUC with each (positive, negative) pair weighted by the product of their weights."""
    p, n = yy == 1, yy == 0
    gt = (s[p][:, None] > s[n][None, :]) + 0.5 * (s[p][:, None] == s[n][None, :])
    return float((ww[p][:, None] * ww[n][None, :] * gt).sum() / (ww[p].sum() * ww[n].sum()))


def wshare(mask, ww):
    return float((ww * mask).sum() / ww.sum()) if ww.sum() else float("nan")


def line_for(s, kk, ww):
    """Rule 2: the loosest line (flag s > line) flagging at most KEEP_BUDGET of the keep crops."""
    for t in np.unique(s):
        if wshare((s > t)[kk], ww[kk]) <= KEEP_BUDGET:
            return float(t)
    return float("nan")


# ---- scores: two baselines without fitting, three fitted candidates out of fold
scores = {
    B0: -np.log(focus.loc[a["uid"], "lap_norm_224"].to_numpy(float)),
    B1: 1 - conf.loc[a["uid"]].to_numpy(),
}
fold_models = {m: [] for m in FITTED}
outer = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
for m in FITTED:
    X = design(a["uid"], m)
    total, hits = np.zeros(len(a)), np.zeros(len(a))
    for train, test in outer.split(X, y):
        model = make_model().fit(X[train], y[train])
        total[test] += model.predict_proba(X[test])[:, 1]
        hits[test] += 1
        fold_models[m].append(model)
    scores[m] = total / hits
    say(f"{m}: median C {np.median([fm[-1].C_[0] for fm in fold_models[m]]):.4g}")

# ---- weighted AUCs with bootstrap intervals (within strata; out-of-fold scores held fixed)
rng = np.random.default_rng(SEED)
groups = [np.where(strata == s)[0] for s in np.unique(strata)]
boot_idx = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(N_BOOT)]
point = {k: wauc(y, s, w) for k, s in scores.items()}
boot = {k: np.array([wauc(y[i], s[i], w[i]) for i in boot_idx]) for k, s in scores.items()}
say("\nOut-of-fold weighted AUC (too blurred or can't tell vs keep), bootstrap 90%:")
for k in scores:
    lo, hi = np.percentile(boot[k], [5, 95])
    say(f"  {k:16} {point[k]:.3f} ({lo:.3f}-{hi:.3f})")


def beats(k, ref):
    """Rule 1's bar: a gain of at least MIN_GAIN and a paired bootstrap 90% interval above 0."""
    gain, (lo, hi) = point[k] - point[ref], np.percentile(boot[k] - boot[ref], [5, 95])
    say(f"  {k} vs {ref}: {gain:+.3f} ({lo:+.3f} to {hi:+.3f})")
    return gain >= MIN_GAIN and lo > 0


# ---- rule 1: the choice
best = max(FITTED, key=lambda k: point[k])
say(f"\nRule 1 (best fitted candidate: {best}):")
if beats(best, B0) & beats(best, B1):
    chosen = best
else:
    chosen = B1 if beats(B1, B0) else None
say(f"  chosen: {chosen or 'nothing (no score clears the bar)'}")

# ---- rule 2: the cut-off on out-of-fold values (reported for every score; applied to the chosen)
say(f"\nRule 2 lines (at most {KEEP_BUDGET:.0%} weighted of keep crops flagged), bootstrap 90%:")
lines = {}
for k, s in scores.items():
    lines[k] = line_for(s, keep, w)
    f = s > lines[k]
    lb = [line_for(s[i], keep[i], w[i]) for i in boot_idx]
    say(
        f"  {k:16} line {lines[k]:.4g} ({np.nanpercentile(lb, 5):.4g}-{np.nanpercentile(lb, 95):.4g})"
        f" | flags {wshare(f, w):.1%} of the run | catches {wshare(f[y == 1], w[y == 1]):.0%} of"
        f" positives, {wshare(f[blurred], w[blurred]):.0%} of too blurred"
    )

folder = new_report_folder(cfg.reports_dir, "blur_classifier")
oof = pd.DataFrame({"uid": a["uid"], "y": y, "weight": w, "stratum": strata})
oof.assign(**scores).to_csv(folder / "oof_scores.csv", index=False)

# ---- rule 3: once, after the choice and the line are fixed
if chosen is not None:
    if chosen == B1:
        s_all = 1 - conf.loc[uids_all].to_numpy()
    else:
        X_all = design(uids_all, chosen)
        s_all = np.mean([fm.predict_proba(X_all)[:, 1] for fm in fold_models[chosen]], axis=0)
    flag = pd.Series(s_all > lines[chosen], index=uids_all)
    pd.DataFrame({"uid": uids_all, "blur_score": s_all, "blur_flag": flag.to_numpy()}).to_parquet(
        folder / "blur_scores.parquet"
    )
    say(f"\n{chosen} on all {len(flag)} crops: flagged {flag.mean():.1%}")

    g = load_genera()
    nc = route_noncoral(finalize(base.predictions), full_margin_table(cfg))
    routed = nc.copy()
    routed["group_or_genus"] = routed["group_or_genus"].astype(object)
    routed.loc[_uids(routed).map(flag).fillna(False).to_numpy(bool), "group_or_genus"] = UNIDENTIFIABLE
    expert = add_orientation(
        load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv", "hard20"),
        read_manifest(cfg.manifest_path),
    )
    land = expert[expert["orientation"] == "landscape"]
    variants = {"merged+groups+noncoral": nc, f"+ {chosen} flag": routed}
    rows = {v: grouped_accuracy(evaluate(p, land, "hard20").joined, g.groups) for v, p in variants.items()}
    say("\nExpert landscape rows in set (scored once):")
    say(pd.DataFrame(rows).T.to_string())
    e = expert.assign(flag=_uids(expert).map(flag).to_numpy())
    say("All 77 expert rows flagged, by Assaf's status:")
    say(e.groupby("status")["flag"].agg(["sum", "count"]).to_string())
    for v, p in variants.items():
        mx = distribution_vs_ground_truth(answered(p), cfg.ground_truth_path, "hard20", g.merges)
        say(
            f"{v}: answered {len(answered(p)) / len(p):.1%} | Pavona "
            f"{mx.loc['Pavona', 'predicted_share']:.1%} | mix gap "
            f"{mx['difference_pp'].abs().sum():.1f} pp"
        )
(folder / "summary.txt").write_text(out.getvalue())
print("Saved (a new folder):", folder)
