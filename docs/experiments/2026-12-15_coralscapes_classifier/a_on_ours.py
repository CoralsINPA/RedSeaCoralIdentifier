# Colab cell (CPU), after the setup and config cells of notebooks/02_zero_shot.ipynb. Needs `cfg`.
# Candidate A (C = 0.1, chosen on validation) applied to OUR crops: numbers only, no pictures, so
# the crops of the later blind pair choices stay unseen. Neither the CoralscapesV2 test sites nor
# Assaf's set is read. Fitted on the train sites only, as in the design.
import dataclasses
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coralid.baseline import load_baseline
from coralid.coralscapes_hint import CHANGING, combine_hint, hint_label, top_label
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.label_free import survey_distance
from coralid.noncoral import _uids
from coralid.postprocess import finalize, mark_low_reliability, set_aside_unsure
from coralid.predictions import distribution_vs_ground_truth

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
C = json.load(open(folder / "A_choice.json"))["C"]
src = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
f = np.load(src / "bioclip_features_matched.npz")
p = pd.read_parquet(src / "predictions_matched.parquet")
assert (np.asarray(p["coral_id"]) == f["region"]).all()
tr = (p["split"] == "train").to_numpy()
model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
model.fit(f["X"][tr], p.loc[tr, "cs_class"].map(hint_label).to_numpy())
labels = list(model.classes_)
print(f"candidate A refitted on {int(tr.sum())} train regions, C = {C}, {len(labels)} labels")

# --- our crops ------------------------------------------------------------------------------
g = load_genera()
merges = dict(g.merges)
GENERA = [x for x in g.genera("hard20") if x not in merges]
base = load_baseline(cfg)
scores = full_usable_table(cfg)
now = route_gatekeeper(finalize(base.predictions, g), scores).reset_index(drop=True)  # today's pipeline
pre = route_gatekeeper(finalize(base.predictions, dataclasses.replace(g, min_confidence={})), scores).reset_index(drop=True)
feat = pd.DataFrame(base.features, index=pd.Index(base.uids))
uid = _uids(pre).to_numpy()
X = feat.loc[uid].to_numpy()
lab, prob = top_label(model.predict_proba(X), labels)
pre["cs_label"], pre["cs_p"] = lab, prob
hint = combine_hint(pre[GENERA], pre["group_or_genus"], pre["cs_label"], pre["cs_p"])
new = pre.copy()
new["group_or_genus"], new["answer_source"] = hint["answer"], hint["answer_source"]
new = mark_low_reliability(set_aside_unsure(new, g.min_confidence), g.low_reliability)

answered = pre["group_or_genus"].isin(GENERA)
print(f"\ncrops the gatekeeper answers: {int(answered.sum())} of {len(pre)}")
sure = answered & (pre["cs_p"] >= 0.5)
print("answered crops whose hint is sure (p >= 0.5), by label (changing labels marked *):")
vc = pre.loc[sure, "cs_label"].value_counts()
print("\n".join(f"  {'*' if k in CHANGING else ' '} {k:28} {v}" for k, v in vc.items()))

changed = (new["group_or_genus"] != now["group_or_genus"])
print(f"\nanswers changed compared with today's pipeline: {int(changed.sum())} "
      f"({changed.sum() / max(1, int(now['group_or_genus'].isin(GENERA).sum())):.1%} of today's genus answers)")
print("by new answer:\n", new.loc[changed, "group_or_genus"].value_counts().to_string())
tr_ = pd.crosstab(now.loc[changed, "group_or_genus"], new.loc[changed, "group_or_genus"])
top = tr_.stack().sort_values(ascending=False).head(15)
print("\nmost common changes (today -> with A):\n", top.to_string())


def mix(d):
    a = d[d["group_or_genus"].isin(GENERA)].assign(predicted_genus=lambda x: x["group_or_genus"])
    m = distribution_vs_ground_truth(a, cfg.ground_truth_path, "hard20", merges)
    return a, m


a_now, m_now = mix(now)
a_new, m_new = mix(new)
t = pd.DataFrame({"survey": m_now["survey_share"], "today": m_now["predicted_share"], "with_A": m_new["predicted_share"]})
print("\ngenus mix (share of genus answers):\n", (100 * t).round(1).sort_values("survey", ascending=False).to_string())
print(f"\ngenus answers: today {len(a_now)}, with A {len(a_new)}; not_coral: today "
      f"{int((now['group_or_genus'] == 'not_coral').sum())}, with A {int((new['group_or_genus'] == 'not_coral').sum())}")
print(f"survey distance: today {survey_distance(a_now, cfg, merges):.4f}, with A {survey_distance(a_new, cfg, merges):.4f}")
out = new.loc[:, ["image_name", "coral_id", "group_or_genus", "answer_source", "cs_label", "cs_p"]].assign(today=now["group_or_genus"])
out.to_parquet(folder / "A_on_ours_answers.parquet")
t.to_csv(folder / "A_on_ours_mix.csv")
print("folder:", folder)
