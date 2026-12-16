# Colab cell (CPU), after setup and config. Needs `cfg`. Candidate C applied to OUR crops (numbers
# only, no pictures), compared with today's pipeline and with the survey (the genus distribution
# reference). Writes C_on_ours_answers.parquet and C_on_ours_mix.csv. No test sites, not Assaf's set.
import dataclasses
import sys

import pandas as pd

from coralid.baseline import load_baseline
from coralid.coralscapes_hint import combine_hint, top_label
from coralid.explore.embed import load_features
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.label_free import survey_distance
from coralid.noncoral import _uids
from coralid.postprocess import finalize, mark_low_reliability, set_aside_unsure
from coralid.predictions import distribution_vs_ground_truth

here = f"{REPO_DIR}/docs/experiments/2026-12-15_coralscapes_classifier"
sys.path.insert(0, here)
import importlib  # noqa: E402

import c_model  # noqa: E402

importlib.reload(c_model)
folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
proba, labels = c_model.fit_c(cfg)
g = load_genera()
merges = dict(g.merges)
GENERA = [x for x in g.genera("hard20") if x not in merges]
base = load_baseline(cfg)
scores = full_usable_table(cfg)
now = route_gatekeeper(finalize(base.predictions, g), scores).reset_index(drop=True)
pre = route_gatekeeper(finalize(base.predictions, dataclasses.replace(g, min_confidence={})), scores).reset_index(drop=True)
uid = _uids(pre).to_numpy()
XA = pd.DataFrame(base.features, index=pd.Index(base.uids)).loc[uid].to_numpy()
dv = load_features(cfg, "dinovdeau-l")
XB = pd.DataFrame(dv.features, index=pd.Index(dv.uids)).loc[uid].to_numpy()
lab, prob = top_label(proba(XA, XB), labels)
pre["cs_label"], pre["cs_p"] = lab, prob
h = combine_hint(pre[GENERA], pre["group_or_genus"], pre["cs_label"], pre["cs_p"])
new = pre.copy()
new["group_or_genus"], new["answer_source"] = h["answer"], h["answer_source"]
new = mark_low_reliability(set_aside_unsure(new, g.min_confidence), g.low_reliability)

ch = new["group_or_genus"] != now["group_or_genus"]
gen_now = int(now["group_or_genus"].isin(GENERA).sum())
print(f"answers changed vs today's pipeline: {int(ch.sum())} ({ch.sum() / gen_now:.1%} of today's {gen_now} genus answers)")
print("by new answer:\n", new.loc[ch, "group_or_genus"].value_counts().to_string())
top = pd.crosstab(now.loc[ch, "group_or_genus"], new.loc[ch, "group_or_genus"]).stack().sort_values(ascending=False).head(12)
print("\nmost common changes (today -> with C):\n", top.to_string())


def mix(d):
    a = d[d["group_or_genus"].isin(GENERA)].assign(predicted_genus=lambda x: x["group_or_genus"])
    return a, distribution_vs_ground_truth(a, cfg.ground_truth_path, "hard20", merges)


a0, m0 = mix(now)
a1, m1 = mix(new)
t = pd.DataFrame({"survey": m0["survey_share"], "today": m0["predicted_share"], "with_C": m1["predicted_share"]})
t = t.drop(index=[x for x in t.index if x not in GENERA], errors="ignore").sort_values("survey", ascending=False)
print("\ngenus mix, % of genus answers (survey = the distribution reference):\n", (100 * t).round(1).to_string())
print(f"\ngenus answers: today {len(a0)}, with C {len(a1)}; not_coral: today "
      f"{int((now['group_or_genus'] == 'not_coral').sum())}, with C {int((new['group_or_genus'] == 'not_coral').sum())}")
print(f"survey distance (0 = same mix as the survey): today {survey_distance(a0, cfg, merges):.4f}, "
      f"with C {survey_distance(a1, cfg, merges):.4f}")
out = new[["image_name", "coral_id", "group_or_genus", "answer_source", "cs_label", "cs_p"]].assign(
    today=now["group_or_genus"].to_numpy(), bioclip=pre["group_or_genus"].to_numpy())
out.to_parquet(folder / "C_on_ours_answers.parquet")
t.to_csv(folder / "C_on_ours_mix.csv")
print("folder:", folder)
