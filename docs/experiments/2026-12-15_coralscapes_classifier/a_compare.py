# Colab cell (CPU), in the kernel where a_on_ours.py ran (needs model, labels, f, p, pre, now, g,
# GENERA, merges, cfg). Is A better than BioCLIP alone? Like-for-like on CoralscapesV2's VALIDATION
# sites (test sites not read), and the effect on our crops without the Acropora hint. Numbers only.
import importlib

import numpy as np
import pandas as pd

import coralid.coralscapes_hint as ch

importlib.reload(ch)
from coralid.coralscapes import class_rule  # noqa: E402
from coralid.label_free import survey_distance  # noqa: E402
from coralid.noncoral import NOT_CORAL  # noqa: E402
from coralid.postprocess import set_aside_unsure  # noqa: E402
from coralid.predictions import distribution_vs_ground_truth  # noqa: E402

assert "acropora" not in ch.CHANGING

# 1. CoralscapesV2 validation sites: right genus, BioCLIP alone vs BioCLIP + A's hint
va = (p["split"] == "validation").to_numpy()
v = p.loc[va].reset_index(drop=True)
lab, prob = ch.top_label(model.predict_proba(f["X"][va]), labels)
hint = ch.combine_hint(v[GENERA], v["group_or_genus"], pd.Series(lab), pd.Series(prob))
rows = []
for name, cls in {"porites": ["porites alive"], "pocillopora": ["pocillopora alive"],
                  "lobophylliidae": ["lobophylliidae alive"], "millepora": ["millepora"],
                  "galaxea": ["galaxea alive"]}.items():
    m = v["cs_class"].isin(cls).to_numpy()
    ok = class_rule(cls[0]).genera
    b, h = v.loc[m, "group_or_genus"].isin(ok), hint.loc[m, "answer"].isin(ok)
    rows.append({"class": name, "n": int(m.sum()), "BioCLIP alone": round(float(b.mean()), 3),
                 "with A": round(float(h.mean()), 3), "turned right": int((~b & h).sum()), "turned wrong": int((b & ~h).sum())})
t = pd.DataFrame(rows)
print("1. CoralscapesV2 VALIDATION sites, share given a right genus:\n", t.to_string(index=False))
print(f"   mean over the five: BioCLIP {t['BioCLIP alone'].mean():.3f}, with A {t['with A'].mean():.3f} "
      f"(galaxea has {int(t.loc[t['class'] == 'galaxea', 'n'].iloc[0])} validation region(s))")
nc = hint["answer"] == NOT_CORAL
soft = v["cs_class"].map(lambda c: (class_rule(c).kind if class_rule(c) else "") == "soft")
print(f"   sent to not_coral: {int(nc.sum())}, of which CoralscapesV2 soft coral: {int((nc & soft).sum())}")
changed_v = hint["answer"] != v["group_or_genus"]
print(f"   validation regions whose answer A changes: {int(changed_v.sum())} of {len(v)}")

# 2. Our crops without the Acropora hint
h2 = ch.combine_hint(pre[GENERA], pre["group_or_genus"], pre["cs_label"], pre["cs_p"])
new2 = pre.copy()
new2["group_or_genus"] = h2["answer"]
new2 = set_aside_unsure(new2, g.min_confidence)
ch_ours = new2["group_or_genus"] != now["group_or_genus"]
print(f"\n2. our crops: answers changed {int(ch_ours.sum())}; by new answer:\n",
      new2.loc[ch_ours, "group_or_genus"].value_counts().to_string())


def mix(d):
    a = d[d["group_or_genus"].isin(GENERA)].assign(predicted_genus=lambda x: x["group_or_genus"])
    return a, distribution_vs_ground_truth(a, cfg.ground_truth_path, "hard20", merges)


a0, m0 = mix(now)
a2, m2 = mix(new2)
show = ["Pocillopora", "Porites", "Acropora", "Stylophora", "Millepora", "Lobophyllia", "Acanthastrea", "Galaxea"]
tt = pd.DataFrame({"survey": m0["survey_share"], "today": m0["predicted_share"], "with A": m2["predicted_share"]}).loc[show]
print("\n   share of genus answers (%):\n", (100 * tt).round(1).to_string())
print(f"   survey distance: today {survey_distance(a0, cfg, merges):.4f}, with A (no Acropora hint) {survey_distance(a2, cfg, merges):.4f}")
