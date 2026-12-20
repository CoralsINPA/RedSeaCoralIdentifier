# Colab cell (CPU), after the bootstrap and config cells of notebooks/02_zero_shot.ipynb.
# Needs `cfg`. Design: README.md in this folder (fixed before the run).
import importlib

import numpy as np
import pandas as pd

import coralid.answer_rules as ar

importlib.reload(ar)
from coralid.baseline import load_baseline  # noqa: E402
from coralid.coralscapes import class_rule  # noqa: E402
from coralid.evaluation import evaluate, load_expert_set  # noqa: E402
from coralid.gatekeeper import full_usable_table, route_gatekeeper  # noqa: E402
from coralid.genera import load_genera  # noqa: E402
from coralid.label_free import survey_distance  # noqa: E402
from coralid.orientation import add_orientation  # noqa: E402
from coralid.postprocess import finalize  # noqa: E402
from coralid.predictions import distribution_vs_ground_truth  # noqa: E402
from coralid.reports import new_report_folder  # noqa: E402

g = load_genera()
merges = dict(g.merges)
GENERA = [x for x in g.genera("hard20") if x not in merges]

# --- inputs ------------------------------------------------------------------------------------
v2 = pd.read_parquet(cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15" / "predictions_raw.parquet").reset_index(drop=True)
ours = route_gatekeeper(finalize(load_baseline(cfg).predictions), full_usable_table(cfg)).reset_index(drop=True)
answered = ours["group_or_genus"].isin(GENERA)
q = ours.loc[answered, GENERA].mean().clip(lower=1e-6)  # a floor; real means are all > 0
mix = distribution_vs_ground_truth(ours[answered], cfg.ground_truth_path, "hard20", merges)
prior = mix.loc[GENERA, "survey_share"]
w = ar.prior_weights(q.to_dict(), prior.to_dict())
print("prior weights:", w.round(2).sort_values().to_dict())


def rules(df):
    p, a = df[GENERA], df["group_or_genus"]
    out = {"R0": a.astype(object)}
    for i, t in enumerate([0.90, 0.95, 0.99]):
        out[f"R{1 + i}"] = ar.suppress_unless_confident(p, a, ["Pavona", "Millepora"], t)
        out[f"R{4 + i}"] = ar.suppress_unless_confident(p, a, ["Pavona"], t)
    out["R7"] = ar.prior_correction(p, a, w)
    return out


# --- CoralscapesV2 metrics and the choice -------------------------------------------------------
G = {"porites": ["porites alive"], "pavona": ["pavona alive"], "galaxea": ["galaxea alive"],
     "acropora": ["acropora alive", "table acropora alive"], "pocillopora": ["pocillopora alive"],
     "stylophora": ["stylophora alive"], "seriatopora": ["seriatopora alive"], "millepora": ["millepora"],
     "lobophylliidae": ["lobophylliidae alive"]}
v2_answers = rules(v2)
rows = []
for rid, ans in v2_answers.items():
    r = {"rule": rid}
    for name, cls in G.items():
        m = v2["cs_class"].isin(cls)
        r[name] = round(float(ans[m].isin(class_rule(cls[0]).genera).mean()), 3)
    r["mean9"] = round(float(np.mean([r[n] for n in G])), 4)
    r["pavona_right"] = int((ans[v2["cs_class"] == "pavona alive"] == "Pavona").sum())
    r["millepora_right"] = int((ans[v2["cs_class"] == "millepora"] == "Millepora").sum())
    r["wrong_PM"] = int(((ans == "Pavona") & (v2["cs_class"] != "pavona alive")).sum()
                        + ((ans == "Millepora") & (v2["cs_class"] != "millepora")).sum())
    r["changed"] = int((ans != v2_answers["R0"]).sum())
    rows.append(r)
t = pd.DataFrame(rows).set_index("rule")
base = t.loc["R0"]
t["eligible"] = ((t["pavona_right"] >= 0.9 * base["pavona_right"]) & (t["millepora_right"] >= 0.9 * base["millepora_right"])
                 & (t["mean9"] >= base["mean9"]))
t.loc["R0", "eligible"] = False
elig = t[t["eligible"]].sort_values(["wrong_PM", "changed"])
chosen = elig.index[0] if len(elig) else None
print("\nCoralscapesV2 (raw):\n", t.to_string())
print("\nchosen rule:", chosen)

# --- our crops: survey distance (all rules), Assaf guard (chosen rule only) ---------------------
our_answers = rules(ours)
dist = {}
for rid, ans in our_answers.items():
    d = ours.copy()
    d["predicted_genus"] = ans
    d = d[d["predicted_genus"].isin(GENERA)]
    dist[rid] = round(survey_distance(d, cfg, merges), 4)
    pav = (d["predicted_genus"] == "Pavona").mean()
    mil = (d["predicted_genus"] == "Millepora").mean()
    print(f"{rid}: survey distance {dist[rid]} | Pavona {pav:.3f} Millepora {mil:.3f} of answered")
t["survey_distance_ours"] = pd.Series(dist)

folder = new_report_folder(cfg.reports_dir, "answer_rules")
t.to_csv(folder / "rules_on_coralscapes_and_survey.csv")

if chosen is not None:
    expert = load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv")
    expert = add_orientation(expert, pd.read_parquet(cfg.manifest_path))
    land = expert[expert["orientation"] == "landscape"]
    res = {}
    for rid in ["R0", chosen]:
        d = ours.copy()
        d["group_or_genus"] = our_answers[rid]
        j = evaluate(d, land, "hard20").joined
        j = j[j["status"] == "in_set"]
        a = j["group_or_genus"]
        exact = int((a == j["expert_genus"]).sum())
        aside = int(a.isin(["not_coral", "unidentifiable"]).sum())
        res[rid] = (exact, aside, len(j) - exact - aside)
        print(f"Assaf's set, {rid}: exact {exact}, set aside {aside}, wrong {len(j) - exact - aside} of {len(j)}")
    survey_ok = chosen == "R7" or dist[chosen] <= dist["R0"]
    guard_ok = res[chosen][2] <= res["R0"][2]
    adopt = survey_ok and guard_ok
    print(f"\nchosen {chosen}: survey check {'pass' if survey_ok else 'FAIL'} "
          f"(R7 is reported only), Assaf guard {'pass' if guard_ok else 'FAIL'} -> "
          f"{'ADOPT (separate change)' if adopt else 'not adopted'}")
print("folder:", folder)
