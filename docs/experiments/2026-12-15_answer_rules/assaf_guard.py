# Colab cell (CPU), after the setup and config cells of notebooks/02_zero_shot.ipynb. Needs `cfg`.
# The one-time check of the adopted rule (Pavona answered only at P >= 0.95, else "unidentifiable";
# decided by the lead 2026-12-15): Assaf's set scored once, without and with the rule, in the same
# run. Pass = wrong answers do not rise. Also our genus mix against the survey.
import dataclasses

import pandas as pd

from coralid.baseline import load_baseline
from coralid.evaluation import evaluate, load_expert_set
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.label_free import survey_distance
from coralid.orientation import add_orientation
from coralid.postprocess import finalize

g = load_genera()
assert g.min_confidence == {"Pavona": 0.95}, g.min_confidence
merges = dict(g.merges)
GENERA = [x for x in g.genera("hard20") if x not in merges]
raw = load_baseline(cfg).predictions
scores = full_usable_table(cfg)
versions = {
    "without rule": route_gatekeeper(finalize(raw, dataclasses.replace(g, min_confidence={})), scores),
    "with rule": route_gatekeeper(finalize(raw, g), scores),
}
expert = load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv")
expert = add_orientation(expert, pd.read_parquet(cfg.manifest_path))
land = expert[expert["orientation"] == "landscape"]
res = {}
for name, d in versions.items():
    j = evaluate(d, land, "hard20").joined
    j = j[j["status"] == "in_set"]
    a = j["group_or_genus"]
    exact = int((a == j["expert_genus"]).sum())
    aside = int(a.isin(["not_coral", "unidentifiable"]).sum())
    res[name] = exact, aside, len(j) - exact - aside
    ans = d[d["group_or_genus"].isin(GENERA)].assign(predicted_genus=lambda x: x["group_or_genus"])
    print(f"{name}: Assaf's set exact {exact}, set aside {aside}, wrong {res[name][2]} of {len(j)} | "
          f"our answers {len(ans)}, Pavona {(ans['predicted_genus'] == 'Pavona').mean():.3%}, "
          f"survey distance {survey_distance(ans, cfg, merges):.4f}")
    if name == "with rule":
        changed = j[versions["without rule"].set_index(["image_name", "coral_id"]).loc[
            list(zip(j["image_name"], j["coral_id"])), "group_or_genus"].to_numpy() != a.to_numpy()]
        print("Assaf rows changed by the rule:\n", changed[["image_name", "coral_id", "expert_genus", "group_or_genus"]].to_string())
ok = res["with rule"][2] <= res["without rule"][2]
print("\nguard (wrong answers do not rise):", "PASS" if ok else "FAIL")
