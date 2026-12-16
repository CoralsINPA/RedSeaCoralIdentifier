# Colab cell (CPU), after the bootstrap and config cells of notebooks/explore/genus_plan.ipynb
# (BRANCH = "feat/classification"). Needs `cfg`. Design: README.md in this folder (fixed).
# Genus plan side check S1: crops kept although a larger mask containing them was removed by the
# containment filter ("fragments"). Reads the manifest, the mask JSONs of the photos that had a
# containment removal, today's predictions and the gatekeeper's stored table. Writes one new
# folder <reports>/fragments_<date>/.
import json

import pandas as pd

from coralid.baseline import load_baseline
from coralid.filters import fragment_parents
from coralid.gatekeeper import full_usable_table, route_gatekeeper
from coralid.genera import load_genera
from coralid.manifest import read_manifest
from coralid.masks import json_name_for, load_mask_json
from coralid.plan_metrics import mix_distance
from coralid.postprocess import finalize
from coralid.reports import new_report_folder

SHARE_MIN, DIST_MIN = 0.15, 0.10  # the plan's rule, fixed
g = load_genera()
GENERA = [x for x in g.genera(cfg.zero_shot.label_set) if x not in g.merges]
man = read_manifest(cfg.manifest_path)
kept = man[man["keep"].astype(bool)]
removed = man[man["reject_reason"] == "containment"]
print(f"manifest: {len(man)} masks, {len(kept)} kept, {len(removed)} removed by containment")

# --- every kept mask inside a removed larger one (exact, from the RLEs) ------------------------
rows = []
photos = sorted(set(removed["image_name"]) & set(kept["image_name"]))
for k, name in enumerate(photos):
    mf = load_mask_json(cfg.json_dir / json_name_for(name))
    ids_k = kept.loc[kept["image_name"] == name, "coral_id"].astype(int).tolist()
    ids_r = removed.loc[removed["image_name"] == name, "coral_id"].astype(int).tolist()
    for cid, parents in fragment_parents(mf.annotations, ids_k, ids_r, cfg.filters.containment_thresh).items():
        if parents:
            rows.append({"uid": f"{name}#{cid}", "parents": json.dumps(parents)})
    if k % 200 == 0:
        print(f"photo {k + 1}/{len(photos)}")
frag = pd.DataFrame(rows, columns=["uid", "parents"])
first = set(removed["image_name"] + "#" + removed["contained_by_smaller"].astype("Int64").astype(str))

# --- today's answers (gatekeeper and rules as adopted) -----------------------------------------
t = route_gatekeeper(finalize(load_baseline(cfg).predictions, g), full_usable_table(cfg))
t["uid"] = t["image_name"].astype(str) + "#" + t["coral_id"].astype(int).astype(str)
t["fragment"] = t["uid"].isin(set(frag["uid"]))
t["fragment_first_causer"] = t["uid"].isin(first)
t["genus_answer"] = t["group_or_genus"].isin(GENERA)
ans = t[t["genus_answer"]]
f, rest = ans[ans["fragment"]], ans[~ans["fragment"]]
share = len(f) / len(ans)
dist = mix_distance(f["group_or_genus"], rest["group_or_genus"], GENERA)
design_next = share >= SHARE_MIN and dist >= DIST_MIN

summary = {
    "kept_crops": len(t), "fragments_all_kept": int(t["fragment"].sum()),
    "gatekeeper_answered": int((t["gate_status"] == "answer").sum()),
    "fragments_answered": int((t["fragment"] & (t["gate_status"] == "answer")).sum()),
    "genus_answers": len(ans), "fragments_genus_answers": len(f), "share": share,
    "mix_distance_fragments_vs_rest": dist,
    "share_first_causer_definition": float(ans["fragment_first_causer"].mean()),
    "median_confidence_fragments": float(f["confidence"].median()),
    "median_confidence_rest": float(rest["confidence"].median()),
    "median_p_not_usable_fragments": float(f["p_not_usable"].median()),
    "median_p_not_usable_rest": float(rest["p_not_usable"].median()),
    "set_aside_share_fragments": float(1 - t.loc[t["fragment"], "genus_answer"].mean()),
    "set_aside_share_rest": float(1 - t.loc[~t["fragment"], "genus_answer"].mean()),
    "rule": f"share >= {SHARE_MIN} and distance >= {DIST_MIN}",
    "design_keep_larger_variant": bool(design_next),
}
mix = pd.DataFrame({
    "fragments": f["group_or_genus"].value_counts(normalize=True),
    "rest": rest["group_or_genus"].value_counts(normalize=True),
}).reindex(GENERA).fillna(0).round(4)
mix["difference_pp"] = (100 * (mix["fragments"] - mix["rest"])).round(1)
mix["fragment_share_of_genus"] = (
    f["group_or_genus"].value_counts() / ans["group_or_genus"].value_counts()
).reindex(GENERA).round(3)

folder = new_report_folder(cfg.reports_dir, "fragments")
frag.to_csv(folder / "fragments.csv", index=False)
mix.to_csv(folder / "genus_mix_fragments_vs_rest.csv")
(folder / "summary.json").write_text(json.dumps(summary, indent=1))
print("\nsummary:", json.dumps(summary, indent=1))
print("\ngenus mix, fragments vs the rest (genus answers):\n", mix.sort_values("difference_pp").to_string())
print("\nS1 verdict:", "design a 'keep the larger mask' variant" if design_next else "record and stop (rule not met)")
print("folder:", folder)
