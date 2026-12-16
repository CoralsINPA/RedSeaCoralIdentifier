# Colab cell (CPU), after c_on_ours.py ran. Needs `cfg`. Step R3 (amended 2026-12-16): each override
# rule of candidate C is judged ONCE on Assaf's expert set (landscape rows). Refuses to run twice.
# For each rule alone (on top of today's pipeline): fixed = rows not right today and right with the
# rule; broken = rows right today and not right with the rule. "Right": an in-set row whose answer is
# the expert's genus; an out-of-set (soft coral) row whose answer is not_coral. A rule is kept only if
# fixed > broken (no change on the set = no evidence = not kept). Then, with the kept rules together,
# the in-set rows must have at most 15 wrong answers (today 15), else none is kept. The soft-coral
# rule also needs the lead's soft check (soft_check_answers.csv): at least 75% of her decided answers
# not "hard coral"; that part is scored by score_soft_check.py.
import json

import numpy as np
import pandas as pd

from coralid.coralscapes_hint import CHANGING
from coralid.evaluation import IN_SET, OUT_OF_SET, evaluate, load_expert_set
from coralid.orientation import add_orientation

folder = cfg.reports_dir / "coralscapes_classifier_2026-12-15"
done = folder / "assaf_rules.json"
if done.exists():
    raise FileExistsError(f"{done} exists: Assaf's set was already scored once for the rules")
ans = pd.read_parquet(folder / "C_on_ours_answers.parquet")
expert = add_orientation(load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv"), pd.read_parquet(cfg.manifest_path))
land = expert[expert["orientation"] == "landscape"]


def answers(kept):
    use = (ans["answer_source"] == "coralscapes") & ans["cs_label"].isin(list(kept))
    return ans.assign(group_or_genus=np.where(use, ans["group_or_genus"], ans["today"]))


def joined(kept):
    d = answers(kept)
    j = evaluate(d.assign(predicted_genus=d["group_or_genus"]), land, "hard20").joined
    j = j[j["status"].isin([IN_SET, OUT_OF_SET])].copy()
    j["right"] = np.where(j["status"] == IN_SET, j["group_or_genus"] == j["expert_genus"], j["group_or_genus"] == "not_coral")
    return j.set_index(["image_name", "coral_id"])


base = joined([])
rows = []
for rule in CHANGING:
    j = joined([rule])
    ch = j["group_or_genus"] != base["group_or_genus"]
    fixed = int((ch & ~base["right"] & j["right"]).sum())
    broken = int((ch & base["right"] & ~j["right"]).sum())
    detail = "; ".join(f"{k[0]}#{k[1]}: {base.loc[k, 'group_or_genus']} -> {j.loc[k, 'group_or_genus']} (expert {base.loc[k, 'expert_genus'] if pd.notna(base.loc[k, 'expert_genus']) else base.loc[k, 'status']})"
                       for k in j.index[ch])
    rows.append({"rule": rule, "changed": int(ch.sum()), "fixed": fixed, "broken": broken,
                 "kept": fixed > broken, "changes": detail})
t = pd.DataFrame(rows)
print("Each rule alone on Assaf's set (landscape rows; in-set and soft-coral rows):\n", t.drop(columns="changes").to_string(index=False))
print("\nchanges:\n" + "\n".join(f"  {r.rule}: {r.changes}" for r in t.itertuples() if r.changes))
kept = list(t.loc[t["kept"], "rule"])


def counts(j):
    s = j[j["status"] == IN_SET]
    exact = int((s["group_or_genus"] == s["expert_genus"]).sum())
    aside = int(s["group_or_genus"].isin(["not_coral", "unidentifiable"]).sum())
    return exact, aside, len(s) - exact - aside


c0, c1 = counts(base), counts(joined(kept))
ok = c1[2] <= 15
print(f"\nin-set rows: today exact {c0[0]}, set aside {c0[1]}, wrong {c0[2]} of {sum(c0)}; "
      f"with the kept rules {kept}: exact {c1[0]}, set aside {c1[1]}, wrong {c1[2]} -> {'PASS' if ok else 'FAIL: none kept'}")
final = kept if ok else []
print("RULES KEPT:", final, "(the soft-coral rule, if listed, still needs the lead's soft check)")
t.to_csv(folder / "assaf_rules.csv", index=False)
json.dump({"kept_before_total_check": kept, "today": c0, "with_kept": c1, "total_check": ok, "kept": final},
          open(done, "w"), indent=1)
