# Colab cell, run right after the expert and mix cell (a2) of notebooks/02_zero_shot.ipynb, once
# score_margins.py has scored every crop. Uses names from earlier cells: `baseline`, `variants`,
# `mix`, `expert` (all 77 rows with orientation), `cfg`. Reports the effect of the non-coral call:
# the share of the run answered not_coral / unidentifiable / dropped per variant, the genus mix
# against the survey per variant, which predicted genera lose crops to not_coral, all 77 expert
# rows by Assaf's category, and a check that the full margin table gives the same margins as the
# audit (items.parquet) and the expert scoring (expert_scores.parquet) did. Prints everything and
# saves it as text into a new <reports>/noncoral_effect_<date>/ (nothing is overwritten).
import io

import pandas as pd

from coralid.focus import UNIDENTIFIABLE
from coralid.noncoral import NONCORAL_ABOVE, NOT_CORAL, _uids, full_margin_table
from coralid.postprocess import answered
from coralid.reports import new_report_folder

out = io.StringIO()


def say(*parts):
    print(*parts)
    print(*parts, file=out)


N = len(baseline.predictions)
say(f"crops in the run: {N}")
rows = {}
for name, pred in variants.items():
    ans = pred.get("group_or_genus", pred["predicted_genus"])
    rows[name] = {
        "rows left": len(pred),
        "not_coral": (ans == NOT_CORAL).sum() / N,
        "unidentifiable": (ans == UNIDENTIFIABLE).sum() / N,
        "dropped": (N - len(pred)) / N,
        "answered": len(answered(pred)) / N,
        "mix gap (sum of |pp|)": mix[name]["difference_pp"].abs().sum(),
        "Pavona share": mix[name].loc["Pavona", "predicted_share"],
    }
say("\nShares of the run (denominator: all crops):")
say(pd.DataFrame(rows).T.round(4).to_string())

shares = pd.DataFrame({name: m["predicted_share"] for name, m in mix.items()})
shares["survey"] = next(iter(mix.values()))["survey_share"]
say("\nGenus mix, % of answered crops (survey: Favia counted as Dipsastraea):")
say((100 * shares).round(1).sort_values("survey", ascending=False).to_string())

nc = variants.get("merged+groups+noncoral")
if nc is not None:
    t = nc.groupby("predicted_genus").agg(
        crops=("noncoral_status", "size"),
        not_coral=("noncoral_status", lambda s: int((s == NOT_CORAL).sum())),
    )
    t["share not_coral"] = t["not_coral"] / t["crops"]
    say("\nWhich predicted genera lose crops to not_coral (merged+groups predictions):")
    say(t.sort_values("crops", ascending=False).round(3).to_string())

    m = pd.Series(nc["dinovdeau_margin"].to_numpy(), index=_uids(nc).to_numpy())
    e = expert.copy()
    e["margin"] = _uids(e).map(m).to_numpy()
    e["not_coral"] = e["margin"] > NONCORAL_ABOVE
    soft = {"Cladiella", "Litophyton", "Sinularia"}
    e["category"] = e["status"].where(~e["expert_raw"].isin(soft), "soft coral")
    say("\nAll expert rows by Assaf's category: rows, scored, answered not_coral:")
    say(
        e.groupby(["orientation", "category"])
        .agg(rows=("margin", "size"), scored=("margin", "count"), not_coral=("not_coral", "sum"))
        .to_string()
    )
    hit = e[(e["status"] == "in_set") & e["not_coral"]]
    say("in-set rows answered not_coral:", ", ".join(_uids(hit)) or "none")

# the full table against the earlier scorings of the same crops
mt = full_margin_table(cfg).drop_duplicates("uid").set_index("uid")["dinovdeau_margin"]
photos = sorted(baseline.predictions["image_name"].astype(str).unique())
first = set(photos[:1100])  # the photos scored before the GPU ran out (parts 000-021)
items = pd.read_parquet(cfg.reports_dir / "coral_audit_2026-12-11" / "items.parquet")
es = pd.read_parquet(cfg.reports_dir / "dinovdeau_head_expert_2026-12-11" / "expert_scores.parquet")
es = es[es["variant"] == "masked_square"]
say("\nSame margins as before? (max |difference|, crops compared)")
for label, uid, old in (
    ("audit", items["uid"], items["dinovdeau_margin"]),
    ("expert", es["uid"], es["margin"]),
):
    d = pd.DataFrame({"uid": uid.to_numpy(), "diff": old.to_numpy() - mt.reindex(uid).to_numpy()})
    d["part"] = ["first 1,100 photos" if u.split("#")[0] in first else "resumed" for u in d["uid"]]
    for part, s in d.groupby("part")["diff"]:
        say(f"  {label:6} {part:18} max {s.abs().max():.2e} over {s.count()} of {len(s)}")

folder = new_report_folder(cfg.reports_dir, "noncoral_effect")
(folder / "summary.txt").write_text(out.getvalue())
print("Saved (a new folder):", folder)
