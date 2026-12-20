# Colab cell (CPU), after the bootstrap and config cells of notebooks/02_zero_shot.ipynb
# (BRANCH = "feat/classification") and after reefnet_counts.py. Needs `cfg`.
# Design: README.md in this folder (rules copied from the genus plan, fixed before the run).
# Optional globals (the dry run sets them): ENC (an encoder; else the pipeline's BioCLIP on CPU),
# COUNTS_CSV (else the newest <reports>/reefnet_counts_*/reefnet_train_counts.csv),
# V2_DIR (else <reports>/bioclip_on_coralscapes_2026-12-15).
# Reads stored features only; writes one new folder <reports>/genus_step1_logit_adjust_<date>/.
import json

import numpy as np
import pandas as pd

from coralid.baseline import load_baseline
from coralid.encoders import load_encoder
from coralid.gatekeeper import full_usable_table
from coralid.genera import load_genera
from coralid.logit_adjust import REPORTED_SCALE, SCALE, adjusted_probs, genus_offsets, logits
from coralid.plan_metrics import (
    EXPECTED_K1_CLASSES,
    K1_GAIN_STEPS_1_2,
    K9_PAVONA_LOOK,
    churn,
    coralscapes_answers,
    eilat_table,
    genus_answers,
    k1_right_share,
    k2_class_change,
    k3_precision,
    k4_unnamed,
    k7_sample,
    k9_shares,
    mean_top_probability,
    stage1_verdict,
    stage2_verdict,
    survey_distance_of,
)
from coralid.postprocess import merge_genera
from coralid.reports import new_report_folder
from coralid.zero_shot import build_text_features

PARITY_MIN = 0.999  # share of stored top genera the re-scoring must reproduce, else stop

g = load_genera()
zs = cfg.zero_shot
HARD20 = g.genera(zs.label_set)
GENERA = [x for x in HARD20 if x not in g.merges]
enc = globals().get("ENC") or load_encoder(zs.model, device="cpu")
text = build_text_features(enc, zs.label_set, zs.prompt_format, zs.prompt_set)

counts_csv = globals().get("COUNTS_CSV") or sorted(
    cfg.reports_dir.glob("reefnet_counts_*/reefnet_train_counts.csv")
)[-1]
counts = pd.read_csv(counts_csv, index_col="genus")["train"]
offsets = genus_offsets(counts.to_dict(), HARD20, g.merges)
print("counts from", counts_csv)
print("offsets (log share):", offsets.round(3).to_dict())
SCALES = {"today": 0.0, "scale 1 (decides)": SCALE, "scale 0.5 (reported)": REPORTED_SCALE}
folder = new_report_folder(cfg.reports_dir, "genus_step1_logit_adjust")
offsets.rename("offset").to_csv(folder / "offsets.csv")

def _keyed_answer(t):
    key = t["image_name"].astype(str) + "#" + t["coral_id"].astype(int).astype(str)
    return pd.Series(t["group_or_genus"].to_numpy(), index=key)


# --- stage 1: CoralscapesV2, stored features ----------------------------------------------------
v2_dir = globals().get("V2_DIR") or cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
stage1, k1_tables, k3_tables, k4_tables = {}, {}, {}, {}
for colour in ("raw", "matched"):
    stored = pd.read_parquet(v2_dir / f"predictions_{colour}.parquet").reset_index(drop=True)
    with np.load(v2_dir / f"bioclip_features_{colour}.npz") as f:
        region, X = f["region"], f["X"]
    if not np.array_equal(region, stored["coral_id"].to_numpy()):
        raise SystemExit(f"STOP: {colour} features and predictions are not row-aligned")
    lg = logits(X, text, zs.logit_scale)
    for name, s in SCALES.items():
        probs = adjusted_probs(lg, offsets, s)
        ans = coralscapes_answers(probs, HARD20, g.merges)
        if s == 0.0:
            same = float((ans["predicted_genus"] == stored["predicted_genus"]).mean())
            print(f"CoralscapesV2 {colour}: parity with stored top genus {same:.4f}")
            if same < PARITY_MIN:
                raise SystemExit(f"STOP: parity {same:.4f} < {PARITY_MIN}")
        k1, k1_mean = k1_right_share(ans["predicted_genus"], stored["cs_class"])
        if tuple(k1.index) != EXPECTED_K1_CLASSES:
            raise SystemExit(f"STOP: K1 classes {list(k1.index)} differ from the plan's")
        k3, k3_mean = k3_precision(ans["predicted_genus"], stored["cs_class"])
        k1_tables[(colour, name)], k3_tables[(colour, name)] = k1, k3
        k4_tables[(colour, name)] = k4_unnamed(ans["predicted_genus"], stored["cs_class"])
        stage1[(colour, name)] = {
            "K1": k1_mean,
            "K3": k3_mean,
            "K10": mean_top_probability(ans["confidence"]),
        }
for colour in ("raw", "matched"):
    base = k1_tables[(colour, "today")]
    for name in list(SCALES)[1:]:
        k2, holds = k2_class_change(base, k1_tables[(colour, name)])
        v = stage1_verdict(
            stage1[(colour, "today")]["K1"], stage1[(colour, name)]["K1"], holds,
            stage1[(colour, "today")]["K3"], stage1[(colour, name)]["K3"], K1_GAIN_STEPS_1_2,
        )
        stage1[(colour, name)].update(v)
        k2.to_csv(folder / f"stage1_K2_{colour}_{name.split(' (')[0].replace(' ', '')}.csv")
s1 = pd.DataFrame(stage1).T
s1.index.names = ["colour", "variant"]
s1.to_csv(folder / "stage1_summary.csv")
pd.concat(k1_tables, names=["colour", "variant"]).to_csv(folder / "stage1_K1_by_class.csv")
pd.concat(k3_tables, names=["colour", "variant"]).to_csv(folder / "stage1_K3_by_genus.csv")
pd.concat(k4_tables, names=["colour", "variant"]).to_csv(folder / "stage1_K4_unnamed.csv")
print("\nStage 1 (CoralscapesV2):\n", s1.round(4).to_string())
print("\nK1 by class (raw):\n", pd.concat({n: k1_tables[("raw", n)]["share"] for n in SCALES}, axis=1).round(3).to_string())
print("\nK3 by genus (raw):\n", pd.concat({n: k3_tables[("raw", n)]["precision"] for n in SCALES}, axis=1).round(3).to_string())
for key, t in k3_tables.items():
    if t.attrs.get("no_answers"):
        print(f"K3 {key}: no answers for {t.attrs['no_answers']} (left out of the mean)")
print("\nK4 (raw):\n", pd.concat({n: k4_tables[("raw", n)] for n in SCALES}).round(3).to_string())
passed = bool(stage1[("raw", "scale 1 (decides)")]["passed"])
print("\nSTAGE 1 (raw colours, scale 1):", "PASSED" if passed else "FAILED")

# --- stage 2: Eilat, only if stage 1 passed ------------------------------------------------------
result = {"stage1_passed": passed, "counts_csv": str(counts_csv)}
if passed or globals().get("DRY_RUN_FORCE_STAGE2"):  # the flag: dry run only
    base = load_baseline(cfg)
    meta = base.predictions.copy()
    meta.index = meta["image_name"].astype(str) + "#" + meta["coral_id"].astype(int).astype(str)
    meta = meta.loc[base.uids].reset_index(drop=True)
    usable = full_usable_table(cfg)
    if usable is None:
        raise SystemExit("STOP: the gatekeeper's score table is missing")
    lg = logits(base.features, text, zs.logit_scale)
    tables, stage2 = {}, {}
    for name, s in SCALES.items():
        probs = adjusted_probs(lg, offsets, s)
        t = eilat_table(meta, probs, HARD20, usable, g)
        tables[name] = t
        if s == 0.0:
            stored = merge_genera(meta, g.merges)["predicted_genus"]
            same = float((t["predicted_genus"].to_numpy() == stored.to_numpy()).mean())
            print(f"Eilat: parity with the stored baseline's top genus {same:.4f}")
            if same < PARITY_MIN:
                raise SystemExit(f"STOP: parity {same:.4f} < {PARITY_MIN}")
            print("gatekeeper answers:", int((t["gate_status"] == "answer").sum()),
                  "| genus answers:", len(genus_answers(t, GENERA)))
        k9 = k9_shares(t, GENERA)
        stage2[name] = {
            "genus_answers": k9["n"],
            "K5": survey_distance_of(t, GENERA, cfg.ground_truth_path, zs.label_set, g.merges),
            "K9_pavona": k9["pavona_share"],
            "K9_close_calls": k9["close_call_rate"],
            "K10": float(t.loc[t["gate_status"] == "answer", "confidence"].mean()),
        }
    for name in list(SCALES)[1:]:
        c = churn(tables["today"], tables[name], GENERA)
        stage2[name].update({"K6": c["share"], "changed": c["changed"],
                             "newly_answered": c["newly_answered"],
                             "K7_trigger_share": c["trigger_share"]})
        v = stage2_verdict(stage2["today"]["K5"], stage2[name]["K5"], c["share"],
                           trigger_share=c["trigger_share"])
        stage2[name].update(v)
        stage2[name]["K9_look"] = stage2[name]["K9_pavona"] > K9_PAVONA_LOOK
        tag = name.split(" (")[0].replace(" ", "")
        c["from_to"].to_csv(folder / f"stage2_K6_from_to_{tag}.csv", index=False)
        if name.startswith("scale 1"):
            pd.DataFrame({"uid": c["changed_uids"],
                          "before": _keyed_answer(tables["today"]).loc[c["changed_uids"]].to_numpy(),
                          "after": _keyed_answer(tables[name]).loc[c["changed_uids"]].to_numpy()}
                         ).to_csv(folder / "stage2_changed.csv", index=False)
            sample = k7_sample(c["changed_uids"])
            pd.Series(sample, name="uid").to_csv(folder / "stage2_K7_sample_uids.csv", index=False)
            print("\nK6 from-to (scale 1), top 25:\n", c["from_to"].head(25).to_string(index=False))
    s2 = pd.DataFrame(stage2).T
    s2.to_csv(folder / "stage2_summary.csv")
    print("\nStage 2 (Eilat, gatekeeper frozen):\n", s2.to_string())
    # the genus mix of the deciding variant beside today's
    mix = pd.concat({n: genus_answers(t, GENERA)["group_or_genus"].value_counts(normalize=True)
                     for n, t in tables.items()}, axis=1).fillna(0).round(4)
    mix.to_csv(folder / "stage2_genus_mix.csv")
    print("\nGenus mix of answers:\n", mix.to_string())
    result["stage2_status"] = stage2["scale 1 (decides)"]["status"]
    print("\nSTAGE 2 (scale 1):", result["stage2_status"])
(folder / "result.json").write_text(json.dumps(result, indent=1))
print("folder:", folder)
