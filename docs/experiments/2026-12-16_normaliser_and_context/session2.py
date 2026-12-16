# Colab cell (T4), after the bootstrap and config cells of notebooks/02_zero_shot.ipynb
# (BRANCH = "feat/classification") and after session 1. Needs `cfg`. Design: README.md here.
# Genus plan steps 2 and 3, stage 2, on our crops, only for what passed stage 1 in session 1
# (`result.json` of the newest <reports>/genus_session1_*/, or SESSION1_FOLDER):
#   candidate B: masked crops under the ReefNet normaliser (step 2 passed);
#   candidate C: context squares under session 1's normaliser (step 3 passed).
# Only the 11,401 crops the gatekeeper answers are encoded, both crop types from one read of
# each photo. Resumable: parts in <reports>/genus_session2_parts/ (new files only). Then K5, K6,
# K9, K10 against today (stored features, same code) into a new <reports>/genus_session2_<date>/.
# Optional globals (dry run): ENC, SESSION1_FOLDER.
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from coralid.baseline import load_baseline
from coralid.batch import ResumableRun
from coralid.crops import context_square, context_square_window, masked_crop
from coralid.encoders import load_encoder
from coralid.gatekeeper import full_usable_table
from coralid.genera import load_genera
from coralid.images import load_in_mask_frame
from coralid.logit_adjust import logits, softmax
from coralid.masks import json_name_for, load_mask_json
from coralid.plan_metrics import (
    K9_PAVONA_LOOK,
    churn,
    eilat_table,
    genus_answers,
    k7_sample,
    k9_shares,
    stage2_verdict,
    survey_distance_of,
)
from coralid.reports import new_report_folder
from coralid.zero_shot import build_text_features, l2_normalize

BATCH = 128
g = load_genera()
zs, crops = cfg.zero_shot, cfg.crops
HARD20 = g.genera(zs.label_set)
GENERA = [x for x in HARD20 if x not in g.merges]
s1 = Path(globals().get("SESSION1_FOLDER") or sorted(cfg.reports_dir.glob("genus_session1_*/result.json"))[-1].parent)
res1 = json.loads((s1 / "result.json").read_text())
print("session 1:", s1.name, res1)
candidates = {}
if res1["step2_passed"]:
    candidates["B_masked_reefnet"] = ("masked", "reefnet")
if res1["step3_passed"]:
    candidates[f"C_context_{res1['normaliser']}"] = ("context", res1["normaliser"])
if globals().get("DRY_RUN_FORCE_CANDIDATES"):  # dry run only
    candidates = {"B_masked_reefnet": ("masked", "reefnet"), "C_context_openai": ("context", "openai")}
if not candidates:
    raise SystemExit("Nothing passed stage 1 in session 1: no session 2 (record and go to step 4)")
print("candidates:", candidates)

base = load_baseline(cfg)
meta = base.predictions.copy()
meta.index = meta["image_name"].astype(str) + "#" + meta["coral_id"].astype(int).astype(str)
meta = meta.loc[base.uids].reset_index(drop=True)
uids = pd.Index(base.uids)
usable = full_usable_table(cfg)
if usable is None:
    raise SystemExit("STOP: the gatekeeper's score table is missing")
text = build_text_features(globals().get("ENC") or load_encoder(zs.model, device="cpu"), zs.label_set,
                           zs.prompt_format, zs.prompt_set)
lg_today = logits(base.features, text, zs.logit_scale)
today = eilat_table(meta, softmax(lg_today), HARD20, usable, g)
answered = today["gate_status"].to_numpy() == "answer"
todo = meta[answered]
print("gatekeeper answers:", int(answered.sum()), "| genus answers today:", len(genus_answers(today, GENERA)))

# --- encode, one read per photo ------------------------------------------------------------------
enc0 = globals().get("ENC") or load_encoder(zs.model)
encs = {"openai": enc0, "reefnet": enc0.renormalised("reefnet")}
parts_dir = cfg.reports_dir / "genus_session2_parts"
parts_dir.mkdir(parents=True, exist_ok=True)
runs = {c: ResumableRun(parts_dir, c, flush_every=20) for c in candidates}
pad_share = {}
photos = sorted(todo["image_name"].unique())
for k, name in enumerate(photos):
    pending = [c for c in candidates if name not in runs[c].done]
    if not pending:
        continue
    mf = load_mask_json(cfg.json_dir / json_name_for(name))
    img = load_in_mask_frame(cfg.images_dir / name, *mf.frame)
    by = mf.by_id()
    rows = todo[todo["image_name"] == name]
    for c in pending:
        kind, norm = candidates[c]
        e = encs[norm]
        items = []
        for cid in rows["coral_id"]:
            an = by[int(cid)]
            if kind == "masked":
                x = masked_crop(img, an["bbox"], an["segmentation"], crops.padding_pct, crops.background, crops.min_visible)
                items.append(e.preprocess(Image.fromarray(x)))
            else:
                pad_share[f"{name}#{int(cid)}"] = context_square_window(an["bbox"]).padded_share(img.shape)
                items.append(e.preprocess_square(Image.fromarray(context_square(img, an["bbox"]))))
        X = l2_normalize(np.vstack([e.encode_images(items[i:i + BATCH]) for i in range(0, len(items), BATCH)]))
        runs[c].add(name, rows[["image_name", "coral_id"]].reset_index(drop=True), X)
    if k % 100 == 0:
        print(f"photo {k + 1}/{len(photos)}")

# --- stage 2 -------------------------------------------------------------------------------------
folder = new_report_folder(cfg.reports_dir, "genus_session2")
stage2 = {"today": {}}
tables = {"today": today}
for c in candidates:
    rows, X = runs[c].merge()
    key = rows["image_name"].astype(str) + "#" + rows["coral_id"].astype(int).astype(str)
    np.savez_compressed(folder / f"features_{c}.npz", uids=key.to_numpy(), X=X.astype(np.float32))
    lg = lg_today.copy()  # crops the gatekeeper sets aside keep today's scores (their answer is fixed)
    pos = uids.get_indexer(key)
    if (pos < 0).any():
        raise SystemExit(f"STOP: {c} holds crops outside the baseline")
    lg[pos] = logits(X, text, zs.logit_scale)
    if not set(np.flatnonzero(answered)) <= set(pos):
        raise SystemExit(f"STOP: {c} misses some answered crops")
    tables[c] = eilat_table(meta, softmax(lg), HARD20, usable, g)
for name, t in tables.items():
    k9 = k9_shares(t, GENERA)
    stage2[name] = {"genus_answers": k9["n"],
                    "K5": survey_distance_of(t, GENERA, cfg.ground_truth_path, zs.label_set, g.merges),
                    "K9_pavona": k9["pavona_share"], "K9_close_calls": k9["close_call_rate"],
                    "K10": float(t.loc[t["gate_status"] == "answer", "confidence"].mean())}


def keyed(t):
    return pd.Series(t["group_or_genus"].to_numpy(), index=t["image_name"].astype(str) + "#" + t["coral_id"].astype(int).astype(str))


for c in candidates:
    ch = churn(today, tables[c], GENERA)
    stage2[c].update({"K6": ch["share"], "changed": ch["changed"], "newly_answered": ch["newly_answered"],
                      "K7_trigger_share": ch["trigger_share"]})
    stage2[c].update(stage2_verdict(stage2["today"]["K5"], stage2[c]["K5"], ch["share"],
                                    trigger_share=ch["trigger_share"]))
    stage2[c]["K9_look"] = stage2[c]["K9_pavona"] > K9_PAVONA_LOOK
    sub = folder / c
    sub.mkdir()
    ch["from_to"].to_csv(sub / "stage2_K6_from_to.csv", index=False)
    pd.DataFrame({"uid": ch["changed_uids"], "before": keyed(today).loc[ch["changed_uids"]].to_numpy(),
                  "after": keyed(tables[c]).loc[ch["changed_uids"]].to_numpy()}).to_csv(sub / "stage2_changed.csv", index=False)
    pd.Series(k7_sample(ch["changed_uids"]), name="uid").to_csv(sub / "stage2_K7_sample_uids.csv", index=False)
    print(f"\n{c}: K6 from-to, top 25\n", ch["from_to"].head(25).to_string(index=False))
s2 = pd.DataFrame(stage2).T
s2.to_csv(folder / "stage2_summary.csv")
mix = pd.concat({n: genus_answers(t, GENERA)["group_or_genus"].value_counts(normalize=True) for n, t in tables.items()},
                axis=1).fillna(0).round(4)
mix.to_csv(folder / "stage2_genus_mix.csv")
result = {c: stage2[c]["status"] for c in candidates}
if pad_share:
    result["context_padded_share_mean"] = float(np.mean(list(pad_share.values())))
(folder / "result.json").write_text(json.dumps(result, indent=1))
print("\nStage 2 (Eilat, gatekeeper frozen):\n", s2.to_string())
print("\nGenus mix of answers:\n", mix.to_string())
print("\nresult:", result, "\nfolder:", folder)
