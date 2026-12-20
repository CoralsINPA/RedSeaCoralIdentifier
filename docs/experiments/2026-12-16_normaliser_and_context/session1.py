# Colab cell (T4), after the bootstrap and config cells of notebooks/02_zero_shot.ipynb
# (BRANCH = "feat/classification"). Needs `cfg`. Design: README.md in this folder (fixed).
# Genus plan steps 2 and 3, stage 1, on CoralscapesV2's stored windows
# (<DATA_ROOT>/external_data/coralscapes_v2/): parity, then masked crops under both normalisers
# (step 2), then context squares and blurred context squares under the normaliser step 2's rule
# picks (step 3), raw and colour-matched. Resumable: encoded parts go to
# <reports>/genus_session1_parts/ (new files only); results to a new
# <reports>/genus_session1_<date>/. Optional globals: RUN_BLURRED (default True; the blurred variant
# is encoded last, after step 3's verdict is saved, and may be dropped if the session runs short),
# PARITY_POST_HOC (default False: the original parity bars; True: the lead's post-hoc rule of
# 2026-12-20, README), and for the dry run ENC, V2_STORE, N_PARITY.
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from coralid.batch import ResumableRun
from coralid.coralscapes import decode_window, match_colour
from coralid.crops import context_square_window, fill_square, masked_crop
from coralid.encoders import load_encoder
from coralid.explore.head import blurred_crop  # experiment script: allowed (not a pipeline module)
from coralid.genera import load_genera
from coralid.logit_adjust import logits, softmax
from coralid.masks import encode_mask
from coralid.plan_metrics import (
    EXPECTED_K1_CLASSES,
    K1_GAIN_STEP_3,
    K1_GAIN_STEPS_1_2,
    coralscapes_answers,
    k1_right_share,
    k2_class_change,
    k3_precision,
    k4_unnamed,
    mean_top_probability,
    stage1_verdict,
)
from coralid.reports import new_report_folder
from coralid.zero_shot import build_text_features, l2_normalize

SEED, CHUNK, BATCH = 20261216, 250, 128
N_PARITY = globals().get("N_PARITY", 50)
PARITY_MIN_SAME, PARITY_MIN_COS = 0.90, 0.95  # fixed in the README before the run
PARITY_TIE_MARGIN = 0.10  # post hoc (PARITY_POST_HOC = True), fixed 2026-12-20 before it ran
# colour statistics of 2026-12-15 (score_coralscapes.py log; mean row, spread row; RGB)
CS_STATS = np.array([[93.4, 126.2, 107.7], [50.7, 48.4, 46.5]], np.float32)
OUR_STATS = np.array([[134.7, 133.9, 110.6], [55.5, 52.1, 48.2]], np.float32)

g = load_genera()
zs, crops = cfg.zero_shot, cfg.crops
HARD20 = g.genera(zs.label_set)
store_dir = Path(globals().get("V2_STORE") or cfg.data_root / "external_data" / "coralscapes_v2")
v2_dir = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
parts_dir = cfg.reports_dir / "genus_session1_parts"
parts_dir.mkdir(parents=True, exist_ok=True)

enc = {"openai": globals().get("ENC") or load_encoder(zs.model)}
enc["reefnet"] = enc["openai"].renormalised("reefnet")
text = build_text_features(enc["openai"], zs.label_set, zs.prompt_format, zs.prompt_set)

store = pd.concat([pd.read_parquet(p) for p in sorted(store_dir.glob("regions_*.parquet"))])
store = store.set_index("region_id").sort_index()
stored = {c: pd.read_parquet(v2_dir / f"predictions_{c}.parquet").set_index("coral_id") for c in ("raw", "matched")}
with np.load(v2_dir / "bioclip_features_raw.npz") as f:
    stored_X = pd.DataFrame(f["X"], index=f["region"])
regions = [int(r) for r in stored["raw"].index if r in store.index]
print(f"{len(store)} stored windows, {len(stored['raw'])} stored predictions, {len(regions)} in both")


def cut(region_id, variant, colour):
    """One crop of a region from its stored window; None if it cannot be cut."""
    s = store.loc[region_id]
    img, mask = decode_window(s["jpeg"], s["mask_png"])
    if colour == "matched":
        img = match_colour(img, CS_STATS, OUR_STATS)
    bbox = [float(v) for v in s["bbox_window"]]
    if variant == "masked":
        return masked_crop(img, bbox, encode_mask(mask), crops.padding_pct, crops.background, crops.min_visible)
    win = context_square_window(bbox)
    x1, y1, x2, y2 = win.inside(img.shape)
    if variant == "context":
        return fill_square(img[y1:y2, x1:x2], win, img.shape)
    if variant == "blurred":
        inside = blurred_crop(img, [x1, y1, x2 - x1, y2 - y1], encode_mask(mask), padding_pct=0.0)
        return fill_square(inside, win, img.shape)
    raise ValueError(variant)


def encode(items, e, square):
    pre = e.preprocess_square if square else e.preprocess
    batch = [pre(Image.fromarray(x)) for x in items]
    X = [e.encode_images(batch[i:i + BATCH]) for i in range(0, len(batch), BATCH)]
    return l2_normalize(np.vstack(X))


# --- 1. parity: masked crop, OpenAI normaliser, raw colours, against the stored features ---------
rng = np.random.default_rng(SEED)
pick = sorted(rng.choice(regions, min(N_PARITY, len(regions)), replace=False).tolist())
crops_p = [cut(r, "masked", "raw") for r in pick]
ok = [r for r, c in zip(pick, crops_p, strict=True) if c is not None]
Xp = encode([c for c in crops_p if c is not None], enc["openai"], False)
cos = np.sum(Xp * l2_normalize(stored_X.loc[ok].to_numpy()), axis=1)
top_new = coralscapes_answers(softmax(logits(Xp, text, zs.logit_scale)), HARD20, g.merges)["predicted_genus"]
same = float((top_new.to_numpy() == stored["raw"].loc[ok, "predicted_genus"].to_numpy()).mean())
print(f"parity on {len(ok)} regions: same top genus {same:.3f}, cosine median {np.median(cos):.4f} min {cos.min():.4f}")
# the flips, beside the stored top two genera and their margin (merged probabilities)
GENERA = [x for x in HARD20 if x not in g.merges]
sp = stored["raw"].loc[ok, GENERA]
order = np.argsort(-sp.to_numpy(), axis=1)
top1 = np.array(GENERA)[order[:, 0]]
top2 = np.array(GENERA)[order[:, 1]]
margin = np.take_along_axis(sp.to_numpy(), order[:, :2], axis=1) @ np.array([1.0, -1.0])
flips = pd.DataFrame({"region": ok, "stored_top": top1, "stored_second": top2, "stored_margin": margin,
                      "new_top": top_new.to_numpy(), "cosine": cos})
flips = flips[flips["stored_top"] != flips["new_top"]]
print("flipped regions:\n", flips.round(3).to_string(index=False))
print(f"stored margin, all {len(ok)} parity regions: median {np.median(margin):.3f}")
coin_flips = bool(len(flips)) and bool(
    ((flips["stored_margin"] < PARITY_TIE_MARGIN) & (flips["new_top"] == flips["stored_second"])).all())
if globals().get("PARITY_POST_HOC"):
    # post hoc, fixed 2026-12-20 before this check ran (README): continue only if the embeddings
    # match and every flip is a near-tie that went to the stored runner-up
    ok_parity = np.median(cos) >= PARITY_MIN_COS and (same >= PARITY_MIN_SAME or coin_flips)
    print("post-hoc parity rule:", "PASSED" if ok_parity else "FAILED", f"(all flips near-ties to the runner-up: {coin_flips})")
    if not ok_parity:
        raise SystemExit("STOP: post-hoc parity failed (the rule is in the README); nothing else run")
elif same < PARITY_MIN_SAME or np.median(cos) < PARITY_MIN_COS:
    raise SystemExit("STOP: parity failed (the bars are in the README); nothing else run")

# --- 2. encode: masked under both normalisers, then the step-3 crops under the chosen one --------
def run_variants(variants):
    """variants: name -> (crop variant, colour, normaliser). Resumable per chunk of regions."""
    runs = {v: ResumableRun(parts_dir, v, flush_every=1) for v in variants}
    chunks = [regions[i:i + CHUNK] for i in range(0, len(regions), CHUNK)]
    for k, chunk in enumerate(chunks):
        key = f"chunk{k:04d}"
        todo = [v for v in variants if key not in runs[v].done]
        for v in todo:
            variant, colour, norm = variants[v]
            cut_ok, items = [], []
            for r in chunk:
                c = cut(r, variant, colour)
                if c is not None:
                    cut_ok.append(r)
                    items.append(c)
            if not items:
                runs[v].add(key, None)
                continue
            rows = pd.DataFrame({"image_name": key, "coral_id": cut_ok})
            runs[v].add(key, rows, encode(items, enc[norm], variant != "masked"))
        if todo and k % 10 == 0:
            print(f"chunk {k + 1}/{len(chunks)} done: {todo}")
    out = {}
    for v, run in runs.items():
        rows, X = run.merge()
        out[v] = pd.DataFrame(X, index=rows["coral_id"].astype(int).to_numpy())
    return out


variants = {f"masked_{n}_{c}": ("masked", c, n) for n in ("openai", "reefnet") for c in ("raw", "matched")}
feats = run_variants(variants)


def score_variant(X, colour):
    idx = X.index
    probs = softmax(logits(X.to_numpy(), text, zs.logit_scale))
    ans = coralscapes_answers(probs, HARD20, g.merges)
    cls = stored[colour].loc[idx, "cs_class"].reset_index(drop=True)
    k1, k1m = k1_right_share(ans["predicted_genus"], cls)
    if tuple(k1.index) != EXPECTED_K1_CLASSES:
        raise SystemExit(f"STOP: K1 classes {list(k1.index)} differ from the plan's")
    k3, k3m = k3_precision(ans["predicted_genus"], cls)
    return {"k1": k1, "K1": k1m, "k3": k3, "K3": k3m, "k4": k4_unnamed(ans["predicted_genus"], cls),
            "K10": mean_top_probability(ans["confidence"]), "n": len(idx)}


def compare(new, base, min_gain):
    k2, holds = k2_class_change(base["k1"], new["k1"])
    return stage1_verdict(base["K1"], new["K1"], holds, base["K3"], new["K3"], min_gain), k2


def common(names):
    keep = set.intersection(*[set(feats[n].index) for n in names])
    for n in names:
        feats[n] = feats[n].loc[sorted(keep)]


common(list(variants))  # one region set for every comparison
scores, verdicts, k2s = {}, {}, {}
# today as stored (full frames, 2026-12-15), for reference; the comparisons use the windows
scores["stored_masked_openai_raw"] = score_variant(stored_X.loc[feats["masked_openai_raw"].index], "raw")
for name in variants:
    scores[name] = score_variant(feats[name], name.rsplit("_", 1)[1])
for c in ("raw", "matched"):
    verdicts[f"step2_{c}"], k2s[f"step2_{c}"] = compare(scores[f"masked_reefnet_{c}"], scores[f"masked_openai_{c}"], K1_GAIN_STEPS_1_2)
step2_passed = bool(verdicts["step2_raw"]["passed"])
chosen = "reefnet" if step2_passed else "openai"
print("STEP 2 stage 1 (raw):", "PASSED" if step2_passed else "FAILED", "| step 3 uses the", chosen, "normaliser")

ctx_variants = {f"context_{chosen}_{c}": ("context", c, chosen) for c in ("raw", "matched")}
feats.update(run_variants(ctx_variants))
base_names = [f"masked_{chosen}_{c}" for c in ("raw", "matched")]
common(base_names + list(ctx_variants))
for name in base_names + list(ctx_variants):
    scores[name] = score_variant(feats[name], name.rsplit("_", 1)[1])
for c in ("raw", "matched"):
    verdicts[f"step3_context_{c}"], k2s[f"step3_context_{c}"] = compare(
        scores[f"context_{chosen}_{c}"], scores[f"masked_{chosen}_{c}"], K1_GAIN_STEP_3)
step3_passed = bool(verdicts["step3_context_raw"]["passed"])
print("STEP 3 stage 1 (context, raw):", "PASSED" if step3_passed else "FAILED")
folder = new_report_folder(cfg.reports_dir, "genus_session1")
(folder / "verdicts_before_blurred.json").write_text(json.dumps(
    {"step2_passed": step2_passed, "normaliser": chosen, "step3_passed": step3_passed}, indent=1))

# --- 2b. the blurred variant (reported only, never chosen; last, so it can be dropped) -------------
if globals().get("RUN_BLURRED", True):
    blur_variants = {f"blurred_{chosen}_{c}": ("blurred", c, chosen) for c in ("raw", "matched")}
    feats.update(run_variants(blur_variants))
    names = base_names + list(ctx_variants) + list(blur_variants)
    common(names)  # same regions as context and masked (rescored if any region dropped)
    for name in names:
        scores[name] = score_variant(feats[name], name.rsplit("_", 1)[1])
    for c in ("raw", "matched"):
        verdicts[f"step3_blurred_{c}"], k2s[f"step3_blurred_{c}"] = compare(
            scores[f"blurred_{chosen}_{c}"], scores[f"masked_{chosen}_{c}"], K1_GAIN_STEP_3)
else:
    print("blurred variant skipped (RUN_BLURRED = False)")

# --- 3. save ---------------------------------------------------------------------------------------
summary = pd.DataFrame({n: {"n": s["n"], "K1": s["K1"], "K3": s["K3"], "K10": s["K10"]} for n, s in scores.items()}).T
summary.to_csv(folder / "stage1_scores.csv")
pd.DataFrame(verdicts).T.to_csv(folder / "stage1_verdicts.csv")
pd.concat({n: s["k1"] for n, s in scores.items()}).to_csv(folder / "stage1_K1_by_class.csv")
pd.concat({n: s["k3"] for n, s in scores.items()}).to_csv(folder / "stage1_K3_by_genus.csv")
pd.concat({n: s["k4"] for n, s in scores.items()}).to_csv(folder / "stage1_K4_unnamed.csv")
pd.concat(k2s).to_csv(folder / "stage1_K2_changes.csv")
for name, X in feats.items():
    np.savez_compressed(folder / f"features_{name}.npz", region=X.index.to_numpy(), X=X.to_numpy(np.float32))
pad = [context_square_window([float(v) for v in store.loc[r, "bbox_window"]]).padded_share(
    decode_window(store.loc[r, "jpeg"], store.loc[r, "mask_png"])[1].shape) for r in feats[f"context_{chosen}_raw"].index]
result = {"parity_same_top": same, "parity_cos_median": float(np.median(cos)), "parity_post_hoc": bool(globals().get("PARITY_POST_HOC")),
          "parity_flips": len(flips), "parity_flips_all_near_ties": coin_flips, "step2_passed": step2_passed,
          "normaliser": chosen, "step3_passed": step3_passed,
          "context_padded_share_mean": float(np.mean(pad)), "context_padded_over_1pct": float(np.mean(np.array(pad) > 0.01))}
(folder / "result.json").write_text(json.dumps(result, indent=1))
print("\nscores:\n", summary.round(4).to_string())
print("\nverdicts:\n", pd.DataFrame(verdicts).T.to_string())
print("\nK1 by class (raw):\n", pd.concat({n: s["k1"]["share"] for n, s in scores.items() if n.endswith("raw")}, axis=1).round(3).to_string())
print("\nK3 by genus (raw):\n", pd.concat({n: s["k3"]["precision"] for n, s in scores.items() if n.endswith("raw")}, axis=1).round(3).to_string())
for n, sc in scores.items():
    if sc["k3"].attrs.get("no_answers"):
        print(f"K3 {n}: no answers for {sc['k3'].attrs['no_answers']} (left out of the mean)")
print("\nresult:", result)
print("folder:", folder)
