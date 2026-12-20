"""Dry run of the genus plan's Colab scripts on a synthetic data root (CPU, no Drive, no weights).

Run from the repo root: `python docs/experiments/2026-12-16_genus_plan/dry_run.py [step ...]`
(steps: `counts`, `step1`, `k7`, `session1`, `session2`; default all). It builds a small data
root in a temporary folder with the real layout (tests/run_data.py: 3 photos, 6 kept crops, a
baseline made with the fake encoder, a gatekeeper table, survey counts), synthetic CoralscapesV2
predictions, features and stored windows, and a tiny ReefNet label file, then runs each script
with `exec` exactly as the Colab cell does, with `tests.fake_encoder.FakeEncoder` as the model.
It checks that the scripts run end to end and write their files; the numbers mean nothing.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
from PIL import Image
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from coralid.baseline import run_baseline  # noqa: E402
from coralid.coralscapes import decode_window, match_colour, region_window  # noqa: E402
from coralid.crops import masked_crop  # noqa: E402
from coralid.genera import load_genera  # noqa: E402
from coralid.masks import encode_mask  # noqa: E402
from coralid.plan_metrics import GENUS_CLASS_GROUPS, UNNAMED_CLASSES  # noqa: E402
from coralid.postprocess import finalize  # noqa: E402
from coralid.zero_shot import build_text_features, l2_normalize, predictions_table, score  # noqa: E402
from tests.fake_encoder import FakeEncoder  # noqa: E402
from tests.run_data import make_run, write_expert_inputs  # noqa: E402

HERE = Path(__file__).resolve().parent
STEP1 = HERE.parent / "2026-12-16_logit_adjustment"
SESSION = HERE.parent / "2026-12-16_normaliser_and_context"


def _v2_classes(rng):
    classes = []
    for name, cls in GENUS_CLASS_GROUPS.items():
        n = 24 if name == "seriatopora" else 45
        classes += [cls[i % len(cls)] for i in range(n)]
    for cls in UNNAMED_CLASSES.values():
        classes += list(cls) * 3
    return classes


def build_root(tmp: Path):
    cfg = make_run(tmp)
    enc = FakeEncoder(dim=8)
    base = run_baseline(cfg, encoder=enc)
    write_expert_inputs(cfg, base.predictions)
    g = load_genera()
    zs = cfg.zero_shot
    # the gatekeeper's table: one crop set aside
    uids = base.uids
    p = np.where(np.arange(len(uids)) == 0, 0.99, 0.1)
    folder = cfg.reports_dir / "usable_classifier_2026-12-14"
    folder.mkdir(parents=True)
    pd.DataFrame({"uid": uids, "p_not_usable": p, "p_usable": 1 - p,
                  "p_non_usable": 0.9, "p_blurred": 0.05}).to_parquet(folder / "usable_scores.parquet")
    # CoralscapesV2 stored windows (as save_regions.py writes them)
    rng = np.random.default_rng(0)
    classes = _v2_classes(rng)
    idx = np.arange(len(classes)) * 2  # region ids need not be 0..n-1
    store = tmp / "external_data" / "coralscapes_v2"
    store.mkdir(parents=True)
    rows, windows = [], []
    for i, c in zip(idx, classes, strict=True):
        frame = rng.integers(0, 256, (120, 200, 3), dtype=np.uint8)
        frame[..., int(i) % 3] //= 3  # some colour differences between regions
        m = np.zeros((120, 200), bool)
        x0, y0 = int(rng.integers(0, 120)), int(rng.integers(0, 60))
        m[y0:y0 + 50, x0:x0 + 70] = True
        w = region_window(frame, encode_mask(m), [x0, y0, 70, 50])
        windows.append(w)
        rows.append({"region_id": int(i), "split": "train", "file": "f", "row": int(i),
                     "frame_shape": [120, 200], "class_id": 0, "class_name": c,
                     "area": int(m.sum()), "bbox": [x0, y0, 70, 50], **w})
    pd.DataFrame(rows).to_parquet(store / "regions_train.parquet")
    # CoralscapesV2: stored features and predictions (as score_coralscapes.py writes them),
    # here encoded from the stored windows so that the parity check of session 1 holds
    v2 = cfg.reports_dir / "bioclip_on_coralscapes_2026-12-15"
    v2.mkdir(parents=True)
    text = build_text_features(enc, zs.label_set, zs.prompt_format, zs.prompt_set)
    hard20 = g.genera(zs.label_set)
    cs = np.array([[93.4, 126.2, 107.7], [50.7, 48.4, 46.5]], np.float32)
    ours = np.array([[134.7, 133.9, 110.6], [55.5, 52.1, 48.2]], np.float32)
    for colour in ("raw", "matched"):
        items = []
        for w in windows:
            img, mask = decode_window(w["jpeg"], w["mask_png"])
            if colour == "matched":
                img = match_colour(img, cs, ours)
            crop = masked_crop(img, w["bbox_window"], encode_mask(mask), cfg.crops.padding_pct,
                               cfg.crops.background, cfg.crops.min_visible)
            items.append(enc.preprocess(Image.fromarray(crop)))
        X = l2_normalize(enc.encode_images(items))
        np.savez_compressed(v2 / f"bioclip_features_{colour}.npz", region=idx, X=X)
        meta = pd.DataFrame({"image_name": [f"f#{i}" for i in idx], "coral_id": idx,
                             "bbox": [[0, 0, 10, 10]] * len(idx), "area": 100})
        pr = finalize(predictions_table(meta, score(X, text, zs.logit_scale), hard20))
        pr["cs_class"], pr["split"] = classes, "train"
        pr.to_parquet(v2 / f"predictions_{colour}.parquet")
    # ReefNet labels
    names = [x for x in hard20 if x != "Millepora"]
    labels = sum(([n] * int(rng.integers(5, 300)) for n in names), []) + ["Sand"] * 10
    reef = tmp / "reefnet.csv"
    pd.DataFrame({"Sorted_ReefNet_label": labels,
                  "Train_or_Test": ["train" if i % 5 else "test" for i in range(len(labels))]}
                 ).to_csv(reef, index=False)
    return cfg, enc, reef, store


def run(path: Path, env: dict) -> dict:
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, env)  # noqa: S102 (the scripts are Colab cells; this is how Colab runs them)
    return env


def main(steps):
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cfg, enc, reef, store = build_root(tmp)
        env = {"cfg": cfg, "ENC": enc, "REEFNET_CSV": str(reef), "__name__": "__colab__"}
        if "counts" in steps:
            run(STEP1 / "reefnet_counts.py", env)
        if "step1" in steps:
            env["DRY_RUN_FORCE_STAGE2"] = True
            run(STEP1 / "run_step1.py", env)
            step_folder = sorted(cfg.reports_dir.glob("genus_step1_logit_adjust_*"))[-1]
            assert (step_folder / "stage1_summary.csv").exists()
            assert (step_folder / "stage2_summary.csv").exists()
            if "k7" in steps:
                changed = pd.read_csv(step_folder / "stage2_changed.csv")
                if changed.empty:  # the fake model changes nothing: invent changes to draw
                    uids = pd.read_parquet(
                        cfg.reports_dir / "usable_classifier_2026-12-14" / "usable_scores.parquet"
                    )["uid"]
                    changed = pd.DataFrame({"uid": uids, "before": "Porites", "after": "Acropora"})
                    changed.to_csv(step_folder / "stage2_changed.csv", index=False)
                    changed[["uid"]].to_csv(step_folder / "stage2_K7_sample_uids.csv", index=False)
                run(HERE / "k7_sheet.py", {**env, "STEP_FOLDER": step_folder})
                assert cv2.imread(str(step_folder / "K7_sheet.jpg")) is not None
        if "s1" in steps:
            run(HERE.parent / "2026-12-16_fragments" / "s1_fragments.py", env)
            assert sorted(cfg.reports_dir.glob("fragments_*/summary.json"))
        if "session1" in steps:
            assert store == cfg.data_root / "external_data" / "coralscapes_v2", store
            run(SESSION / "session1.py", {**env, "N_PARITY": 10})  # the store found as in Colab
            parts = sorted((cfg.reports_dir / "genus_session1_parts").iterdir())
            run(SESSION / "session1.py", {**env, "V2_STORE": store, "N_PARITY": 10})  # resumes
            assert sorted((cfg.reports_dir / "genus_session1_parts").iterdir()) == parts
            run(SESSION / "session1.py", {**env, "N_PARITY": 10, "PARITY_POST_HOC": True})
        if "session2" in steps:
            env2 = {**env, "DRY_RUN_FORCE_CANDIDATES": True}
            run(SESSION / "session2.py", env2)
            run(SESSION / "session2.py", env2)  # resumes: nothing encoded again
            s2 = sorted(cfg.reports_dir.glob("genus_session2_*/result.json"))[-1].parent
            assert (s2 / "B_masked_reefnet" / "stage2_changed.csv").exists()
            run(HERE / "k7_sheet.py", {**env, "STEP_FOLDER": s2 / "C_context_openai"}) if len(
                pd.read_csv(s2 / "C_context_openai" / "stage2_changed.csv")
            ) else print("dry run: session 2 changed nothing, no K7 sheet")
        print("\nDRY RUN OK:", ", ".join(steps))


if __name__ == "__main__":
    main(sys.argv[1:] or ["counts", "step1", "k7", "s1", "session1", "session2"])
