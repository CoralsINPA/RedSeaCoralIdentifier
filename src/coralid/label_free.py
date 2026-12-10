"""Label-free round 3 (2026-12-10): choose a prompt set and check the non-coral gate.

No new labels and no Al-Wajh (ReefNet withdrew it on 2026-11-14). A prompt set is chosen by one
rule fixed in advance: the smallest distance between its genus mix and the survey counts, and only
if it beats `taxonomy_v1`. The expert set is reported as an untouched test (rows fixed and broken),
never used to choose. The gate is checked on the DinoVdeau clusters (8: substrate, 14: giant
clams) and on the expert rows by status (in-set hard corals should stay, soft corals and
unidentifiable crops may go).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd

from coralid.baseline import baseline_paths, rescore
from coralid.config import Config
from coralid.encoders import load_encoder
from coralid.evaluation import evaluate, load_expert_set
from coralid.gate import OTHER, apply_gate, distractor_features, p_other
from coralid.genera import load_genera
from coralid.manifest import read_manifest
from coralid.orientation import add_orientation
from coralid.postprocess import finalize, fixed_and_broken, grouped_accuracy
from coralid.predictions import distribution_vs_ground_truth
from coralid.reports import new_report_folder
from coralid.zero_shot import build_text_features, load_embeddings

NON_CORAL_CLUSTERS = {8: "substrate", 14: "giant clams"}  # DinoVdeau K-Means, viewed 2026-10-14


def survey_distance(predictions: pd.DataFrame, cfg: Config, merges: dict[str, str]) -> float:
    """Total variation distance between the predicted genus mix and the survey's (0 to 1)."""
    mix = distribution_vs_ground_truth(
        predictions, cfg.ground_truth_path, cfg.zero_shot.label_set, merges
    )
    return float(0.5 * (mix["predicted_share"] - mix["survey_share"]).abs().sum())


def with_prompt_set(cfg: Config, name: str) -> Config:
    return replace(cfg, zero_shot=replace(cfg.zero_shot, prompt_set=name))


def prompt_set_predictions(cfg: Config, names: list[str], encoder=None) -> dict[str, pd.DataFrame]:
    """Each prompt set's predictions: read if saved, else `rescore` (writes a new file, CPU)."""
    out = {}
    for name in names:
        path = baseline_paths(with_prompt_set(cfg, name)).predictions
        out[name] = (
            pd.read_parquet(path)
            if path.exists()
            else rescore(with_prompt_set(cfg, name), encoder=encoder)
        )
    return out


def round3_report(
    cfg: Config, names: list[str], clusters_path: str | Path, encoder=None
) -> dict[str, pd.DataFrame]:
    """Compare prompt sets, apply the gate to the chosen one, save the tables to a new folder."""
    g = load_genera()
    encoder = encoder or load_encoder(cfg.zero_shot.model)
    preds = prompt_set_predictions(cfg, names, encoder)
    reference = names[0]
    expert = add_orientation(
        load_expert_set(cfg.run_dir / "assaf_expert_test_set.csv", cfg.zero_shot.label_set),
        read_manifest(cfg.manifest_path),
    )
    landscape = expert[expert["orientation"] == "landscape"]
    final = {n: finalize(p, g) for n, p in preds.items()}
    joined = {n: evaluate(p, landscape, cfg.zero_shot.label_set).joined for n, p in final.items()}
    sets = pd.DataFrame({n: grouped_accuracy(j, g.groups) for n, j in joined.items()}).T
    sets["survey_distance"] = [survey_distance(p, cfg, g.merges) for p in preds.values()]
    changes = {n: fixed_and_broken(joined[reference], j, g.groups) for n, j in joined.items()}
    sets["fixed"] = [int((c["change"] == "fixed").sum()) for c in changes.values()]
    sets["broken"] = [int((c["change"] == "broken").sum()) for c in changes.values()]
    best = sets["survey_distance"].idxmin()
    chosen = (
        best
        if sets.loc[best, "survey_distance"] < sets.loc[reference, "survey_distance"]
        else reference
    )
    sets["chosen"] = sets.index == chosen

    # the gate on the chosen set
    uids, X = load_embeddings(baseline_paths(cfg).features)
    zs = cfg.zero_shot
    genus_text = build_text_features(encoder, zs.label_set, zs.prompt_format, chosen)
    p = pd.Series(
        p_other(X, genus_text, distractor_features(encoder, g.distractors), zs.logit_scale),
        index=uids,
    )
    pred = final[chosen]
    key = pred["image_name"].astype(str) + "#" + pred["coral_id"].astype(int).astype(str)
    gated = apply_gate(pred, p.loc[key].to_numpy(), g.gate_threshold)
    gated["uid"] = key.to_numpy()
    clusters = pd.read_parquet(clusters_path)[["uid", "cluster"]]
    by_cluster = gated.merge(clusters, on="uid", how="left")
    by_cluster["group"] = by_cluster["cluster"].map(NON_CORAL_CLUSTERS).fillna("other clusters")
    gate = by_cluster.groupby("group")["group_or_genus"].apply(lambda s: (s == OTHER).mean())
    gate["all crops"] = float((gated["group_or_genus"] == OTHER).mean())
    rows = expert.merge(
        gated[["image_name", "coral_id", "p_other", "group_or_genus"]],
        on=["image_name", "coral_id"],
        how="left",
    )
    gate_expert = rows.groupby("status")["group_or_genus"].apply(lambda s: (s == OTHER).mean())

    tables = {
        "prompt_sets": sets,
        "fixed_and_broken": pd.concat(changes),
        "gate_share_other": gate.rename("share_other").to_frame(),
        "gate_expert_rows": gate_expert.rename("share_other").to_frame(),
        "gate_expert_detail": rows[rows["group_or_genus"] == OTHER],
    }
    folder = new_report_folder(cfg.reports_dir, "label_free_round3")
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv")
    tables["folder"] = pd.DataFrame({"folder": [str(folder)]})
    return tables
