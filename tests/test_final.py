import json

import numpy as np
import pandas as pd
import pytest

from coralid.baseline import run_baseline
from coralid.final import (
    TABLE_COLUMNS,
    final_summary,
    final_table,
    genus_mix,
    per_photo_counts,
    write_final,
)
from coralid.genera import load_genera
from tests.fake_encoder import FakeEncoder
from tests.run_data import make_run

G = load_genera()
HARD20 = G.genera("hard20")


def _preds(names, p=0.9):
    probs = np.full((len(names), len(HARD20)), (1 - p) / (len(HARD20) - 1), np.float32)
    for i, n in enumerate(names):
        probs[i, HARD20.index(n)] = p
    table = pd.DataFrame(probs, columns=HARD20)
    table.insert(0, "image_name", [f"IMG_{i // 2}.JPG" for i in range(len(names))])
    table.insert(1, "coral_id", range(len(names)))
    table.insert(2, "bbox", [[0, 0, 10, 10]] * len(names))
    table.insert(3, "area", 100)
    table["predicted_genus"] = names
    table["confidence"] = p
    return table


def _scores(n, not_usable=(), blurred=()):
    rows = []
    for i in range(n):
        uid = f"IMG_{i // 2}.JPG#{i}"
        if i in not_usable:
            rows.append((uid, 0.99, 0.9, 0.05))
        elif i in blurred:
            rows.append((uid, 0.99, 0.2, 0.75))
        else:
            rows.append((uid, 0.1, 0.05, 0.05))
    return pd.DataFrame(rows, columns=["uid", "p_not_usable", "p_non_usable", "p_blurred"])


def test_final_table_applies_every_adopted_rule_in_order():
    names = ["Porites", "Favia", "Pavona", "Montipora", "Acropora", "Stylophora"]
    preds = _preds(names, p=0.9)
    t = final_table(preds, _scores(6, not_usable={4}, blurred={5}), G)
    assert list(t.columns) == TABLE_COLUMNS
    assert t["answer"].tolist() == [
        "Porites",
        "Dipsastraea",  # Favia merged
        "unidentifiable",  # Pavona under 0.95 set aside
        "Montipora",
        "not_coral",  # gatekeeper: not usable
        "unidentifiable",  # gatekeeper: blurred
    ]
    assert t["answer_kind"].tolist() == [
        "genus",
        "genus",
        "unidentifiable",
        "genus",
        "not_coral",
        "unidentifiable",
    ]
    assert t["low_reliability"].tolist() == [False, False, False, True, False, False]
    assert t["top_genus"].tolist() == names  # before any rule
    assert t.loc[1, "confidence"] == pytest.approx(0.9 + 0.1 / 19)


def test_final_table_refuses_crops_the_gatekeeper_did_not_score():
    with pytest.raises(ValueError, match="no gatekeeper score"):
        final_table(_preds(["Porites", "Acropora"]), _scores(1), G)


def test_close_call_flags_stay_on_genus_answers_only():
    preds = _preds(["Favites", "Favites"], p=0.40)
    preds.loc[:, "Dipsastraea"] = 0.38  # a close call inside the massive look-alike group
    t = final_table(preds, _scores(2, not_usable={1}), G)
    group = [k for k, v in G.groups.items() if "Favites" in v]
    if not group:
        pytest.skip("Favites is in no look-alike group in genera.yaml")
    assert bool(t.loc[0, "uncertain"]) and t.loc[0, "uncertain_group"] == group[0]
    assert not bool(t.loc[1, "uncertain"]) and pd.isna(t.loc[1, "uncertain_group"])


def test_mix_counts_summary_and_files(tmp_path):
    names = ["Porites", "Porites", "Acropora", "Pavona", "Acropora", "Porites"]
    t = final_table(_preds(names, p=0.97), _scores(6, not_usable={5}), G)
    gt = tmp_path / "gt.csv"
    pd.DataFrame({"genus": ["Porites", "Acropora"], "count": [60, 40]}).to_csv(gt, index=False)
    mix = genus_mix(t, gt, "hard20", G.merges)
    assert mix.loc["Porites", "predicted_n"] == 2 and mix.loc["Pavona", "predicted_n"] == 1
    s = final_summary(t, mix)
    assert (s["crops"], s["photos"], s["genus_answers"], s["not_coral"]) == (6, 3, 5, 1)
    assert s["survey_distance"] == pytest.approx(0.2)  # 0.4/0.4/0.2 against 0.6/0.4/0
    pp = per_photo_counts(t).set_index("image_name")
    assert pp.loc["IMG_2.JPG", "not_coral"] == 1 and pp.loc["IMG_2.JPG", "genus_answers"] == 1
    assert pp["crops"].sum() == 6
    out = write_final(tmp_path / "final", t, mix, s, {"coralid": "x", "commit": "abc"})
    names_written = sorted(p.name for p in out.files)
    assert names_written == sorted(
        [
            "final_answers.csv",
            "final_answers.parquet",
            "genus_mix.csv",
            "per_photo_counts.csv",
            "summary.json",
            "README.txt",
        ]
    )
    back = pd.read_csv(out.folder / "final_answers.csv")
    assert back["answer"].tolist() == t["answer"].tolist()
    assert back["bbox"].iloc[0] == "[0, 0, 10, 10]"
    assert json.loads((out.folder / "summary.json").read_text())["provenance"]["commit"] == "abc"
    assert "commit abc" in (out.folder / "README.txt").read_text()
    with pytest.raises(FileExistsError):
        write_final(out.folder, t, mix, s, {})


def test_genus_mix_without_survey_counts():
    t = final_table(_preds(["Porites", "Acropora"]), _scores(2), G)
    mix = genus_mix(t, None, "hard20", G.merges)
    assert mix["predicted_share"].sum() == pytest.approx(1.0)
    assert "survey_distance" not in final_summary(t, mix)


def test_final_job_and_command_on_a_synthetic_run(tmp_path, capsys):
    from coralid.cli import main
    from coralid.gatekeeper import USABLE_TABLE
    from coralid.jobs import final_answers

    cfg = make_run(tmp_path)
    base = run_baseline(cfg, encoder=FakeEncoder(dim=8))
    with pytest.raises(FileNotFoundError, match="gatekeeper"):
        final_answers(cfg)
    path = cfg.reports_dir / USABLE_TABLE
    path.parent.mkdir(parents=True)
    p = np.where(np.arange(len(base.uids)) == 0, 0.99, 0.1)
    pd.DataFrame(
        {"uid": base.uids, "p_not_usable": p, "p_non_usable": 0.9, "p_blurred": 0.05}
    ).to_parquet(path)
    out = final_answers(cfg, date="2026-12-20")
    assert out.folder.name == "final_2026-12-20"
    t = pd.read_parquet(out.folder / "final_answers.parquet")
    assert len(t) == len(base.uids) and (t["answer"] == "not_coral").sum() == 1
    from coralid.config import Config, Paths, save_config

    cfg_path = tmp_path / "run.yaml"
    save_config(Config(filters=cfg.filters, crops=cfg.crops, paths=Paths()), cfg_path)
    assert main(["final", "--config", str(cfg_path), "--data-root", str(cfg.data_root)]) == 0
    assert "final answers:" in capsys.readouterr().out
