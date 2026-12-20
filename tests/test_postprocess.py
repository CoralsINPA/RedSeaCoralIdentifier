import numpy as np
import pandas as pd

from coralid.postprocess import (
    add_group_answer,
    answered,
    grouped_accuracy,
    low_reliability_share,
    mark_low_reliability,
    merge_genera,
)
from coralid.zero_shot import predictions_table

GENERA = ["Favia", "Dipsastraea", "Favites", "Acropora"]


def _table(probs):
    rows = [
        {"image_name": f"I{i}", "coral_id": i, "bbox": [0, 0, 1, 1], "area": 1}
        for i in range(len(probs))
    ]
    return predictions_table(rows, np.array(probs, dtype=np.float32), GENERA)


def test_merge_adds_favia_to_dipsastraea_and_recomputes_the_answer():
    out = merge_genera(_table([[0.4, 0.3, 0.2, 0.1]]), {"Favia": "Dipsastraea"})
    assert "Favia" not in out.columns
    assert out.loc[0, "predicted_genus"] == "Dipsastraea"
    assert np.isclose(out.loc[0, "confidence"], 0.7)


def test_group_is_answered_only_when_the_lead_inside_the_group_is_small():
    table = _table([[0.0, 0.45, 0.40, 0.15], [0.0, 0.70, 0.10, 0.20], [0.0, 0.1, 0.1, 0.8]])
    out = add_group_answer(table, {"massive": ["Dipsastraea", "Favites"]}, 0.10)
    assert list(out["group_or_genus"]) == ["massive", "Dipsastraea", "Acropora"]
    joined = out.assign(status="in_set", expert_genus=["Favites", "Favites", "Acropora"])
    counts = grouped_accuracy(joined, {"massive": ["Dipsastraea", "Favites"]})
    assert counts == {
        "n": 3,
        "exact_genus": 1,
        "right_group": 1,
        "unidentifiable": 0,
        "not_coral": 0,
        "no_answer": 0,
        "wrong": 1,
    }


def test_flag_mode_keeps_the_genus_and_marks_the_close_call():
    table = _table([[0.0, 0.45, 0.40, 0.15], [0.0, 0.70, 0.10, 0.20], [0.0, 0.1, 0.1, 0.8]])
    groups = {"massive": ["Dipsastraea", "Favites"]}
    out = add_group_answer(table, groups, 0.10, mode="flag")
    assert list(out["group_or_genus"]) == ["Dipsastraea", "Dipsastraea", "Acropora"]
    assert list(out["uncertain"]) == [True, False, False]
    assert out.loc[0, "uncertain_group"] == "massive" and out["uncertain_group"][1:].isna().all()
    answer_mode = add_group_answer(table, groups, 0.10, mode="answer")
    assert list(answer_mode["uncertain"]) == [True, False, False]  # flagged in both modes


def test_the_project_config_answers_a_genus_with_a_flag():
    from coralid.genera import load_genera
    from coralid.postprocess import finalize, genus_columns

    g = load_genera()
    assert g.group_mode == "flag"
    probs = np.zeros((1, 20), dtype=np.float32)
    names = g.genera("hard20")
    probs[0, names.index("Favites")], probs[0, names.index("Goniastrea")] = 0.50, 0.45
    rows = [{"image_name": "I0", "coral_id": 0, "bbox": [0, 0, 1, 1], "area": 1}]
    out = finalize(predictions_table(rows, probs, names), g)
    assert out.loc[0, "group_or_genus"] == "Favites" and out.loc[0, "uncertain_group"] == "massive"
    assert {"uncertain", "uncertain_group", "low_reliability"}.isdisjoint(genus_columns(out))


def test_unknown_group_mode_is_refused(tmp_path):
    import pytest
    import yaml

    from coralid.genera import GeneraError, default_genera_path, load_genera

    data = yaml.safe_load(open(default_genera_path(), encoding="utf-8"))
    data["group_mode"] = "maybe"
    path = tmp_path / "g.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(GeneraError):
        load_genera(path)


def test_grouped_accuracy_counts_set_aside_rows_apart_from_wrong():
    joined = pd.DataFrame(
        {
            "status": ["in_set"] * 4,
            "expert_genus": ["Acropora", "Porites", "Pavona", "Favites"],
            "predicted_genus": ["Acropora", "Porites", None, "Pavona"],
            "group_or_genus": ["Acropora", "unidentifiable", None, "Pavona"],
        }
    )
    counts = grouped_accuracy(joined, {})
    assert counts == {
        "n": 4,
        "exact_genus": 1,
        "right_group": 0,
        "unidentifiable": 1,
        "not_coral": 0,
        "no_answer": 1,
        "wrong": 1,
    }
    preds = joined.drop(columns=["status", "expert_genus"])
    assert list(answered(preds)["predicted_genus"].fillna("-")) == ["Acropora", "-", "Pavona"]


def test_survey_counts_merge_the_same_way(tmp_path):
    from coralid.predictions import distribution_vs_ground_truth

    gt = tmp_path / "gt.csv"
    pd.DataFrame({"genus": ["Favia", "Dipsastraea"], "count": [3, 2]}).to_csv(gt, index=False)
    preds = pd.DataFrame({"predicted_genus": ["Dipsastraea"]})
    table = distribution_vs_ground_truth(preds, gt, GENERA, merges={"Favia": "Dipsastraea"})
    assert table.loc["Dipsastraea", "survey_n"] == 5 and table.loc["Favia", "survey_n"] == 0


def test_fixed_and_broken_lists_only_rows_whose_answer_changed():
    from coralid.postprocess import fixed_and_broken

    base = pd.DataFrame(
        {
            "image_name": ["a", "b", "c"],
            "coral_id": [1, 2, 3],
            "status": "in_set",
            "expert_genus": ["Favites", "Acropora", "Acropora"],
            "predicted_genus": ["Dipsastraea", "Acropora", "Acropora"],
        }
    )
    after = base.assign(group_or_genus=["massive", "Favites", "Acropora"])
    out = fixed_and_broken(base, after, {"massive": ["Dipsastraea", "Favites"]})
    assert out["change"].to_dict() == {("a", 1): "fixed", ("b", 2): "broken"}


def test_low_reliability_flags_the_answer_and_counts_only_genus_answers():
    table = _table([[0.0, 0.1, 0.1, 0.8], [0.0, 0.8, 0.1, 0.1], [0.0, 0.1, 0.8, 0.1]])
    table["group_or_genus"] = ["Acropora", "Dipsastraea", "not_coral"]
    out = mark_low_reliability(table, ["Acropora"])
    assert list(out["low_reliability"]) == [True, False, False]
    assert list(out["group_or_genus"]) == ["Acropora", "Dipsastraea", "not_coral"]  # kept
    assert low_reliability_share(out, ["Acropora"]) == 0.5  # the not_coral row is not an answer


def test_set_aside_unsure_turns_only_the_listed_genus_below_its_value_into_unidentifiable():
    from coralid.postprocess import set_aside_unsure

    table = add_group_answer(
        _table([[0.0, 0.1, 0.0, 0.9], [0.0, 0.0, 0.0, 0.97], [0.0, 0.6, 0.4, 0.0]]),
        {},
        0.10,
        "flag",
    )
    out = set_aside_unsure(table, {"Acropora": 0.95})
    assert list(out["group_or_genus"]) == ["unidentifiable", "Acropora", "Dipsastraea"]
    assert list(table["group_or_genus"]) == ["Acropora", "Acropora", "Dipsastraea"]  # a copy


def test_the_project_config_sets_aside_pavona_below_095():
    from coralid.genera import load_genera
    from coralid.postprocess import finalize

    g = load_genera()
    assert g.min_confidence == {"Pavona": 0.95}
    names = g.genera("hard20")
    probs = np.full((2, 20), 0.001, dtype=np.float32)
    probs[0, names.index("Pavona")], probs[1, names.index("Pavona")] = 0.90, 0.97
    rows = [
        {"image_name": f"I{i}", "coral_id": i, "bbox": [0, 0, 1, 1], "area": 1} for i in range(2)
    ]
    out = finalize(predictions_table(rows, probs, names), g)
    assert list(out["group_or_genus"]) == ["unidentifiable", "Pavona"]
    assert list(out["low_reliability"]) == [False, True]


def test_min_confidence_outside_0_1_is_refused(tmp_path):
    import pytest
    import yaml

    from coralid.genera import GeneraError, default_genera_path, load_genera

    data = yaml.safe_load(open(default_genera_path(), encoding="utf-8"))
    data["min_confidence"] = {"Pavona": 1.5}
    path = tmp_path / "g.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(GeneraError):
        load_genera(path)
