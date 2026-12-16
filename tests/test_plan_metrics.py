import numpy as np
import pandas as pd
import pytest

from coralid.focus import UNIDENTIFIABLE
from coralid.genera import load_genera
from coralid.noncoral import NOT_CORAL
from coralid.plan_metrics import (
    EXPECTED_K1_CLASSES,
    churn,
    coralscapes_answers,
    eilat_table,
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

G = load_genera()
HARD20 = G.genera("hard20")
GENERA = [g for g in HARD20 if g not in G.merges]


def _onehot(names, p=0.9):
    probs = np.full((len(names), len(HARD20)), (1 - p) / (len(HARD20) - 1), np.float32)
    for i, n in enumerate(names):
        probs[i, HARD20.index(n)] = p
    return probs


def test_coralscapes_answers_merge_favia_and_take_the_top_genus():
    probs = _onehot(["Favia", "Porites", "Pavona"], p=0.5)
    out = coralscapes_answers(probs, HARD20, G.merges)
    # Pavona at 0.5 stays Pavona: no Pavona rule on CoralscapesV2
    assert out["predicted_genus"].tolist() == ["Dipsastraea", "Porites", "Pavona"]
    assert out["confidence"].iloc[0] == pytest.approx(0.5 + (0.5 / 19))


def _v2():
    rows = (
        [("porites alive", "Porites")] * 30
        + [("porites alive", "Millepora")] * 20
        + [("acropora alive", "Acropora")] * 20
        + [("table acropora alive", "Acropora")] * 10
        + [("acropora alive", "Pocillopora")] * 20
        + [("lobophylliidae alive", "Acanthastrea")] * 25
        + [("lobophylliidae alive", "Lobophyllia")] * 15
        + [("galaxea alive", "Pavona")] * 39  # under 40 regions: left out of K1
        + [("brain coral alive", "Platygyra")] * 6
        + [("brain coral alive", "Pavona")] * 4
        + [("xeniidae alive", "Millepora")] * 5
    )
    return pd.Series([r[0] for r in rows]), pd.Series([r[1] for r in rows])


def test_k1_counts_pooled_classes_and_both_lobophylliid_genera():
    cls, ans = _v2()
    table, mean = k1_right_share(ans, cls)
    assert list(table.index) == ["acropora", "lobophylliidae", "porites"]
    assert table.loc["porites", "share"] == pytest.approx(30 / 50)
    assert table.loc["acropora", "share"] == pytest.approx(30 / 50)
    assert table.loc["lobophylliidae", "share"] == 1.0
    assert mean == pytest.approx((0.6 + 0.6 + 1.0) / 3)


def test_k2_guard_fires_on_a_fall_over_ten_points():
    before = pd.DataFrame({"share": [0.5, 0.4]}, index=["a", "b"])
    ok, holds = k2_class_change(before, pd.DataFrame({"share": [0.41, 0.6]}, index=["a", "b"]))
    assert holds and ok.loc["a", "change"] == pytest.approx(-0.09)
    _, holds = k2_class_change(before, pd.DataFrame({"share": [0.39, 0.9]}, index=["a", "b"]))
    assert not holds


def test_k3_precision_counts_answers_on_their_class_and_skips_unanswered_genera():
    cls, ans = _v2()
    table, mean = k3_precision(ans, cls)
    assert list(table.index) == list(EXPECTED_K1_CLASSES)
    assert table.loc["porites", "precision"] == 1.0
    assert table.loc["millepora", "answers"] == 25 and table.loc["millepora", "precision"] == 0
    assert table.loc["pavona", "precision"] == 0  # 43 answers, none on pavona regions
    assert table.loc["lobophylliidae", "precision"] == 1.0
    assert np.isnan(table.loc["stylophora", "precision"])
    assert "stylophora" in table.attrs["no_answers"] and "porites" not in table.attrs["no_answers"]
    defined = table["precision"].dropna()
    assert mean == pytest.approx(defined.mean())


def test_k4_reports_fallbacks_and_platygyra_on_brain_coral():
    cls, ans = _v2()
    t = k4_unnamed(ans, cls)
    assert t.loc["brain coral", "Platygyra"] == pytest.approx(0.6)
    assert t.loc["brain coral", "fallbacks"] == pytest.approx(0.4)
    assert t.loc["soft corals", "Millepora"] == 1.0 and np.isnan(t.loc["soft corals", "Platygyra"])
    assert t.loc["massive", "n"] == 0


def test_k10_on_a_matrix_or_a_column():
    assert mean_top_probability(np.array([[0.2, 0.8], [0.6, 0.4]])) == pytest.approx(0.7)
    assert mean_top_probability(pd.Series([0.5, 0.7])) == pytest.approx(0.6)


def test_stage1_needs_the_gain_and_both_guards():
    assert stage1_verdict(0.33, 0.38, True, 0.5, 0.46)["passed"]
    assert not stage1_verdict(0.33, 0.37, True, 0.5, 0.5)["passed"]
    assert not stage1_verdict(0.33, 0.40, False, 0.5, 0.5)["passed"]
    assert not stage1_verdict(0.33, 0.40, True, 0.5, 0.44)["passed"]
    assert not stage1_verdict(0.33, 0.42, True, 0.5, 0.5, min_gain=0.10)["passed"]


# --------------------------------------------------------------------------- Eilat


def _meta(n):
    return pd.DataFrame(
        {
            "image_name": [f"I{i}.JPG" for i in range(n)],
            "coral_id": range(n),
            "bbox": None,
            "area": 1000,
        }
    )


def _scores(n, blocked=()):
    p = [0.99 if i in blocked else 0.1 for i in range(n)]
    return pd.DataFrame(
        {
            "uid": [f"I{i}.JPG#{i}" for i in range(n)],
            "p_not_usable": p,
            "p_non_usable": [0.9] * n,
            "p_blurred": [0.05] * n,
        }
    )


def test_eilat_table_freezes_the_gatekeeper_and_runs_the_pavona_rule():
    names = ["Porites", "Pavona", "Acropora", "Favia"]
    probs = _onehot(names, p=0.9)  # Pavona below 0.95: set aside
    t = eilat_table(_meta(4), probs, HARD20, _scores(4, blocked={2}))
    assert t["group_or_genus"].tolist() == ["Porites", UNIDENTIFIABLE, NOT_CORAL, "Dipsastraea"]
    # the gatekeeper reads its stored table, not the new probabilities
    t2 = eilat_table(_meta(4), _onehot(["Porites"] * 4, p=0.99), HARD20, _scores(4, blocked={2}))
    assert t2["group_or_genus"].iloc[2] == NOT_CORAL


def test_churn_counts_changes_among_todays_genus_answers_and_newly_answered_apart():
    s = _scores(5, blocked={4})
    before = eilat_table(
        _meta(5), _onehot(["Porites", "Acropora", "Pavona", "Galaxea", "Porites"]), HARD20, s
    )
    after = eilat_table(
        _meta(5), _onehot(["Porites", "Pocillopora", "Porites", "Pavona", "Galaxea"]), HARD20, s
    )
    c = churn(before, after, GENERA)
    # before: Porites, Acropora, (Pavona set aside), Galaxea, not_coral -> 3 genus answers
    assert c["genus_answers_before"] == 3
    assert c["changed"] == 2  # Acropora -> Pocillopora; Galaxea -> set aside (Pavona 0.9)
    assert c["share"] == pytest.approx(2 / 3)
    assert c["newly_answered"] == 1  # the set-aside Pavona became Porites
    assert c["trigger_share"] == pytest.approx(3 / 3)  # newly answered counts toward the trigger
    ft = {(r["from"], r["to"]): r["n"] for _, r in c["from_to"].iterrows()}
    assert ft == {("Acropora", "Pocillopora"): 1, ("Galaxea", UNIDENTIFIABLE): 1}
    with pytest.raises(ValueError):
        churn(before, after.iloc[:4], GENERA)


def test_k7_sample_is_reproducible_and_bounded():
    uids = [f"u{i}" for i in range(100)]
    a, b = k7_sample(uids), k7_sample(list(reversed(uids)))
    assert a == b and len(a) == 24 and len(set(a)) == 24
    assert k7_sample(uids[:5]) == sorted(uids[:5])


def test_k9_and_survey_distance(tmp_path):
    t = eilat_table(
        _meta(4), _onehot(["Porites", "Pavona", "Porites", "Acropora"], p=0.97), HARD20, _scores(4)
    )
    k9 = k9_shares(t, GENERA)
    assert k9["pavona_share"] == pytest.approx(0.25) and k9["n"] == 4
    gt = tmp_path / "gt.csv"
    pd.DataFrame({"genus": ["Porites", "Acropora"], "count": [50, 50]}).to_csv(gt, index=False)
    d = survey_distance_of(t, GENERA, gt, "hard20", G.merges)
    # mix: Porites 0.5, Pavona 0.25, Acropora 0.25 against 0.5 / 0 / 0.5
    assert d == pytest.approx(0.25)
    t.loc[1, "group_or_genus"] = UNIDENTIFIABLE  # set-aside rows are not counted
    assert survey_distance_of(t, GENERA, gt, "hard20", G.merges) == pytest.approx(1 / 6)


def test_stage2_rules():
    assert stage2_verdict(0.21, 0.22, 0.01)["status"] == "stopped: churn under 2%"
    assert stage2_verdict(0.21, 0.22, 0.10)["status"] == "passed"
    assert stage2_verdict(0.21, 0.24, 0.10)["status"] == "failed: K5"
    assert stage2_verdict(0.21, 0.20, 0.45)["status"] == "K7 needed"
    assert stage2_verdict(0.21, 0.20, 0.45, k7_clash_share=0.5)["status"] == "stopped: K7"
    assert stage2_verdict(0.21, 0.20, 0.45, k7_clash_share=0.2)["status"] == "passed"
    # newly answered crops can push the 40% trigger even when the changed share is below it
    assert stage2_verdict(0.21, 0.20, 0.30, trigger_share=0.42)["status"] == "K7 needed"
    assert stage2_verdict(0.21, 0.20, 0.30, trigger_share=0.38)["status"] == "passed"


def test_mix_distance_is_half_the_l1_gap_of_the_two_mixes():
    from coralid.plan_metrics import mix_distance

    a = pd.Series(["Porites", "Porites", "Acropora", "not_coral"])
    b = pd.Series(["Porites", "Acropora"])
    assert mix_distance(a, b, GENERA) == pytest.approx(0.5 * (abs(2 / 3 - 0.5) + abs(1 / 3 - 0.5)))
    assert mix_distance(a, a, GENERA) == 0.0
