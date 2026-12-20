import numpy as np
import pandas as pd
import pytest

from coralid.coralscapes_hint import SOFT, combine_hint, hint_label, top_label


def test_hint_labels_pool_table_acropora_and_soft_corals():
    assert hint_label("table acropora alive") == "acropora"
    assert hint_label("Acropora alive") == "acropora"
    assert hint_label("xeniidae alive") == SOFT
    assert hint_label("leather coral alive") == SOFT
    assert hint_label("millepora") == "millepora"
    assert hint_label("massive alive") == "massive"
    with pytest.raises(ValueError):
        hint_label("sand")


def test_combine_hint_changes_only_sure_changing_labels_on_genus_answers():
    probs = pd.DataFrame(
        {
            "Porites": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
            "Lobophyllia": [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
            "Acanthastrea": [0.3, 0.3, 0.3, 0.3, 0.3, 0.3],
            "Pavona": [0.4, 0.4, 0.4, 0.4, 0.4, 0.4],
        }
    )
    answer = pd.Series(["Pavona", "Pavona", "Pavona", "Pavona", "not_coral", "Pavona"])
    label = pd.Series(["porites", "lobophylliidae", SOFT, "pavona", "porites", "porites"])
    p = pd.Series([0.6, 0.9, 0.5, 0.99, 0.9, 0.49])
    out = combine_hint(probs, answer, label, p)
    assert list(out["answer"]) == [
        "Porites",
        "Acanthastrea",
        "not_coral",
        "Pavona",
        "not_coral",
        "Pavona",
    ]
    assert list(out["answer_source"]) == ["coralscapes"] * 3 + ["bioclip"] * 3


def test_top_label():
    lab, p = top_label(np.array([[0.2, 0.8], [0.6, 0.4]]), ["a", "b"])
    assert list(lab) == ["b", "a"] and np.allclose(p, [0.8, 0.6])


def test_acropora_hint_never_changes_an_answer():
    probs = pd.DataFrame({"Acropora": [0.2], "Platygyra": [0.8]})
    out = combine_hint(probs, pd.Series(["Platygyra"]), pd.Series(["acropora"]), pd.Series([0.99]))
    assert out.loc[0, "answer"] == "Platygyra" and out.loc[0, "answer_source"] == "bioclip"
