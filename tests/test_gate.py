import numpy as np
import pandas as pd

from coralid.gate import OTHER, apply_gate, p_other
from coralid.genera import load_genera


def test_p_other_is_high_for_a_distractor_and_low_for_a_genus():
    genus_text = np.eye(3)[:2]
    other_text = np.eye(3)[2:]
    images = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    p = p_other(images, genus_text, other_text)
    assert p[0] > 0.99 and p[1] < 0.01


def test_apply_gate_answers_other_above_the_threshold_only():
    pred = pd.DataFrame(
        {"predicted_genus": ["Acropora", "Porites"], "group_or_genus": ["Acropora", "massive"]}
    )
    out = apply_gate(pred, np.array([0.7, 0.2]), 0.5)
    assert out["group_or_genus"].tolist() == [OTHER, "massive"]
    assert pred["group_or_genus"].tolist() == ["Acropora", "massive"]  # input unchanged


def test_the_distractors_and_threshold_are_configured():
    g = load_genera()
    assert {"sand", "rubble", "giant clam", "Sinularia"} <= set(g.distractors)
    assert all(len(texts) >= 2 for texts in g.distractors.values())
    assert g.gate_threshold == 0.5
