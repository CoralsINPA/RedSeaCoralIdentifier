import numpy as np
import pandas as pd
import pytest

from coralid.answer_rules import prior_correction, prior_weights, suppress_unless_confident


def _probs():
    return pd.DataFrame(
        {
            "Pavona": [0.80, 0.97, 0.10, 0.30],
            "Millepora": [0.15, 0.01, 0.10, 0.30],
            "Porites": [0.05, 0.02, 0.80, 0.40],
        }
    )


def test_suppress_keeps_confident_and_falls_back_outside_the_set():
    probs = _probs()
    answer = pd.Series(["Pavona", "Pavona", "Porites", "not_coral"])
    out = suppress_unless_confident(probs, answer, ["Pavona", "Millepora"], 0.95)
    # row 0: Pavona 0.80 < 0.95 -> best outside {Pavona, Millepora} is Porites (not Millepora)
    assert list(out) == ["Porites", "Pavona", "Porites", "not_coral"]


def test_suppress_needs_a_genus_outside_the_set():
    with pytest.raises(ValueError):
        suppress_unless_confident(_probs(), pd.Series(["Pavona"] * 4), _probs().columns, 0.9)


def test_prior_weights_and_correction_move_answers_toward_the_survey():
    w = prior_weights(
        {"Pavona": 0.5, "Millepora": 0.25, "Porites": 0.25},
        {"Pavona": 0.01, "Millepora": 0.49, "Porites": 0.50},
    )
    assert w["Pavona"] < 1 < w["Porites"]
    assert np.isclose((w * pd.Series({"Pavona": 0.5, "Millepora": 0.25, "Porites": 0.25})).sum(), 1)
    answer = pd.Series(["Pavona", "Pavona", "Porites", "not_coral"])
    out = prior_correction(_probs(), answer, w)
    assert out[0] == "Millepora" and out[2] == "Porites" and out[3] == "not_coral"


def test_prior_weights_refuse_zero_mean_probability():
    with pytest.raises(ValueError):
        prior_weights({"Pavona": 0.0, "Porites": 1.0}, {"Pavona": 0.5, "Porites": 0.5})
