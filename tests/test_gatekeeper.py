import numpy as np
import pandas as pd

from coralid.focus import UNIDENTIFIABLE
from coralid.gatekeeper import (
    USABLE_LINE,
    gate_status,
    route_gatekeeper,
    route_gatekeeper_if_scored,
)
from coralid.noncoral import NOT_CORAL
from coralid.postprocess import answered


def _preds():
    return pd.DataFrame(
        {
            "image_name": ["A.JPG", "A.JPG", "B.JPG ", "C.JPG"],
            "coral_id": [1, 2, 3, 4],
            "predicted_genus": ["Pavona", "Acropora", "Porites", "Favites"],
        }
    )


def _scores():
    # A#1 not usable, A#2 answered, B#3 blurred; C#4 has no score
    return pd.DataFrame(
        {
            "uid": ["A.JPG#1", "A.JPG#2", "B.JPG#3"],
            "p_not_usable": [0.97, 0.40, 0.95],
            "p_non_usable": [0.80, 0.20, 0.30],
            "p_blurred": [0.17, 0.20, 0.65],
        }
    )


def test_status_answers_at_or_below_the_line_and_names_the_reason_above_it():
    s = gate_status(
        [0.5, USABLE_LINE, 0.95, 0.95, np.nan],
        [0.3, 0.5, 0.6, 0.3, np.nan],
        [0.2, 0.3, 0.35, 0.65, np.nan],
    )
    assert list(s) == ["answer", "answer", "not_usable", "blurred", "unscored"]


def test_route_sets_aside_with_the_existing_labels_and_keeps_every_row():
    out = route_gatekeeper(_preds(), _scores())
    assert len(out) == 4
    assert list(out["gate_status"]) == ["not_usable", "answer", "blurred", "unscored"]
    assert list(out["group_or_genus"]) == [NOT_CORAL, "Acropora", UNIDENTIFIABLE, "Favites"]
    assert list(answered(out)["predicted_genus"]) == ["Acropora", "Favites"]


def test_route_keeps_an_existing_group_answer_when_the_crop_is_answered():
    preds = _preds().assign(group_or_genus=["Pavona", "Acropora group", "Porites", "Favites"])
    out = route_gatekeeper(preds, _scores())
    assert out.loc[1, "group_or_genus"] == "Acropora group"


def test_route_if_scored_waits_for_a_covering_table():
    out, note = route_gatekeeper_if_scored(_preds(), None)
    assert out is None and "no score table" in note
    out, note = route_gatekeeper_if_scored(_preds(), _scores())
    assert out is None and "75.0%" in note
    out, note = route_gatekeeper_if_scored(_preds(), _scores(), min_coverage=0.7)
    assert out is not None and "answer 1" in note
