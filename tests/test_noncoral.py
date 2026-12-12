import numpy as np
import pandas as pd

from coralid.focus import UNIDENTIFIABLE, route_blurred
from coralid.noncoral import (
    NOT_CORAL,
    noncoral_status,
    route_noncoral,
    route_noncoral_if_scored,
)
from coralid.postprocess import answered, grouped_accuracy


def _preds():
    return pd.DataFrame(
        {
            "image_name": ["A.JPG", "A.JPG", "B.JPG ", "C.JPG"],
            "coral_id": [1, 2, 3, 4],
            "predicted_genus": ["Pavona", "Acropora", "Porites", "Favites"],
        }
    )


def _margins():
    return pd.DataFrame(
        {"uid": ["A.JPG#1", "A.JPG#2", "B.JPG#3"], "dinovdeau_margin": [0.9, -0.2, 0.58]}
    )


def test_status_flags_only_above_the_line_and_marks_missing_as_unscored():
    s = noncoral_status([0.9, 0.58, 0.580078125, 0.6, np.nan])
    assert list(s) == ["not_coral", "coral", "coral", "not_coral", "unscored"]


def test_route_noncoral_answers_not_coral_and_keeps_every_row():
    out = route_noncoral(_preds(), _margins())
    assert len(out) == 4
    assert list(out["group_or_genus"]) == [NOT_CORAL, "Acropora", "Porites", "Favites"]
    assert list(out["noncoral_status"]) == ["not_coral", "coral", "coral", "unscored"]
    assert out.loc[2, "dinovdeau_margin"] == 0.58  # key "B.JPG " normalised before matching


def test_blur_routing_after_the_non_coral_call_overrides_it():
    focus = pd.DataFrame(
        {
            "uid": ["A.JPG#1", "A.JPG#2", "B.JPG#3", "C.JPG#4"],
            "lap_norm_224": [0.01 + 0.03, 0.5, 0.5, 0.5],  # first crop blurred, not dropped
            "inner_px_224": [5000] * 4,
        }
    )
    out = route_blurred(route_noncoral(_preds(), _margins()), focus)
    assert out.loc[0, "group_or_genus"] == UNIDENTIFIABLE
    assert out.loc[0, "noncoral_status"] == "not_coral"


def test_if_scored_skips_when_the_table_is_missing_or_too_small():
    out, note = route_noncoral_if_scored(_preds(), None)
    assert out is None and "no margin table" in note
    out, note = route_noncoral_if_scored(_preds(), _margins())
    assert out is None and "75.0%" in note
    out, note = route_noncoral_if_scored(_preds(), _margins(), min_coverage=0.7)
    assert out is not None and "not_coral 1" in note


def test_not_coral_rows_leave_the_genus_mix_and_count_apart_in_accuracy():
    routed = route_noncoral(_preds(), _margins())
    assert list(answered(routed)["predicted_genus"]) == ["Acropora", "Porites", "Favites"]
    joined = routed.assign(
        status="in_set", expert_genus=["Pavona", "Acropora", "Pavona", "Favites"]
    )
    counts = grouped_accuracy(joined, {})
    assert counts["not_coral"] == 1 and counts["exact_genus"] == 2 and counts["wrong"] == 1
