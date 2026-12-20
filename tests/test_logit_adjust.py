import numpy as np
import pandas as pd
import pytest

from coralid.genera import load_genera
from coralid.logit_adjust import (
    adjusted_probs,
    count_genera,
    genus_offsets,
    logits,
    softmax,
)
from coralid.postprocess import merge_genera
from coralid.zero_shot import predictions_table, score

HARD20 = load_genera().genera("hard20")
MERGES = {"Favia": "Dipsastraea"}


def _counts(seed=0):
    rng = np.random.RandomState(seed)
    return {g: int(rng.randint(10, 5000)) for g in HARD20 if g != "Millepora"}


def test_count_genera_takes_the_first_word_in_any_case_and_ignores_others():
    labels = ["Porites", "porites rus", "Porites_massive", "Acropora", "Hard coral", None, "Sand"]
    out = count_genera(labels, ["Acropora", "Porites", "Galaxea"])
    assert out.to_dict() == {"Acropora": 1, "Porites": 3, "Galaxea": 0}


def test_offsets_are_log_shares_favia_borrows_and_millepora_takes_the_median():
    counts = _counts()
    off = genus_offsets(counts, HARD20, MERGES)
    assert list(off.index) == HARD20
    own = [g for g in HARD20 if g not in ("Favia", "Millepora")]
    total = sum(counts[g] for g in own)
    for g in own:
        assert off[g] == pytest.approx(np.log(counts[g] / total))
    assert off["Favia"] == off["Dipsastraea"]  # Favia's own count is never used
    others = off.drop("Millepora")
    assert off["Millepora"] == pytest.approx(np.median(others))
    assert len(others) == 19


def test_favia_count_does_not_matter_and_missing_counts_are_refused():
    counts = _counts()
    a = genus_offsets({**counts, "Favia": 1}, HARD20, MERGES)
    b = genus_offsets({**counts, "Favia": 99999}, HARD20, MERGES)
    pd.testing.assert_series_equal(a, b)
    bad = dict(counts)
    bad["Galaxea"] = 0
    with pytest.raises(ValueError, match="Galaxea"):
        genus_offsets(bad, HARD20, MERGES)


def test_scale_zero_is_the_pipelines_score_exactly():
    rng = np.random.RandomState(1)
    img, txt = rng.randn(30, 16), rng.randn(20, 16)
    lg = logits(img, txt)
    off = genus_offsets(_counts(), HARD20, MERGES)
    np.testing.assert_array_equal(adjusted_probs(lg, off, scale=0.0), score(img, txt))
    np.testing.assert_allclose(softmax(lg), score(img, txt), rtol=1e-6)


def test_adjustment_moves_answers_towards_rare_genera_and_a_constant_shift_changes_nothing():
    lg = np.zeros((1, 3), np.float32)  # a tie
    off = np.log(np.array([0.7, 0.2, 0.1]))
    p = adjusted_probs(lg, off)
    np.testing.assert_allclose(p[0], _expected(), rtol=1e-5)
    np.testing.assert_allclose(adjusted_probs(lg, off + 3.0), p, rtol=1e-6)
    half = adjusted_probs(lg, off, scale=0.5)
    assert p[0, 2] > half[0, 2] > 1 / 3


def _expected():
    w = 1 / np.array([0.7, 0.2, 0.1])
    return w / w.sum()


def test_adjusting_the_merged_probability_equals_merging_after_adjusting():
    # Favia shares Dipsastraea's offset, so the order of merge and adjustment does not matter.
    rng = np.random.RandomState(2)
    lg = rng.randn(25, 20).astype(np.float32) * 5
    off = genus_offsets(_counts(3), HARD20, MERGES)
    meta = pd.DataFrame({"image_name": "x", "coral_id": range(25), "bbox": None, "area": 0})
    adj_then_merge = merge_genera(predictions_table(meta, adjusted_probs(lg, off), HARD20), MERGES)
    merged = merge_genera(predictions_table(meta, softmax(lg), HARD20), MERGES)
    cols = [g for g in HARD20 if g != "Favia"]
    redo = adjusted_probs(np.log(merged[cols].to_numpy()), off[cols])
    np.testing.assert_allclose(adj_then_merge[cols].to_numpy(), redo, rtol=1e-4, atol=1e-7)


def test_wrong_offset_length_or_non_finite_offsets_are_refused():
    with pytest.raises(ValueError, match="offsets"):
        adjusted_probs(np.zeros((2, 3)), [0.0, 1.0])
    with pytest.raises(ValueError, match="finite"):
        adjusted_probs(np.zeros((2, 2)), [0.0, -np.inf])
