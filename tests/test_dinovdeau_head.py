import numpy as np
import pandas as pd
import pytest

from coralid.explore.head import blurred_crop, noncoral_margin, separation


def test_the_head_matches_dinovdeaus_layout():
    torch = pytest.importorskip("torch")
    from coralid.explore.dino import dinovdeau_head

    head = dinovdeau_head(2048, 31).eval()
    block = ["Linear", "ReLU", "BatchNorm1d", "Dropout"]
    assert [type(m).__name__ for m in head] == block + block + ["Linear"]
    assert head(torch.zeros(2, 2048)).shape == (2, 31)


def test_blurred_crop_keeps_the_mask_sharp():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
    seg = np.zeros((40, 40), bool)
    seg[15:25, 15:25] = True
    from pycocotools import mask as mask_util

    rle = mask_util.encode(np.asfortranarray(seg.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode()
    out = blurred_crop(img, [15, 15, 10, 10], rle, padding_pct=0.5)
    assert np.array_equal(out[5:15, 5:15], img[15:25, 15:25])  # inside the mask
    assert not np.array_equal(out[0], img[10, 10:30])  # outside: blurred


def test_margin_and_separation():
    scores = pd.DataFrame({"Sand": [0.9, 0.1], "Acropore_branched": [0.2, 0.8]})
    assert noncoral_margin(scores).round(2).tolist() == [0.7, -0.7]
    assert separation([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert separation([0.5], [0.5]) == 0.5


def test_old_attention_names_are_mapped_and_others_kept():
    from coralid.explore.dino import match_weight_names

    old = {"dinov2.encoder.layer.0.attention.attention.query.weight": 1, "classifier.0.weight": 2}
    expected = {"dinov2.encoder.layer.0.attention.q_proj.weight", "classifier.0.weight"}
    assert set(match_weight_names(old, expected)) == expected
    assert match_weight_names({"classifier.0.weight": 2}, expected) == {"classifier.0.weight": 2}
