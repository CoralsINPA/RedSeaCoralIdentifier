import numpy as np
import pandas as pd

from coralid.coralscapes import (
    channel_stats,
    class_rule,
    colony_components,
    combine,
    decode_window,
    match_colour,
    min_native_area,
    region_window,
    used_classes,
)
from coralid.genera import load_genera
from coralid.masks import decode_rle


def test_mapping_follows_the_design_and_names_only_real_genera():
    hard20 = set(load_genera().genera("hard20"))
    assert class_rule("porites alive").genera == ("Porites",)
    assert class_rule("Lobophylliidae alive").genera == ("Acanthastrea", "Lobophyllia")
    assert class_rule("xeniidae alive").kind == "soft"
    assert class_rule("massive alive").kind == "free"
    assert class_rule("porites dead") is None and class_rule("sand") is None
    for name in ("porites alive", "pavona alive", "millepora", "table acropora alive"):
        assert set(class_rule(name).genera) <= hard20


def test_used_classes_keeps_living_coral_only():
    ids = {1: "sand", 2: "porites alive", 3: "porites dead", 4: "massive alive"}
    assert used_classes(ids) == {2: "porites alive", 4: "massive alive"}


def test_area_floor_scales_to_the_2560_frame():
    assert np.isclose(min_native_area((1024, 2048)), 25_000 / 1.25**2)


def test_components_split_regions_and_drop_small_ones():
    label = np.zeros((1024, 2048), dtype=np.uint8)
    label[0:200, 0:200] = 2  # 40,000 px: kept
    label[400:600, 400:600] = 2  # a second region of the same class: kept apart
    label[900:950, 900:950] = 2  # 2,500 px: below the floor
    label[0:300, 1000:1300] = 3  # unused class
    comps = colony_components(label, {2: "porites alive"})
    assert [c["area"] for c in comps] == [40_000, 40_000]
    assert comps[1]["bbox"] == [400, 400, 200, 200]
    assert decode_rle(comps[0]["rle"]).sum() == 40_000


def test_combine_restricts_bioclip_to_the_allowed_genera():
    probs = pd.DataFrame(
        {
            "Dipsastraea": [0.6, 0.6, 0.6, 0.6, 0.6],
            "Porites": [0.1, 0.1, 0.1, 0.1, 0.1],
            "Acanthastrea": [0.1, 0.1, 0.1, 0.1, 0.1],
            "Lobophyllia": [0.2, 0.2, 0.2, 0.2, 0.2],
        }
    )
    answer = pd.Series(["Dipsastraea"] * 4 + ["not_coral"])
    cs_class = pd.Series(
        [
            "porites alive",
            "porites alive",
            "lobophylliidae alive",
            "xeniidae alive",
            "porites alive",
        ]
    )
    cs_p = pd.Series([0.9, 0.4, 0.7, 0.8, 0.9])
    out = combine(probs, answer, cs_class, cs_p)
    assert list(out["answer"]) == [
        "Porites",
        "Dipsastraea",
        "Lobophyllia",
        "not_coral",
        "not_coral",
    ]
    assert list(out["answer_source"]) == [
        "coralscapes",
        "bioclip",
        "coralscapes",
        "coralscapes",
        "bioclip",
    ]


def test_combine_leaves_free_classes_and_agreeing_answers_alone():
    probs = pd.DataFrame({"Porites": [0.9, 0.9], "Pavona": [0.1, 0.1]})
    out = combine(
        probs,
        pd.Series(["Porites", "Porites"]),
        pd.Series(["massive alive", "porites alive"]),
        pd.Series([0.99, 0.99]),
    )
    assert list(out["answer"]) == ["Porites", "Porites"]
    assert set(out["answer_source"]) == {"bioclip"}


def test_colour_match_moves_the_pooled_stats_and_keeps_order():
    rng = np.random.default_rng(0)
    blue = np.clip(rng.normal([60, 120, 140], 20, (64, 64, 3)), 0, 255).astype(np.uint8)
    warm = np.clip(rng.normal([150, 120, 80], 30, (64, 64, 3)), 0, 255).astype(np.uint8)
    mask = np.ones((64, 64), bool)
    src, tgt = channel_stats([blue], [mask]), channel_stats([warm], [mask])
    out = match_colour(blue, src, tgt)
    got = channel_stats([out], [mask])
    assert np.allclose(got[0], tgt[0], atol=1.5) and np.allclose(got[1], tgt[1], rtol=0.05)
    a, b = blue.copy(), blue.copy()
    a[0, 0], b[0, 0] = [50, 100, 120], [70, 130, 150]
    assert (match_colour(b, src, tgt)[0, 0] >= match_colour(a, src, tgt)[0, 0]).all()


def test_channel_stats_ignores_unmasked_pixels():
    img = np.zeros((4, 4, 3), np.uint8)
    img[:2] = 200
    mask = np.zeros((4, 4), bool)
    mask[:2] = True
    assert np.allclose(channel_stats([img], [mask])[0], 200)


def test_window_round_trip_keeps_the_region_and_can_be_cut_again():
    from coralid.crops import masked_crop
    from coralid.masks import encode_mask

    frame = np.zeros((1024, 2048, 3), np.uint8)
    frame[..., 1] = 120
    mask = np.zeros((1024, 2048), bool)
    mask[300:700, 500:1300] = True  # 800 x 400 region
    frame[mask] = [200, 150, 90]
    w = region_window(frame, encode_mask(mask), [500, 300, 800, 400])
    img, m = decode_window(w["jpeg"], w["mask_png"])
    assert max(img.shape[:2]) <= 640 and img.shape[:2] == m.shape
    assert np.isclose(m.sum(), 800 * 400 * w["scale"] ** 2, rtol=0.03)
    assert np.allclose(img[m].mean(axis=0), [200, 150, 90], atol=4)
    crop = masked_crop(img, w["bbox_window"], encode_mask(m))
    assert crop is not None and crop.shape[1] > crop.shape[0]


def test_window_is_clipped_at_the_frame_edge():
    from coralid.masks import encode_mask

    frame = np.full((512, 512, 3), 50, np.uint8)
    mask = np.zeros((512, 512), bool)
    mask[0:100, 0:100] = True
    w = region_window(frame, encode_mask(mask), [0, 0, 100, 100])
    assert w["window"][:2] == [0, 0] and w["bbox_window"][:2] == [0.0, 0.0]
