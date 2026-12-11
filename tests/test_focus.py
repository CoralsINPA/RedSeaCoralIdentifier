import cv2
import numpy as np
import pandas as pd

from coralid.focus import (
    UNIDENTIFIABLE,
    blur_status,
    crop_focus,
    inner_mask,
    photo_focus,
    route_blurred,
    route_if_measured,
)
from coralid.masks import encode_mask


def _photo(blur: float | None) -> np.ndarray:
    rng = np.random.default_rng(0)
    img = (rng.random((400, 400, 3)) * 255).astype(np.uint8)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img


def _disc(shape=(400, 400), centre=(200, 200), r=120) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, centre, r, 1, -1)
    return m.astype(bool)


def test_sharp_texture_beats_blurred_texture_on_every_measure():
    mask = encode_mask(_disc())
    bbox = [80, 80, 240, 240]
    sharp = crop_focus(_photo(None), bbox, mask)
    blurred = crop_focus(_photo(3.0), bbox, mask)
    for k in ("lap_full", "lap_224", "tenengrad_224", "lap_norm_224", "hf_ratio_224"):
        assert sharp[k] > blurred[k], k
    assert photo_focus(_photo(None)) > photo_focus(_photo(3.0))


def test_outline_does_not_count():
    # a flat grey photo: only the mask outline could look sharp, and it is eroded away
    img = np.full((400, 400, 3), 128, np.uint8)
    img[_disc()] = 60  # a flat object with a sharp edge against the background
    f = crop_focus(img, [80, 80, 240, 240], encode_mask(_disc()))
    assert f["lap_full"] < 1e-9 and f["lap_224"] < 1e-9 and f["tenengrad_224"] < 1e-9


def test_inner_mask_keeps_thin_masks():
    thin = np.zeros((100, 100), bool)
    thin[48:52, 10:90] = True
    inner = inner_mask(thin, erode_frac=0.2, min_px=50)
    assert inner.any() and inner.sum() <= thin.sum()


def test_empty_crop_gives_nan():
    img = _photo(None)
    f = crop_focus(img, [500, 500, 10, 10], encode_mask(_disc()))
    assert np.isnan(f["lap_224"])


def test_blur_status_order_and_small_crops():
    lap = [0.5, 0.03, 0.01, 0.01, float("nan")]
    inner = [5000, 5000, 5000, 500, 5000]
    assert list(blur_status(lap, inner)) == [
        "ok",
        "blurred",
        "drop",
        "unknown_small",
        "unmeasured",
    ]
    assert blur_status([0.055], [2000])[0] == "ok"  # both limits are strict


def test_route_blurred_answers_unidentifiable_and_drops_the_tail():
    preds = pd.DataFrame(
        {
            "image_name": ["a.jpg"] * 4 + ["b.jpg"],
            "coral_id": [1, 2, 3, 4, 1],
            "predicted_genus": ["Acropora", "Porites", "Pavona", "Millepora", "Favia"],
            "group_or_genus": ["Acropora", "other", "Pavona", "Millepora", "Favia"],
        }
    )
    focus = pd.DataFrame(
        {
            "uid": ["a.jpg#1", "a.jpg#2", "a.jpg#3", "a.jpg#4"],
            "lap_norm_224": [0.4, 0.03, 0.005, 0.03],
            "inner_px_224": [9000, 9000, 9000, 100],
        }
    )
    out = route_blurred(preds, focus)
    assert list(out["coral_id"]) == [1, 2, 4, 1]  # a.jpg#3 dropped
    assert list(out["blur_status"]) == ["ok", "blurred", "unknown_small", "unmeasured"]
    # a blurred crop is unidentifiable, even where a non-coral call said "other"
    assert list(out["group_or_genus"]) == ["Acropora", UNIDENTIFIABLE, "Millepora", "Favia"]
    assert list(out["predicted_genus"]) == ["Acropora", "Porites", "Millepora", "Favia"]
    assert "group_or_genus" in route_blurred(preds.drop(columns="group_or_genus"), focus)


def test_route_if_measured_waits_for_the_full_table():
    preds = pd.DataFrame(
        {"image_name": ["a.jpg", "a.jpg"], "coral_id": [1, 2], "predicted_genus": ["A", "B"]}
    )
    out, why = route_if_measured(preds, None)
    assert out is None and "skipped" in why
    half = pd.DataFrame({"uid": ["a.jpg#1"], "lap_norm_224": [0.03], "inner_px_224": [9000]})
    out, why = route_if_measured(preds, half)
    assert out is None and "50.0%" in why
    full = pd.DataFrame(
        {"uid": ["a.jpg#1", "a.jpg#2"], "lap_norm_224": [0.03, 0.5], "inner_px_224": [9000, 9000]}
    )
    out, why = route_if_measured(preds, full)
    assert list(out["group_or_genus"]) == [UNIDENTIFIABLE, "B"]
    assert "blurred 1" in why and "ok 1" in why


def test_routing_matches_keys_whatever_their_dtype():
    preds = pd.DataFrame(
        {"image_name": [" a.jpg"], "coral_id": [3.0], "predicted_genus": ["Porites"]}
    )
    focus = pd.DataFrame({"uid": ["a.jpg#3"], "lap_norm_224": [0.03], "inner_px_224": [9000]})
    out, why = route_if_measured(preds, focus)
    assert list(out["group_or_genus"]) == [UNIDENTIFIABLE] and "blurred 1" in why
