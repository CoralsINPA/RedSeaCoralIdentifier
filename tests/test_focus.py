import cv2
import numpy as np

from coralid.focus import crop_focus, inner_mask, photo_focus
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
