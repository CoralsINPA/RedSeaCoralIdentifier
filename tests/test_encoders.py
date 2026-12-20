import numpy as np
import pytest

from coralid.encoders import MODEL_IDS, Encoder, load_encoder
from tests.fake_encoder import FakeEncoder


def test_model_ids_are_the_legacy_ones():
    assert MODEL_IDS == {
        "finetuned-bioclip": ("open_clip", "hf-hub:ReefNet/finetuned-bioclip"),
        "bioclip2": ("open_clip", "hf-hub:imageomics/bioclip-2"),
        "siglip2": ("siglip", "google/siglip2-so400m-patch14-384"),
    }


def test_unknown_model_name_is_rejected_before_anything_is_loaded():
    with pytest.raises(ValueError, match="Unknown model 'clip-9000'"):
        load_encoder("clip-9000")


def test_fake_encoder_satisfies_the_protocol():
    assert isinstance(FakeEncoder(), Encoder)


# The real encoders need torch. CI installs only the dev extra, so these run where torch is
# available (the Colab parity notebook exercises the real weights).


def _tiny_open_clip_parts():
    torch = pytest.importorskip("torch")

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.image_linear = torch.nn.Linear(3, 5)
            self.embedding = torch.nn.Embedding(10, 5)

        def encode_image(self, x):
            assert not torch.is_grad_enabled()  # must run under no_grad
            return self.image_linear(x)

        def encode_text(self, tokens):
            assert not torch.is_grad_enabled()
            return self.embedding(tokens).mean(dim=1)

    def preprocess(pil):
        return torch.tensor(np.asarray(pil, dtype=np.float32).mean(axis=(0, 1)) / 255.0)

    def tokenizer(texts):
        return torch.tensor([[len(t) % 10, (len(t) * 3) % 10] for t in texts])

    torch.manual_seed(0)
    return Model(), preprocess, tokenizer


def test_open_clip_encoder_batches_texts_and_dtypes():
    from PIL import Image

    from coralid.encoders import OpenClipEncoder

    model, preprocess, tokenizer = _tiny_open_clip_parts()
    enc = OpenClipEncoder("tiny", device="cpu", parts=(model, preprocess, tokenizer))
    assert isinstance(enc, Encoder) and enc.family == "open_clip"
    images = [Image.fromarray(np.full((8, 8, 3), v, np.uint8)) for v in (10, 100, 200)]
    items = [enc.preprocess(i) for i in images]
    from_list = enc.encode_images(items)
    import torch

    from_stack = enc.encode_images(torch.stack(items))
    assert from_list.shape == (3, 5) and from_list.dtype == np.float32
    np.testing.assert_array_equal(from_list, from_stack)
    with torch.no_grad():
        np.testing.assert_allclose(from_list, model.encode_image(torch.stack(items)).numpy())
    texts = enc.encode_texts(["abc", "defgh"])
    assert texts.shape == (2, 5) and texts.dtype == np.float32


def test_siglip_encoder_accepts_tensors_and_output_objects():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from PIL import Image

    from coralid.encoders import SiglipEncoder

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 4)

        def get_image_features(self, pixel_values):
            return self.linear(pixel_values)  # a plain tensor (older transformers)

        def get_text_features(self, input_ids, **kwargs):
            # newer transformers return an output object
            return SimpleNamespace(pooler_output=input_ids.float().unsqueeze(-1).repeat(1, 4))

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def __call__(self, images=None, text=None, return_tensors=None, padding=None):
            if images is not None:
                mean = np.asarray(images, dtype=np.float32).mean(axis=(0, 1)) / 255.0
                return Inputs(pixel_values=torch.tensor(mean).unsqueeze(0))
            assert padding == "max_length"  # as in the legacy cell
            return Inputs(input_ids=torch.tensor([len(t) for t in text]))

    enc = SiglipEncoder("tiny", device="cpu", parts=(Model(), Processor()))
    assert enc.family == "siglip"
    item = enc.preprocess(Image.fromarray(np.full((6, 6, 3), 90, np.uint8)))
    assert tuple(item.shape) == (3,)  # the batch dimension is squeezed away
    feats = enc.encode_images([item, item])
    assert feats.shape == (2, 4) and feats.dtype == np.float32
    texts = enc.encode_texts(["ab", "cdef"])
    np.testing.assert_array_equal(texts, [[2.0] * 4, [4.0] * 4])


# --------------------------------------------------------------------------- normaliser, squares


def _real_transform():
    pytest.importorskip("torchvision")
    open_clip = pytest.importorskip("open_clip")
    return open_clip.image_transform(224, is_train=False)  # open_clip's validation transform


def test_reefnet_values_are_the_papers():
    from coralid.encoders import NORMALISERS, OPENAI_MEAN, OPENAI_STD

    assert NORMALISERS["reefnet"] == ((0.385, 0.419, 0.341), (0.162, 0.177, 0.158))
    assert NORMALISERS["openai"] is None
    assert OPENAI_MEAN == (0.48145466, 0.4578275, 0.40821073)
    assert OPENAI_STD == (0.26862954, 0.26130258, 0.27577711)


def test_default_normaliser_leaves_the_models_transform_untouched():
    from coralid.encoders import OpenClipEncoder, with_normaliser

    t = _real_transform()
    assert with_normaliser(t, "openai") is t
    model, _, tokenizer = _tiny_open_clip_parts()
    enc = OpenClipEncoder("tiny", device="cpu", parts=(model, t, tokenizer))
    assert enc._preprocess is t and enc.normaliser == "openai"


def test_reefnet_normaliser_changes_only_the_normalize_step():
    pytest.importorskip("torchvision")
    from PIL import Image
    from torchvision.transforms import Normalize

    from coralid.encoders import REEFNET_MEAN, REEFNET_STD, with_normaliser

    t = _real_transform()
    r = with_normaliser(t, "reefnet")
    norm = [s for s in r.transforms if isinstance(s, Normalize)][0]
    assert tuple(norm.mean) == REEFNET_MEAN and tuple(norm.std) == REEFNET_STD
    assert [type(s) for s in r.transforms] == [type(s) for s in t.transforms]
    img = Image.fromarray(np.random.RandomState(0).randint(0, 256, (300, 260, 3), np.uint8))
    a, b = t(img).numpy(), r(img).numpy()
    old = [s for s in t.transforms if isinstance(s, Normalize)][0]
    for c in range(3):  # same pixels, other statistics
        raw = a[c] * old.std[c] + old.mean[c]
        np.testing.assert_allclose(b[c], (raw - REEFNET_MEAN[c]) / REEFNET_STD[c], atol=1e-4)
    with pytest.raises(ValueError, match="normaliser"):
        with_normaliser(t, "imagenet")


def test_whole_image_transform_drops_the_centre_crop_and_matches_on_squares():
    pytest.importorskip("torchvision")
    from PIL import Image
    from torchvision.transforms import CenterCrop

    from coralid.encoders import whole_image_transform

    t = _real_transform()
    w = whole_image_transform(t)
    assert not any(isinstance(s, CenterCrop) for s in w.transforms)
    rng = np.random.RandomState(1)
    square = Image.fromarray(rng.randint(0, 256, (333, 333, 3), np.uint8))
    np.testing.assert_array_equal(w(square).numpy(), t(square).numpy())
    # a wide image: the model's transform cuts its sides, the whole-image one keeps them
    wide = np.zeros((100, 300, 3), np.uint8)
    wide[:, :50] = 255
    assert t(Image.fromarray(wide)).shape == w(Image.fromarray(wide)).shape == (3, 224, 224)
    assert w(Image.fromarray(wide))[:, :, :20].mean() > t(Image.fromarray(wide))[:, :, :20].mean()


def test_preprocess_square_refuses_non_squares_and_keeps_the_normaliser():
    from PIL import Image

    from coralid.encoders import OpenClipEncoder

    t = _real_transform()
    model, _, tokenizer = _tiny_open_clip_parts()
    enc = OpenClipEncoder("tiny", device="cpu", parts=(model, t, tokenizer), normaliser="reefnet")
    sq = Image.fromarray(np.full((50, 50, 3), 120, np.uint8))
    np.testing.assert_allclose(
        enc.preprocess_square(sq).numpy(), enc.preprocess(sq).numpy(), atol=1e-6
    )
    with pytest.raises(ValueError, match="square"):
        enc.preprocess_square(Image.fromarray(np.zeros((40, 50, 3), np.uint8)))


def test_load_encoder_checks_the_normaliser_before_loading():
    with pytest.raises(ValueError, match="normaliser"):
        load_encoder("finetuned-bioclip", normaliser="imagenet")
    with pytest.raises(ValueError, match="open_clip"):
        load_encoder("siglip2", normaliser="reefnet")


def test_renormalised_shares_the_model_and_switches_only_the_normaliser():
    from PIL import Image

    from coralid.encoders import OpenClipEncoder

    t = _real_transform()
    model, _, tokenizer = _tiny_open_clip_parts()
    enc = OpenClipEncoder("tiny", device="cpu", parts=(model, t, tokenizer))
    reef = enc.renormalised("reefnet")
    assert reef.model is enc.model and reef.normaliser == "reefnet" and reef.name == "tiny"
    back = reef.renormalised("openai")
    assert back._preprocess is t
    img = Image.fromarray(np.full((30, 30, 3), 90, np.uint8))
    assert not np.allclose(reef.preprocess(img).numpy(), enc.preprocess(img).numpy())
