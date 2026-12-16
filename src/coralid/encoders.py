"""Vision-language encoders behind one small interface.

An encoder turns a PIL crop into a model input (`preprocess`), a batch of those inputs into
feature vectors (`encode_images`) and prompts into feature vectors (`encode_texts`). Features
come back as float32 numpy arrays, **not** normalized: `coralid.zero_shot` normalizes them.

The CLIP-family models run in fp32 under `torch.no_grad()` on the best available device. torch,
open_clip and transformers are imported inside the classes, so `import coralid.encoders` stays
light. (The image-only DINO encoders of the exploration direction are in `coralid.explore.dino`.)

Two options for open_clip models (genus plan of 2026-12-16, steps 2 and 3):

- `normaliser`: `"openai"` (the default) keeps the model's own validation transform untouched,
  which for the ReefNet checkpoint normalises with OpenAI CLIP's mean and spread (its
  `open_clip_config.json`). `"reefnet"` swaps only the `Normalize` step for ReefNet's training-set
  statistics, mean (0.385, 0.419, 0.341) and spread (0.162, 0.177, 0.158), as printed in ReefNet v1
  (arXiv 2510.16822v1, appendix A.3.1, "General Settings"; checked against the PDF 2026-12-16).
- `OpenClipEncoder.preprocess_square`: the same transform with the resize-shortest-side and
  centre-crop steps replaced by one resize of the whole image to the input size, for square inputs
  such as `coralid.crops.context_square`, so nothing is cut off.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

# model name -> (family, model id). The family decides how prompts are built (genera.py).
MODEL_IDS: dict[str, tuple[str, str]] = {
    "finetuned-bioclip": ("open_clip", "hf-hub:ReefNet/finetuned-bioclip"),
    "bioclip2": ("open_clip", "hf-hub:imageomics/bioclip-2"),
    "siglip2": ("siglip", "google/siglip2-so400m-patch14-384"),
}

OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)
REEFNET_MEAN = (0.385, 0.419, 0.341)  # ReefNet v1, appendix A.3.1
REEFNET_STD = (0.162, 0.177, 0.158)
NORMALISERS: dict[str, tuple[tuple[float, ...], tuple[float, ...]] | None] = {
    "openai": None,  # the model's own transform, unchanged
    "reefnet": (REEFNET_MEAN, REEFNET_STD),
}


@runtime_checkable
class Encoder(Protocol):
    """What `zero_shot` needs from a model."""

    name: str
    family: str  # "open_clip" or "siglip"

    def preprocess(self, image: Any) -> Any:
        """Turn one PIL image into a model input (a tensor)."""

    def encode_images(self, batch: Any) -> np.ndarray:
        """Encode a batch (a stacked tensor, or a list of `preprocess` outputs) to (n, d)."""

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode prompts to (n, d)."""


def pick_device() -> str:
    """`cuda` if a GPU is available, else `cpu`."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _as_batch(batch: Any, device: str) -> Any:
    import torch

    if isinstance(batch, (list, tuple)):
        batch = torch.stack(list(batch))
    return batch.to(device)


def _features_tensor(feats: Any) -> Any:
    """Some transformers versions return an output object instead of a tensor."""
    import torch

    return feats if isinstance(feats, torch.Tensor) else feats.pooler_output


def _to_numpy(feats: Any) -> np.ndarray:
    return feats.detach().float().cpu().numpy()


def _check_normaliser(normaliser: str) -> None:
    if normaliser not in NORMALISERS:
        raise ValueError(f"Unknown normaliser {normaliser!r}; use one of {sorted(NORMALISERS)}")


def transform_steps(transform: Any) -> list[Any]:
    """The steps of a torchvision `Compose` (or `[transform]` for a single step)."""
    return list(getattr(transform, "transforms", [transform]))


def with_normaliser(transform: Any, normaliser: str) -> Any:
    """`transform` with its `Normalize` step set to `normaliser` (`"openai"`: returned unchanged).

    Raises if the transform has no `Normalize` step, or more than one.
    """
    _check_normaliser(normaliser)
    stats = NORMALISERS[normaliser]
    if stats is None:
        return transform
    from torchvision.transforms import Compose, Normalize

    steps = transform_steps(transform)
    found = [i for i, t in enumerate(steps) if isinstance(t, Normalize)]
    if len(found) != 1:
        raise ValueError(f"expected one Normalize step, found {len(found)} in {transform}")
    steps[found[0]] = Normalize(mean=stats[0], std=stats[1])
    return Compose(steps)


def whole_image_transform(transform: Any) -> Any:
    """`transform` with its resize and centre crop replaced by one resize of the whole image.

    open_clip's validation transform resizes the shortest side to the input size and then
    centre-crops the long side. Here the first `Resize` becomes `Resize((size, size))` with the
    same interpolation and antialiasing, and every `CenterCrop` is dropped, so a square input
    is resized whole (for a square, the result equals the original transform's). Raises if the
    transform has no `Resize` step.
    """
    from torchvision.transforms import CenterCrop, Compose, Resize

    steps = transform_steps(transform)
    resize = [i for i, t in enumerate(steps) if isinstance(t, Resize)]
    if not resize:
        raise ValueError(f"no Resize step in {transform}")
    old = steps[resize[0]]
    size = old.size[0] if isinstance(old.size, (list, tuple)) else old.size
    steps[resize[0]] = Resize(
        (int(size), int(size)), interpolation=old.interpolation, antialias=old.antialias
    )
    return Compose([t for t in steps if not isinstance(t, CenterCrop)])


class OpenClipEncoder:
    """An open_clip model (BioCLIP, the ReefNet fine-tune of BioCLIP, BioCLIP 2)."""

    family = "open_clip"

    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        *,
        parts: tuple[Any, Any, Any] | None = None,
        normaliser: str = "openai",
    ) -> None:
        """Load `model_id`. `parts=(model, preprocess, tokenizer)` skips loading (for tests).

        `normaliser`: `"openai"` keeps the model's transform; `"reefnet"` swaps its `Normalize`.
        """
        _check_normaliser(normaliser)
        self.name = model_id
        self.device = device or pick_device()
        self.normaliser = normaliser
        if parts is None:
            import open_clip

            logger.info("Loading %s (open_clip) on %s", model_id, self.device)
            model, _, preprocess = open_clip.create_model_and_transforms(model_id)
            tokenizer = open_clip.get_tokenizer(model_id)
        else:
            model, preprocess, tokenizer = parts
        self.model = model.to(self.device).eval()
        self._base_preprocess = preprocess
        self._preprocess = with_normaliser(preprocess, normaliser)
        self._square = None  # built on first use of preprocess_square
        self._tokenizer = tokenizer

    def renormalised(self, normaliser: str) -> OpenClipEncoder:
        """Another encoder on the same loaded model (no second copy), with another normaliser."""
        other = OpenClipEncoder(
            self.name,
            self.device,
            parts=(self.model, self._base_preprocess, self._tokenizer),
            normaliser=normaliser,
        )
        return other

    def preprocess(self, image: Any) -> Any:
        """The model's own validation transform (with the chosen normaliser)."""
        return self._preprocess(image)

    def preprocess_square(self, image: Any) -> Any:
        """A square image resized whole to the input size, no centre crop (same normaliser).

        Raises for an image whose width and height differ.
        """
        width, height = image.size
        if width != height:
            raise ValueError(f"preprocess_square needs a square image, got {width}x{height}")
        if self._square is None:
            self._square = whole_image_transform(self._preprocess)
        return self._square(image)

    def encode_images(self, batch: Any) -> np.ndarray:
        """Image features of a batch, float32, not normalized."""
        import torch

        with torch.no_grad():
            return _to_numpy(self.model.encode_image(_as_batch(batch, self.device)))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Text features of prompts, float32, not normalized."""
        import torch

        tokens = self._tokenizer(list(texts)).to(self.device)
        with torch.no_grad():
            return _to_numpy(self.model.encode_text(tokens))


class SiglipEncoder:
    """A SigLIP 2 model through transformers (`AutoProcessor` / `AutoModel`)."""

    family = "siglip"

    def __init__(
        self,
        model_id: str,
        device: str | None = None,
        *,
        parts: tuple[Any, Any] | None = None,
    ) -> None:
        """Load `model_id`. `parts=(model, processor)` skips loading (for tests)."""
        self.name = model_id
        self.device = device or pick_device()
        if parts is None:
            from transformers import AutoModel, AutoProcessor

            logger.info("Loading %s (transformers) on %s", model_id, self.device)
            processor = AutoProcessor.from_pretrained(model_id)
            model = AutoModel.from_pretrained(model_id)
        else:
            model, processor = parts
        self.model = model.to(self.device).eval()
        self._processor = processor

    def preprocess(self, image: Any) -> Any:
        """Pixel values of one image, without the batch dimension."""
        return self._processor(images=image, return_tensors="pt")["pixel_values"].squeeze(0)

    def encode_images(self, batch: Any) -> np.ndarray:
        """Image features of a batch, float32, not normalized."""
        import torch

        with torch.no_grad():
            feats = self.model.get_image_features(pixel_values=_as_batch(batch, self.device))
            return _to_numpy(_features_tensor(feats))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Text features of prompts (padded to max length, as SigLIP was trained)."""
        import torch

        inputs = self._processor(text=list(texts), return_tensors="pt", padding="max_length")
        inputs = inputs.to(self.device)
        with torch.no_grad():
            return _to_numpy(_features_tensor(self.model.get_text_features(**inputs)))


def load_encoder(model: str, device: str | None = None, normaliser: str = "openai") -> Encoder:
    """Load one of the known models by name: finetuned-bioclip, bioclip2 or siglip2.

    `normaliser` (open_clip models only): `"openai"` (default, the model's own transform) or
    `"reefnet"`.
    """
    try:
        family, model_id = MODEL_IDS[model]
    except KeyError:
        raise ValueError(f"Unknown model '{model}'; choose from {sorted(MODEL_IDS)}") from None
    _check_normaliser(normaliser)
    if family != "open_clip" and normaliser != "openai":
        raise ValueError(f"normaliser {normaliser!r} is for open_clip models only")
    encoder = (
        OpenClipEncoder(model_id, device, normaliser=normaliser)
        if family == "open_clip"
        else SiglipEncoder(model_id, device)
    )
    encoder.name = model
    return encoder
