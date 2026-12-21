"""Step 3: turn a clothing item into a fingerprint (a list of 512 numbers).

We use CLIP, a model that has seen hundreds of millions of image/caption
pairs. Two photos of the same jacket give fingerprints that point in nearly
the same direction, so comparing fingerprints tells us if items match.
CLIP can also compare an image to text, which we use to guess the item type
("jacket" vs "t-shirt").
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

from . import models

# Finer item types CLIP picks between, per segmenter category.
SUBTYPES = {
    "top": ["t-shirt", "button-up shirt", "blouse", "polo shirt", "sweater", "hoodie", "jacket", "coat", "blazer", "tank top"],
    "pants": ["jeans", "trousers", "chinos", "shorts", "sweatpants", "leggings"],
    "shoes": ["sneakers", "boots", "dress shoes", "sandals", "heels"],
    "dress": ["dress"],
    "skirt": ["skirt"],
    "hat": ["cap", "beanie", "hat"],
    "bag": ["backpack", "handbag", "tote bag"],
    "scarf": ["scarf"],
    "belt": ["belt"],
    "sunglasses": ["sunglasses"],
    "item": ["t-shirt", "button-up shirt", "sweater", "hoodie", "jacket", "coat", "jeans", "trousers",
             "shorts", "dress", "skirt", "sneakers", "boots", "hat", "bag", "scarf"],
}

# Style details CLIP picks between, per category. Each value is tried in a
# caption like "a photo of a slim fit t-shirt" and the best caption wins.
# These are guesses from the picture; the user can correct them.
ATTRIBUTES = {
    "top": {
        "fit": ["slim fit", "regular fit", "oversized"],
        "sleeve": ["short sleeve", "long sleeve", "sleeveless"],
        "neckline": ["crew neck", "v-neck", "collared", "hooded", "turtleneck"],
        "pattern": ["solid", "striped", "checked", "printed graphic", "floral"],
        "fabric": ["cotton", "denim", "knit wool", "leather", "linen", "polyester"],
    },
    "pants": {
        "fit": ["skinny", "slim fit", "straight leg", "wide leg", "relaxed fit"],
        "length": ["full length", "cropped", "shorts"],
        "pattern": ["solid", "striped", "checked", "camouflage"],
        "fabric": ["denim", "cotton twill", "linen", "jersey", "leather"],
    },
    "dress": {
        "fit": ["bodycon", "a-line", "loose"],
        "length": ["mini", "knee length", "maxi"],
        "sleeve": ["sleeveless", "short sleeve", "long sleeve"],
        "pattern": ["solid", "striped", "floral", "printed"],
    },
    "skirt": {
        "length": ["mini", "knee length", "maxi"],
        "pattern": ["solid", "striped", "checked", "floral"],
    },
    "shoes": {
        "material": ["leather", "canvas", "suede", "mesh"],
    },
}

# Map a CLIP-picked subtype back to a broad category (used for flat item photos).
SUBTYPE_TO_CATEGORY = {
    s: cat for cat, subs in SUBTYPES.items() if cat != "item" for s in subs
}


def cut_out(image: Image.Image, mask: np.ndarray, background=(128, 128, 128), margin: int = 8) -> Image.Image:
    """Crop the item and paint everything that isn't the item flat gray."""
    ys, xs = np.nonzero(mask)
    t, b = max(0, ys.min() - margin), min(mask.shape[0], ys.max() + margin + 1)
    l, r = max(0, xs.min() - margin), min(mask.shape[1], xs.max() + margin + 1)
    pixels = np.asarray(image.convert("RGB"))[t:b, l:r].copy()
    pixels[~mask[t:b, l:r]] = background
    return Image.fromarray(pixels)


def context_crop(image: Image.Image, mask: np.ndarray, margin: float = 0.08) -> Image.Image:
    """Crop around the item but keep the real photo (no grey paint).

    CLIP judges type and style (sleeves, shoe kind) better on a natural
    picture; the grey cut-out is only used for the fingerprint.
    """
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    dy, dx = int((ys.max() - ys.min()) * margin) + 4, int((xs.max() - xs.min()) * margin) + 4
    return image.crop((max(0, xs.min() - dx), max(0, ys.min() - dy), min(w, xs.max() + dx), min(h, ys.max() + dy)))


def _caption(thing: str) -> str:
    """'a photo of a jacket' but 'a photo of jeans' (no 'a' before plurals)."""
    plural = thing.endswith("s") and not thing.endswith("ss")
    return f"a photo of {thing}" if plural else f"a photo of a {thing}"


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(1e-8)


def _features(output) -> "torch.Tensor":
    # transformers v4 returns a tensor, some v5 builds return an output object.
    return output if hasattr(output, "shape") else output.pooler_output


def embed_images(images: list[Image.Image]) -> np.ndarray:
    """Fingerprint for each image, as rows of unit length."""
    import torch

    processor, model = models.clip()
    inputs = processor(images=images, return_tensors="pt").to(models.device())
    with torch.no_grad():
        feats = _features(model.get_image_features(**inputs))
    return _normalize(feats.float().cpu().numpy())


@lru_cache(maxsize=64)
def _embed_texts(texts: tuple[str, ...]) -> np.ndarray:
    import torch

    processor, model = models.clip()
    inputs = processor(text=list(texts), return_tensors="pt", padding=True).to(models.device())
    with torch.no_grad():
        feats = _features(model.get_text_features(**inputs))
    return _normalize(feats.float().cpu().numpy())


def guess_subtype(embedding: np.ndarray, category: str) -> tuple[str, float]:
    """Pick the most likely item type for this fingerprint, with a confidence 0-1."""
    options = SUBTYPES.get(category, [category])
    if len(options) == 1:
        return options[0], 1.0
    texts = _embed_texts(tuple(_caption(o) for o in options))
    logits = 100.0 * texts @ embedding
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    best = int(probs.argmax())
    return options[best], float(probs[best])


def guess_attributes(embedding: np.ndarray, category: str, subtype: str) -> dict[str, tuple[str, float]]:
    """Guess style details, e.g. {"fit": ("slim fit", 0.62), "sleeve": ...}."""
    out = {}
    for attr, options in ATTRIBUTES.get(category, {}).items():
        texts = _embed_texts(tuple(_caption(f"{o} {subtype}") for o in options))
        logits = 100.0 * texts @ embedding
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        best = int(probs.argmax())
        out[attr] = (options[best], float(probs[best]))
    return out
