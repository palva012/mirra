"""Step 2: colour in every pixel by what it is (shirt, pants, shoes, skin...).

The segmenter labels each pixel with one of 18 classes. We merge them into
clothing categories and throw away skin, hair and background.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from . import models

# Model class number -> our clothing category. Classes not listed (background,
# hair, face, arms, legs) are not clothes and are ignored.
CLASS_TO_CATEGORY = {
    1: "hat",
    3: "sunglasses",
    4: "top",  # shirts, t-shirts, jackets and coats all land here
    5: "skirt",
    6: "pants",
    7: "dress",
    8: "belt",
    9: "shoes",  # left shoe
    10: "shoes",  # right shoe
    16: "bag",
    17: "scarf",
}
CATEGORIES = sorted(set(CLASS_TO_CATEGORY.values()))
ARM_SKIN = [14, 15]
LEG_SKIN = [12, 13]


def parse(image: Image.Image) -> np.ndarray:
    """Label every pixel with a class number (see CLASS_TO_CATEGORY, ARM_SKIN, LEG_SKIN)."""
    import torch

    processor, model = models.segmenter()
    inputs = processor(images=image, return_tensors="pt").to(models.device())
    with torch.no_grad():
        logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(
        logits, size=(image.height, image.width), mode="bilinear", align_corners=False
    )
    return logits.argmax(dim=1)[0].cpu().numpy()


def clothing_masks(labels: np.ndarray, min_fraction: float = 0.005) -> dict[str, np.ndarray]:
    """{category: True/False mask} for each clothing item. Tiny bits are dropped as noise."""
    masks: dict[str, np.ndarray] = {}
    for class_id, category in CLASS_TO_CATEGORY.items():
        mask = labels == class_id
        masks[category] = masks[category] | mask if category in masks else mask
    min_pixels = min_fraction * labels.size
    return {c: m for c, m in masks.items() if m.sum() >= min_pixels}


def segment_clothes(image: Image.Image, min_fraction: float = 0.005) -> dict[str, np.ndarray]:
    return clothing_masks(parse(image), min_fraction)


def sleeve_length(labels: np.ndarray) -> tuple[str, float] | None:
    """Measure sleeves instead of guessing: how much bare arm shows next to the top.

    Long sleeves cover the arms, so almost no arm skin is visible. Returns
    (answer, confidence) or None if there is no top or the arms are hidden.
    """
    top = (labels == 4).sum()
    arms = np.isin(labels, ARM_SKIN).sum()
    if top == 0 or top + arms < 500:
        return None
    ratio = arms / (top + arms)
    if ratio < 0.10:
        return "long sleeve", 0.9
    if ratio < 0.30:
        return ("three-quarter sleeve", 0.6) if ratio < 0.16 else ("short sleeve", 0.8)
    return "sleeveless", 0.7


def leg_length(labels: np.ndarray) -> tuple[str, float] | None:
    """Shorts vs cropped vs full-length, from how much bare leg shows below the pants."""
    pants = (labels == 6).sum()
    legs = np.isin(labels, LEG_SKIN).sum()
    if pants == 0:
        return None
    ratio = legs / (pants + legs)
    if ratio < 0.06:
        return "full length", 0.85
    if ratio < 0.30:
        return "cropped", 0.7
    return "shorts", 0.85
