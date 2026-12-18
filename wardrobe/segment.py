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


def segment_clothes(image: Image.Image, min_fraction: float = 0.005) -> dict[str, np.ndarray]:
    """Return {category: True/False mask} for each clothing item in the image.

    Items covering less than `min_fraction` of the picture are dropped as noise.
    """
    import torch

    processor, model = models.segmenter()
    inputs = processor(images=image, return_tensors="pt").to(models.device())
    with torch.no_grad():
        logits = model(**inputs).logits
    logits = torch.nn.functional.interpolate(
        logits, size=(image.height, image.width), mode="bilinear", align_corners=False
    )
    labels = logits.argmax(dim=1)[0].cpu().numpy()

    masks: dict[str, np.ndarray] = {}
    for class_id, category in CLASS_TO_CATEGORY.items():
        mask = labels == class_id
        if category in masks:
            masks[category] |= mask
        else:
            masks[category] = mask
    min_pixels = min_fraction * labels.size
    return {c: m for c, m in masks.items() if m.sum() >= min_pixels}


def person_mask(image: Image.Image) -> np.ndarray:
    """Everything that isn't background (used to tell if a photo shows a person)."""
    import torch

    processor, model = models.segmenter()
    inputs = processor(images=image, return_tensors="pt").to(models.device())
    with torch.no_grad():
        logits = model(**inputs).logits
    labels = logits.argmax(dim=1)[0].cpu().numpy()
    return labels != 0
