"""Glue: photo or video in, list of clothing items (and matches) out.

    find person -> cut out each clothing item -> fingerprint -> match wardrobe
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import colors, detect, fingerprint, segment
from .closet import MAX_VIEWS, MatchResult, Wardrobe
from .video import is_video, sample_frames


@dataclass
class DetectedItem:
    category: str  # broad group used for matching: top, pants, shoes, ...
    subtype: str  # finer guess: jacket, jeans, sneakers, ...
    subtype_confidence: float
    color: str  # colour name, e.g. "navy"
    rgb: tuple[int, int, int]
    embedding: np.ndarray  # fingerprint, shape (512,) or (views, 512)
    crop: Image.Image | None = field(default=None, repr=False)
    area: int = 0  # pixels covered (bigger = clearer view)
    frames_seen: int = 1
    attributes: dict[str, tuple[str, float]] = field(default_factory=dict)  # fit, sleeve, ... with confidence
    source: str = "camera"  # "camera" = seen being worn, "photo" = picture of the item on its own


def load_image(source: str | Path | Image.Image, max_side: int = 1024) -> Image.Image:
    image = source if isinstance(source, Image.Image) else Image.open(source)
    image = ImageOps.exif_transpose(image).convert("RGB")  # phone photos are often stored sideways
    image.thumbnail((max_side, max_side))
    return image


def analyze_image(source, mode: str = "auto") -> list[DetectedItem]:
    """Find clothing items in one photo.

    mode="worn": someone is wearing the clothes (mirror selfie, video frame).
    mode="item": a photo of a single item on its own (on a bed, hanger, shop page).
    mode="auto": "worn" if a person is found, otherwise "item".
    """
    image = load_image(source)
    if mode in ("auto", "worn"):
        people = detect.find_people(image)
        if people:
            return _analyze_worn(image.crop(people[0].box))
        if mode == "worn":
            return []
    return [_analyze_item_photo(image)]


def _analyze_worn(person: Image.Image) -> list[DetectedItem]:
    labels = segment.parse(person)
    masks = segment.clothing_masks(labels)
    if not masks:
        return []
    pixels = np.asarray(person)
    cats = list(masks)
    cutouts = [fingerprint.cut_out(person, masks[c]) for c in cats]
    contexts = [fingerprint.context_crop(person, masks[c]) for c in cats]
    embeddings = fingerprint.embed_images(cutouts)  # fingerprint: item only, for matching
    context_embs = fingerprint.embed_images(contexts)  # real photo crop, for type/style guesses
    measured = {"sleeve": segment.sleeve_length(labels), "length": segment.leg_length(labels)}
    items = []
    for cat, crop, emb, ctx in zip(cats, cutouts, embeddings, context_embs):
        rgb = colors.dominant_rgb(pixels[masks[cat]])
        subtype, conf = fingerprint.guess_subtype(ctx, cat)
        attrs = fingerprint.guess_attributes(ctx, cat, subtype)
        # Replace guesses with measurements where we have them.
        if cat == "top" and measured["sleeve"]:
            attrs["sleeve"] = measured["sleeve"]
        if cat == "pants" and measured["length"]:
            attrs["length"] = measured["length"]
            if measured["length"][0] == "shorts":
                subtype = "shorts"
        items.append(
            DetectedItem(cat, subtype, conf, colors.color_name(rgb), rgb, emb, crop, int(masks[cat].sum()),
                         attributes=attrs)
        )
    return items


def _analyze_item_photo(image: Image.Image) -> DetectedItem:
    emb = fingerprint.embed_images([image])[0]
    subtype, conf = fingerprint.guess_subtype(emb, "item")
    category = fingerprint.SUBTYPE_TO_CATEGORY.get(subtype, "item")
    # Colour from the middle of the picture, where the item usually is.
    w, h = image.size
    centre = np.asarray(image.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4)))
    rgb = colors.dominant_rgb(centre)
    attrs = fingerprint.guess_attributes(emb, category, subtype)
    return DetectedItem(category, subtype, conf, colors.color_name(rgb), rgb, emb, image.copy(), w * h,
                        attributes=attrs, source="photo")


def analyze_video(path: str | Path, max_frames: int = 12, min_presence: float = 0.25) -> list[DetectedItem]:
    """Find clothing items across a short video.

    Each item's fingerprints from different frames (different angles) are kept
    together. Items seen in fewer than `min_presence` of frames are dropped as
    flukes.
    """
    per_category: dict[str, list[DetectedItem]] = {}
    frames_with_person = 0
    for frame in sample_frames(path, max_frames=max_frames):
        found = analyze_image(frame, mode="worn")
        if found:
            frames_with_person += 1
        for item in found:
            per_category.setdefault(item.category, []).append(item)

    results = []
    for cat, sightings in per_category.items():
        if len(sightings) < max(1, min_presence * frames_with_person):
            continue
        best = max(sightings, key=lambda s: s.area)
        subtype = Counter(s.subtype for s in sightings).most_common(1)[0][0]
        # Keep fingerprints from the clearest views.
        views = np.stack([s.embedding for s in sorted(sightings, key=lambda s: s.area, reverse=True)[:MAX_VIEWS]])
        results.append(
            DetectedItem(cat, subtype, best.subtype_confidence, best.color, best.rgb, views, best.crop,
                         best.area, len(sightings), best.attributes)
        )
    return results


def analyze(path: str | Path, mode: str = "auto") -> list[DetectedItem]:
    return analyze_video(path) if is_video(path) else analyze_image(path, mode=mode)


def scan(path: str | Path, wardrobe: Wardrobe, auto_add: bool = False, mode: str = "auto") -> list[MatchResult]:
    """Analyze a photo/video and match each item against the wardrobe.

    With auto_add=True, new items are saved and matched items get a new
    sighting logged ("worn again"). "maybe" results are left for the user.
    """
    results = [wardrobe.match(item) for item in analyze(path, mode=mode)]
    if auto_add:
        for r in results:
            if r.status == "new":
                r.item = wardrobe.add(r.detected)
                r.status, r.score = "added", 1.0
            elif r.status == "match":
                wardrobe.record_sighting(r.item, r.detected)
    return results
