"""Step 4: the saved wardrobe, and matching new sightings against it.

The wardrobe is just a folder:
    my_wardrobe/
        wardrobe.json      list of items with their fingerprints
        thumbnails/        one picture per item

This file uses no AI models, only maths on fingerprints, so it is fast and
easy to test.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .colors import _to_lab
from .sizes import parse_size

if TYPE_CHECKING:
    from .pipeline import DetectedItem

FINGERPRINT_MODEL = "Marqo/marqo-fashionSigLIP"  # fingerprints from different models can't be compared
MAX_VIEWS = 10  # fingerprints kept per item (different angles / days)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class SavedItem:
    id: str
    name: str
    category: str
    subtype: str
    color: str
    rgb: tuple[int, int, int]
    views: list[list[float]]
    added: str = field(default_factory=_now)
    last_seen: str = field(default_factory=_now)
    times_seen: int = 1
    thumbnail: str | None = None
    attributes: dict[str, str] = field(default_factory=dict)  # fit, sleeve, neckline, pattern, fabric...
    size: dict | None = None  # see sizes.Size: what the user typed + region-neutral value
    brand: str | None = None
    source: str = "camera"  # "camera" (seen being worn) or "photo" (phone picture of the item)

    def view_matrix(self) -> np.ndarray:
        return np.asarray(self.views, dtype=np.float32)


@dataclass
class MatchResult:
    status: str  # "match" (seen before), "maybe" (ask the user), "new", or "added" (new and saved)
    detected: "DetectedItem"
    item: SavedItem | None = None
    score: float = 0.0

    def summary(self) -> str:
        d = self.detected
        fit = d.attributes.get("fit")
        what = f"{d.color} {fit[0] + ' ' if fit else ''}{d.subtype}"
        if self.status == "match":
            return f"{what}: matches '{self.item.name}' (score {self.score:.2f}), worn again"
        if self.status == "added":
            return f"{what}: new item, saved as '{self.item.name}'"
        if self.status == "maybe":
            return f"{what}: might be '{self.item.name}' (score {self.score:.2f}), please confirm"
        best = f", closest was '{self.item.name}' at {self.score:.2f}" if self.item else ""
        return f"{what}: new item, add it?{best}"


class Wardrobe:
    """A small saved wardrobe on disk.

    Thresholds are cosine similarities between fingerprints (1.0 = identical).
    Set from a test on 40 public fashion photos (2026-12-21): at 0.88 about 91% of
    repeat sightings match and about 1.6% of different-but-similar items are
    wrongly matched; 0.82-0.88 asks the user to confirm. Will be re-tuned on Pranav's own clothes.
    """

    def __init__(
        self,
        folder: str | Path,
        match_threshold: float = 0.88,
        maybe_threshold: float = 0.82,
        keep_thumbnails: bool = False,
    ):
        # Privacy: by default we keep only fingerprints and text (no pictures).
        # keep_thumbnails=True also saves a small cut-out of the garment alone
        # (background painted gray, no face or body).
        self.folder = Path(folder)
        self.keep_thumbnails = keep_thumbnails
        self.match_threshold = match_threshold
        self.maybe_threshold = maybe_threshold
        self.items: list[SavedItem] = []
        if (self.folder / "wardrobe.json").exists():
            self.load()

    # ---------- storage ----------
    def load(self) -> None:
        data = json.loads((self.folder / "wardrobe.json").read_text())
        if data.get("fingerprint_model", FINGERPRINT_MODEL) != FINGERPRINT_MODEL:
            raise ValueError(
                f"This wardrobe was saved with {data['fingerprint_model']} fingerprints; "
                f"the code now uses {FINGERPRINT_MODEL}. Re-add the items to a new wardrobe folder."
            )
        self.items = [SavedItem(**{**d, "rgb": tuple(d["rgb"])}) for d in data["items"]]

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        data = {"version": 1, "fingerprint_model": FINGERPRINT_MODEL, "items": [asdict(i) for i in self.items]}
        (self.folder / "wardrobe.json").write_text(json.dumps(data, indent=1))

    def get(self, item_id: str) -> SavedItem:
        for item in self.items:
            if item.id == item_id or item.name == item_id:
                return item
        raise KeyError(item_id)

    def remove(self, item_id: str) -> None:
        item = self.get(item_id)
        self.items.remove(item)
        self.save()

    def set_size(self, item_id: str, size: str, region: str | None = None) -> None:
        item = self.get(item_id)
        item.size = parse_size(size, item.category, region).to_dict()
        self.save()

    def set_attribute(self, item_id: str, attribute: str, value: str) -> None:
        """Let the user correct a guess, e.g. set_attribute("navy jacket", "fit", "oversized")."""
        self.get(item_id).attributes[attribute] = value
        self.save()

    def rename(self, item_id: str, name: str) -> None:
        self.get(item_id).name = name
        self.save()

    # ---------- adding ----------
    def add(
        self,
        detected: "DetectedItem",
        name: str | None = None,
        size: str | None = None,
        region: str | None = None,
        brand: str | None = None,
    ) -> SavedItem:
        item = SavedItem(
            id=uuid.uuid4().hex[:8],
            name=name or self._default_name(detected),
            category=detected.category,
            subtype=detected.subtype,
            color=detected.color,
            rgb=tuple(detected.rgb),
            views=[v.tolist() for v in np.atleast_2d(detected.embedding)][:MAX_VIEWS],
            attributes={k: v[0] for k, v in detected.attributes.items()},
            size=parse_size(size, detected.category, region).to_dict() if size else None,
            brand=brand,
            source=getattr(detected, "source", "camera"),
        )
        if self.keep_thumbnails and detected.crop is not None:
            detected.crop.thumbnail((256, 256))
            thumbs = self.folder / "thumbnails"
            thumbs.mkdir(parents=True, exist_ok=True)
            item.thumbnail = f"thumbnails/{item.id}.jpg"
            detected.crop.convert("RGB").save(self.folder / item.thumbnail, quality=90)
        self.items.append(item)
        self.save()
        return item

    def _default_name(self, d: "DetectedItem") -> str:
        base = f"{d.color} {d.subtype}"
        taken = {i.name for i in self.items}
        if base not in taken:
            return base
        n = 2
        while f"{base} {n}" in taken:
            n += 1
        return f"{base} {n}"

    def record_sighting(self, item: SavedItem, detected: "DetectedItem") -> None:
        """Remember this sighting: bump the count and keep the new angle."""
        item.times_seen += 1
        item.last_seen = _now()
        item.views.append(np.atleast_2d(detected.embedding).mean(0).tolist())
        item.views = item.views[-MAX_VIEWS:]
        self.save()

    # ---------- matching ----------
    def score(self, item: SavedItem, detected: "DetectedItem") -> float:
        """How alike are they, 0 to 1. Best match over all saved views."""
        query = np.atleast_2d(detected.embedding).mean(0)
        query = query / max(np.linalg.norm(query), 1e-8)
        sim = float((item.view_matrix() @ query).max())
        # Small penalty if the colours are clearly different (the model is a bit
        # colour-blind under odd lighting; the pixel colour is a second opinion).
        color_gap = float(np.linalg.norm(_to_lab(np.array([item.rgb])) - _to_lab(np.array([detected.rgb]))))
        if color_gap > 35:
            sim -= 0.05
        # And if the type disagrees (jeans vs trousers), lean towards asking.
        if item.subtype != detected.subtype:
            sim -= 0.03
        return sim

    def match(self, detected: "DetectedItem") -> MatchResult:
        candidates = [i for i in self.items if i.category == detected.category]
        if not candidates:
            return MatchResult("new", detected)
        scored = sorted(((self.score(i, detected), i) for i in candidates), key=lambda x: x[0], reverse=True)
        best_score, best = scored[0]
        if best_score >= self.match_threshold:
            status = "match"
        elif best_score >= self.maybe_threshold:
            status = "maybe"
        else:
            status = "new"
        return MatchResult(status, detected, best, best_score)
