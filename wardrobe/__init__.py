"""Mirra wardrobe recognition.

Give it a photo or a short video of someone wearing clothes. It finds the
person, cuts out each clothing item, makes a "fingerprint" for each one and
checks it against the clothes you already saved.

Quick start:
    from wardrobe import Wardrobe, scan
    closet = Wardrobe("my_wardrobe")
    for result in scan("me.jpg", closet):
        print(result.summary())
"""

from .closet import Wardrobe, SavedItem, MatchResult
from .pipeline import scan, analyze_image, analyze_video, DetectedItem

__all__ = [
    "Wardrobe",
    "SavedItem",
    "MatchResult",
    "scan",
    "analyze_image",
    "analyze_video",
    "DetectedItem",
]
