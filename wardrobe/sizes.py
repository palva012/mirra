"""Clothing sizes the user types in, stored in a region-neutral way.

The camera can't read a size, so the user enters it when adding an item
(later: read it from a photo of the label). People type sizes in many
systems: "M", "L", "32", "UK 9", "EU 44", "IN 40". We keep exactly what they
typed, plus a common "canonical" value so items from different countries can
be compared:

- tops / dresses / skirts: letter size XXS..XXXL
- pants: waist in inches
- shoes: EU shoe size

Number conversions are approximate (brands differ); good enough to compare.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

LETTERS = ["XXS", "XS", "S", "M", "L", "XL", "XXL", "XXXL"]
LETTER_ALIASES = {"2XL": "XXL", "3XL": "XXXL", "SMALL": "S", "MEDIUM": "M", "LARGE": "L"}
REGIONS = ["US", "UK", "EU", "IN"]

# Men's shoe size -> EU size (approximate).
_SHOE_TO_EU = {"US": lambda s: s + 33.0, "UK": lambda s: s + 33.5, "IN": lambda s: s + 33.5, "EU": lambda s: s}
# Men's tops: chest-based numeric sizes -> letter (EU suit-style 44-58, US/UK/IN chest inches 34-48).
_EU_TOP = {44: "XS", 46: "S", 48: "M", 50: "L", 52: "XL", 54: "XXL", 56: "XXXL"}
_IN_TOP = {34: "XS", 36: "S", 38: "M", 40: "L", 42: "XL", 44: "XXL", 46: "XXXL"}  # also US/UK chest inches


@dataclass
class Size:
    entered: str  # exactly what the user typed, e.g. "UK 9"
    region: str | None  # US / UK / EU / IN, if known
    canonical: str | None  # "M", "waist 32", "EU 43", or None if unknown

    def to_dict(self) -> dict:
        return asdict(self)


def parse_size(text: str, category: str, region: str | None = None) -> Size:
    """Turn "M", "32", "uk 9", "EU 44" into a Size. Never fails; unknowns keep canonical=None."""
    raw = text.strip()
    t = raw.upper()
    m = re.match(r"^(US|UK|EU|IN)\s*(.*)$", t)
    if m:
        region, t = m.group(1), m.group(2).strip()
    region = region.upper() if region else None
    t = LETTER_ALIASES.get(t, t)

    if t in LETTERS:
        return Size(raw, region, t)

    num = re.match(r"^(\d+(?:\.\d+)?)", t)
    if not num:
        return Size(raw, region, None)
    n = float(num.group(1))

    if category == "shoes":
        eu = _SHOE_TO_EU.get(region or ("EU" if n > 30 else "US"))(n)
        return Size(raw, region, f"EU {eu:g}")
    if category == "pants":
        # EU trouser sizes (44-60) are roughly waist inches + 16.
        waist = n - 16 if (region == "EU" or n >= 44) else n
        return Size(raw, region, f"waist {waist:g}")
    if category in ("top", "dress", "skirt"):
        table = _EU_TOP if (region == "EU" or n >= 44 and region is None) else _IN_TOP
        letter = table.get(int(round(n)))
        return Size(raw, region, letter)
    return Size(raw, region, None)
