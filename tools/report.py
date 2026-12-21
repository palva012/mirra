"""Make a results picture for each photo: the photo, then every item found
with its cut-out, name, style guesses and match result.

    python tools/report.py photo1.jpg photo2.jpg --out results/ [--wardrobe folder]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from wardrobe import Wardrobe, scan
from wardrobe.pipeline import load_image

COLORS = {"match": (0, 140, 80), "added": (60, 60, 60), "new": (60, 60, 60), "maybe": (200, 90, 0)}
LABELS = {"match": "WORN AGAIN", "added": "NEW, SAVED", "new": "NEW", "maybe": "PLEASE CONFIRM"}


def _font(size: int, bold: bool = False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def render(photo: Image.Image, results, title: str) -> Image.Image:
    W, row_h, thumb = 1200, 230, 200
    photo = photo.copy()
    photo.thumbnail((520, 900))
    rows_h = max(len(results), 1) * row_h
    H = max(photo.height, rows_h) + 110
    page = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(page)
    d.text((30, 25), title, fill="black", font=_font(34, True))
    page.paste(photo, (30, 90))
    x0, y = 590, 90
    if not results:
        d.text((x0, y), "No clothes found", fill="black", font=_font(28))
    for r in results:
        det = r.detected
        crop = det.crop.copy()
        crop.thumbnail((thumb, thumb))
        box = Image.new("RGB", (thumb, thumb), (128, 128, 128))
        box.paste(crop, ((thumb - crop.width) // 2, (thumb - crop.height) // 2))
        page.paste(box, (x0, y))
        tx = x0 + thumb + 20
        d.text((tx, y), LABELS[r.status], fill=COLORS[r.status], font=_font(20, True))
        d.text((tx, y + 30), f"{det.color} {det.subtype}", fill="black", font=_font(28, True))
        line = y + 72
        if r.status in ("match", "maybe") and r.item:
            d.text((tx, line), f"looks like '{r.item.name}' ({r.score:.2f})", fill="black", font=_font(20))
            line += 30
        for k, (v, p) in det.attributes.items():
            d.text((tx, line), f"{k}: {v}  ({p:.0%} sure)", fill=(80, 80, 80), font=_font(18))
            line += 24
        y += row_h
    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--wardrobe", default=None, help="wardrobe folder (default: a fresh one in --out)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    closet = Wardrobe(args.wardrobe or out / "wardrobe")
    for i, path in enumerate(args.photos, 1):
        results = scan(path, closet, auto_add=True)
        page = render(load_image(path, max_side=1400), results, f"Photo {i}: {Path(path).stem}")
        page.save(out / f"result_{i}_{Path(path).stem}.jpg", quality=88)
        print("wrote", out / f"result_{i}_{Path(path).stem}.jpg")


if __name__ == "__main__":
    main()
