"""Command line: python -m wardrobe <command> ...

    python -m wardrobe scan photo.jpg              what's in it, and is it new?
    python -m wardrobe scan video.mp4 --add        same, and save new items
    python -m wardrobe add jacket.jpg --name "navy bomber"   save a single item photo
    python -m wardrobe list                        show saved items
    python -m wardrobe download-models             one-time model download (then fully offline)
"""

from __future__ import annotations

import argparse

from .closet import Wardrobe
from .pipeline import analyze, scan


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m wardrobe", description="Mirra wardrobe recognition")
    p.add_argument("--wardrobe", default="my_wardrobe", help="folder where the wardrobe is saved")
    p.add_argument("--keep-thumbnails", action="store_true",
                   help="also save a small picture of each garment (off by default for privacy)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scan", help="find clothes in photos/videos and match them")
    s.add_argument("paths", nargs="+")
    s.add_argument("--add", action="store_true", help="save new items and log repeat wears")
    s.add_argument("--mode", default="auto", choices=["auto", "worn", "item"])

    a = sub.add_parser("add", help="save every item found in a photo/video")
    a.add_argument("path")
    a.add_argument("--name", help="name for the item (single-item photos)")
    a.add_argument("--mode", default="auto", choices=["auto", "worn", "item"])
    a.add_argument("--size", help='size as written on the label, e.g. M, 32, "UK 9"')
    a.add_argument("--region", choices=["US", "UK", "EU", "IN"], help="size system, if not in --size")
    a.add_argument("--brand")

    z = sub.add_parser("size", help="set the size of a saved item")
    z.add_argument("item", help="item id or name")
    z.add_argument("size", help='e.g. M, 32, "EU 44"')
    z.add_argument("--region", choices=["US", "UK", "EU", "IN"])

    sub.add_parser("list", help="list saved items")
    sub.add_parser("download-models", help="one-time download of the AI models (the only online step)")
    r = sub.add_parser("remove", help="delete a saved item")
    r.add_argument("item", help="item id or name")

    args = p.parse_args(argv)
    if args.cmd == "download-models":
        from .models import download_models

        download_models()
        return
    closet = Wardrobe(args.wardrobe, keep_thumbnails=args.keep_thumbnails)

    if args.cmd == "scan":
        for path in args.paths:
            print(f"\n{path}")
            results = scan(path, closet, auto_add=args.add, mode=args.mode)
            if not results:
                print("  no clothes found")
            for res in results:
                print("  -", res.summary())
    elif args.cmd == "add":
        items = analyze(args.path, mode=args.mode)
        for i, det in enumerate(items):
            name = args.name if (args.name and len(items) == 1) else None
            single = len(items) == 1
            saved = closet.add(
                det,
                name=name,
                size=args.size if single else None,
                region=args.region,
                brand=args.brand if single else None,
            )
            style = ", ".join(saved.attributes.values())
            size = f", size {saved.size['entered']}" if saved.size else ""
            print(f"saved {saved.name} ({saved.id}){': ' + style if style else ''}{size}")
        if not items:
            print("no clothes found")
    elif args.cmd == "list":
        for it in closet.items:
            size = it.size["entered"] if it.size else "-"
            style = ", ".join(it.attributes.values())
            print(f"{it.id}  {it.name:<24} size {size:<6} seen {it.times_seen}x  {style}")
        if not closet.items:
            print("wardrobe is empty")
    elif args.cmd == "size":
        closet.set_size(args.item, args.size, args.region)
        print("size saved:", closet.get(args.item).size)
    elif args.cmd == "remove":
        closet.remove(args.item)
        print("removed")


if __name__ == "__main__":
    main()
