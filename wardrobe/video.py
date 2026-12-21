"""Pull a handful of sharp frames out of a phone video."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}


def is_video(path: str | Path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def sharpness(frame_bgr: np.ndarray) -> float:
    """Higher = sharper. Blurry frames (motion) score low."""
    import cv2

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def sample_frames(path: str | Path, max_frames: int = 12, max_side: int = 1024) -> list[Image.Image]:
    """Return up to `max_frames` sharp frames spread across the video.

    We split the video into equal slices and keep the sharpest frame from each.
    Phone videos are often rotated; OpenCV applies the rotation tag for us.
    """
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if total <= 0:
        raise ValueError(f"Video has no frames: {path}")

    slices = np.array_split(np.arange(total), min(max_frames, total))
    picked = []
    for frame_ids in slices:
        # Check up to 5 candidates per slice; keep the sharpest.
        best, best_score = None, -1.0
        for i in frame_ids[:: max(1, len(frame_ids) // 5)]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok:
                continue
            score = sharpness(frame)
            if score > best_score:
                best, best_score = frame, score
        if best is not None:
            picked.append(_to_pil(best, max_side))
    cap.release()
    return picked


def _to_pil(frame_bgr: np.ndarray, max_side: int) -> Image.Image:
    import cv2

    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    image.thumbnail((max_side, max_side))
    return image
