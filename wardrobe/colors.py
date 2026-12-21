"""Name the main colour of an item ("navy", "olive", ...) from its pixels."""

from __future__ import annotations

import numpy as np

NAMED_COLORS = {
    "black": (20, 20, 20),
    "charcoal": (60, 60, 65),
    "gray": (128, 128, 128),
    "light gray": (190, 190, 190),
    "white": (240, 240, 240),
    "cream": (240, 230, 200),
    "beige": (210, 190, 150),
    "brown": (110, 70, 40),
    "tan": (180, 140, 95),
    "red": (190, 30, 40),
    "maroon": (110, 25, 40),
    "pink": (235, 150, 175),
    "orange": (235, 120, 40),
    "yellow": (235, 210, 60),
    "olive": (110, 110, 50),
    "green": (50, 140, 70),
    "dark green": (25, 70, 40),
    "teal": (30, 120, 125),
    "light blue": (140, 180, 220),
    "blue": (40, 90, 180),
    "royal blue": (30, 80, 200),
    "sky blue": (110, 170, 230),
    "lavender": (180, 160, 220),
    "mustard": (200, 160, 40),
    "khaki": (190, 175, 130),
    "coral": (240, 120, 100),
    "off-white": (235, 230, 220),
    "navy": (25, 35, 75),
    "purple": (110, 60, 140),
}


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255) -> CIE Lab, where distances match how humans see colour."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


_NAMES = list(NAMED_COLORS)
_LAB = _to_lab(np.array(list(NAMED_COLORS.values())))


def dominant_rgb(pixels: np.ndarray) -> tuple[int, int, int]:
    """Main colour of an (N, 3) pixel array: median of the biggest colour cluster."""
    pixels = pixels.reshape(-1, 3)
    if len(pixels) > 20000:
        idx = np.random.default_rng(0).choice(len(pixels), 20000, replace=False)
        pixels = pixels[idx]
    lab = _to_lab(pixels)
    # Tiny k-means (k=3) so a logo or a shadow doesn't change the answer.
    k = min(3, len(lab))
    centers = lab[np.linspace(0, len(lab) - 1, k).astype(int)]
    for _ in range(10):
        assign = np.argmin(((lab[:, None] - centers[None]) ** 2).sum(-1), axis=1)
        centers = np.array([lab[assign == i].mean(0) if (assign == i).any() else centers[i] for i in range(k)])
    biggest = np.bincount(assign, minlength=k).argmax()
    # Folds and shadows make fabric look darker than it is, so use the
    # better-lit half of the main cluster.
    cluster, light = pixels[assign == biggest], lab[assign == biggest, 0]
    lit = cluster[light >= np.median(light)]
    return tuple(int(v) for v in np.median(lit, axis=0))


def color_name(rgb: tuple[int, int, int]) -> str:
    lab = _to_lab(np.array([rgb]))[0]
    return _NAMES[int(np.argmin(((_LAB - lab) ** 2).sum(-1)))]
