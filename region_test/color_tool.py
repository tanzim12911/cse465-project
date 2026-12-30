"""Measure the color of image regions and compare them.

The tool reports numbers only. It never says "same" or "different", so the
model still has to read the measurement and decide.
"""

import numpy as np

_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_WHITE = _TO_XYZ.sum(axis=1)  # D65, so that neutral greys get a* = b* = 0


def srgb_to_lab(rgb):
    """sRGB (0-255, last axis = channel) to CIELAB."""
    c = np.asarray(rgb, dtype=float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0) + 0.055) / 1.055) ** 2.4)
    t = c @ _TO_XYZ.T / _WHITE
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([
        116 * f[..., 1] - 16,
        500 * (f[..., 0] - f[..., 1]),
        200 * (f[..., 1] - f[..., 2]),
    ], axis=-1)


def lab_to_srgb(lab):
    """CIELAB to sRGB as unrounded 0-255 floats (outside that range = not displayable)."""
    lab = np.asarray(lab, dtype=float)
    fy = (lab[..., 0] + 16) / 116
    f = np.stack([fy + lab[..., 1] / 500, fy, fy - lab[..., 2] / 200], axis=-1)
    t = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29))
    c = (t * _WHITE) @ np.linalg.inv(_TO_XYZ).T
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    return c * 255.0


def ciede2000(lab1, lab2):
    """CIEDE2000 color difference between two CIELAB colors."""
    L1, a1, b1 = (float(v) for v in lab1)
    L2, a2, b2 = (float(v) for v in lab2)
    c_mean = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(c_mean ** 7 / (c_mean ** 7 + 25.0 ** 7)))
    a1, a2 = a1 * (1 + g), a2 * (1 + g)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360

    dh = 0.0
    h_mean = h1 + h2
    if C1 * C2 != 0:
        dh = (h2 - h1 + 180) % 360 - 180
        h_mean = (h1 + dh / 2) % 360
    dL, dC = L2 - L1, C2 - C1
    dH = 2 * np.sqrt(C1 * C2) * np.sin(np.radians(dh) / 2)
    L_mean, C_mean = (L1 + L2) / 2, (C1 + C2) / 2

    T = (1 - 0.17 * np.cos(np.radians(h_mean - 30)) + 0.24 * np.cos(np.radians(2 * h_mean))
         + 0.32 * np.cos(np.radians(3 * h_mean + 6)) - 0.20 * np.cos(np.radians(4 * h_mean - 63)))
    SL = 1 + 0.015 * (L_mean - 50) ** 2 / np.sqrt(20 + (L_mean - 50) ** 2)
    SC, SH = 1 + 0.045 * C_mean, 1 + 0.015 * C_mean * T
    RT = (-2 * np.sqrt(C_mean ** 7 / (C_mean ** 7 + 25.0 ** 7))
          * np.sin(np.radians(60 * np.exp(-(((h_mean - 275) / 25) ** 2)))))
    return float(np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2
                         + RT * (dC / SC) * (dH / SH)))


def color_difference(rgb1, rgb2):
    return ciede2000(srgb_to_lab(rgb1), srgb_to_lab(rgb2))


def middle(image, box):
    """Pixels (rows, columns, RGB) of the middle half of a box, or None if it is unusable."""
    x1, x2 = sorted((float(box[0]), float(box[2])))
    y1, y2 = sorted((float(box[1]), float(box[3])))
    if x2 <= 0 or y2 <= 0 or x1 >= image.width or y1 >= image.height:
        return None
    x1, x2 = max(x1, 0), min(x2, image.width)
    y1, y2 = max(y1, 0), min(y2, image.height)
    left, right = int(x1 + (x2 - x1) / 4), int(np.ceil(x2 - (x2 - x1) / 4))
    top, bottom = int(y1 + (y2 - y1) / 4), int(np.ceil(y2 - (y2 - y1) / 4))
    if right <= left or bottom <= top:
        return None
    return np.asarray(image.convert("RGB"))[top:bottom, left:right]


def measure(image, box):
    """Median RGB of the middle half of a box (x1, y1, x2, y2), or None if it is unusable.

    Using only the middle, and the median, keeps the result right when a box is
    slightly too large or a small label sits on the region.
    """
    pixels = middle(image, box)
    if pixels is None:
        return None
    return tuple(int(v) for v in np.median(pixels.reshape(-1, 3), axis=0))


def describe(rgb1, rgb2):
    """The text the model is shown."""
    return (
        "A color measurement tool read the pixels of both regions:\n"
        f"Region 1: RGB {tuple(rgb1)}\n"
        f"Region 2: RGB {tuple(rgb2)}\n"
        f"Color difference (CIEDE2000): {color_difference(rgb1, rgb2):.1f}"
    )
