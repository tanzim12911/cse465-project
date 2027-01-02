"""Generate pairs of color-illusion images with known pixel colors.

Both images of a pair are the same scene with two regions, labeled 1 and 2.
  same: the regions have identical pixels, but the surroundings make them look different.
  diff: region 2 is changed so the surroundings hide the difference.
A model that always gives one answer therefore gets no pair fully right.

    python region_test/make_images.py --out some_folder     # to look at the images
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from color_tool import color_difference, lab_to_srgb

# Multiples of 28, so Qwen2.5-VL does not resize the image and its boxes are in image pixels.
# This size gives 37 x 28 = 1036 image tokens: below 1024 the model boxes regions badly.
WIDTH, HEIGHT = 1036, 784
KINDS = {"contrast": "patch", "gradient": "bar", "checker": "tile", "stripes": "stripe segment"}
CONTEXT = 28            # lightness gap between the regions and their surroundings
DIFFERENCE = (4.0, 12.0)  # CIEDE2000 range for "diff" images


def displayable(lab):
    rgb = lab_to_srgb(lab)
    return rgb.min() >= 0 and rgb.max() <= 255


def to_rgb(lab):
    return tuple(int(v) for v in np.rint(lab_to_srgb(lab)))


def pick_colors(rng, dark_side):
    """Region color, plus the changed color of region 2.

    A region in dark surroundings looks lighter than it is, so region 2 is really
    made darker there (and lighter in light surroundings) to hide the change.
    """
    while True:
        hue, chroma = rng.uniform(0, 2 * np.pi), rng.uniform(0, 35)
        base = np.array([rng.uniform(46, 64), chroma * np.cos(hue), chroma * np.sin(hue)])
        target = rng.uniform(*DIFFERENCE)
        sign = -1 if dark_side == 2 else 1
        changed = base.copy()
        while color_difference(to_rgb(base), to_rgb(changed)) < target:
            changed[0] += sign * 0.25
        around = [base + [d, 0, 0] for d in (-CONTEXT - 4, CONTEXT + 4)]
        if all(displayable(c) for c in (base, changed, *around)):
            return base, changed


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _scene(rng, kind, base, dark_side):
    """Background as a CIELAB array, region boxes, and region shape."""
    lab = np.tile(base, (HEIGHT, WIDTH, 1))
    shape = "box"
    dark_left = bool(rng.integers(2))
    dark, light = -CONTEXT, CONTEXT

    if kind == "contrast":
        lab[:, :WIDTH // 2, 0] += dark if dark_left else light
        lab[:, WIDTH // 2:, 0] += light if dark_left else dark
        size = int(rng.integers(150, 251))
        shape = str(rng.choice(["box", "disc"]))
        boxes = []
        for cx in (WIDTH // 4, 3 * WIDTH // 4):
            x = cx - size // 2 + int(rng.integers(-60, 61))
            y = int(rng.integers(60, HEIGHT - 60 - size))
            boxes.append((x, y, x + size, y + size))

    elif kind == "gradient":
        ramp = np.linspace(dark, light, WIDTH)
        lab[..., 0] += ramp if dark_left else ramp[::-1]
        w, h = int(rng.integers(100, 166)), int(rng.integers(240, 451))
        boxes = []
        for x in (int(rng.integers(50, 151)), WIDTH - w - int(rng.integers(50, 151))):
            y = int(rng.integers(60, HEIGHT - 60 - h))
            boxes.append((x, y, x + w, y + h))

    elif kind == "checker":
        # Dark tiles have the region's color in the light, light tiles have it in the shadow.
        xs = np.linspace(0, WIDTH, 8).round().astype(int)
        ys = np.linspace(0, HEIGHT, 6).round().astype(int)
        column = np.searchsorted(xs, np.arange(WIDTH), side="right") - 1
        row = np.searchsorted(ys, np.arange(HEIGHT), side="right") - 1
        parity = int(rng.integers(2))
        light_tile = (column[None, :] + row[:, None]) % 2 == parity
        shadow = _smooth((np.arange(WIDTH) - WIDTH * 0.42) / (WIDTH * 0.16))
        if dark_left:
            shadow = shadow[::-1]
        lab[..., 0] += CONTEXT * light_tile - CONTEXT * shadow[None, :]
        in_shadow, in_light = ((0, 1, 2), (4, 5, 6)) if dark_left else ((4, 5, 6), (0, 1, 2))

        def tile(columns, want_light):
            options = [(c, r) for c in columns for r in range(5)
                       if ((c + r) % 2 == parity) == want_light]
            c, r = options[int(rng.integers(len(options)))]
            return int(xs[c]), int(ys[r]), int(xs[c + 1]), int(ys[r + 1])

        shadowed, lit = tile(in_shadow, True), tile(in_light, False)
        # The shadowed tile is the one that looks lighter, like a region on a dark background.
        boxes = [shadowed, lit] if dark_left else [lit, shadowed]

    elif kind == "stripes":
        # White's illusion: a segment lying on a dark stripe looks lighter.
        height = HEIGHT // 8
        dark_first = int(rng.integers(2))
        for i in range(8):
            lab[i * height:(i + 1) * height, :, 0] += dark if i % 2 == dark_first else light
        w = int(rng.integers(250, 351))
        dark_rows = [i for i in range(1, 7) if i % 2 == dark_first]
        light_rows = [i for i in range(1, 7) if i % 2 != dark_first]
        rows = [int(rng.choice(dark_rows)), int(rng.choice(light_rows))]
        if not dark_left:
            rows.reverse()
        boxes = []
        for i, x in zip(rows, (int(rng.integers(60, 151)), WIDTH - w - int(rng.integers(60, 151)))):
            boxes.append((x, i * height, x + w, (i + 1) * height))
    else:
        raise ValueError(kind)

    # `boxes` is [left, right]. Give the number `dark_side` to the one in dark surroundings.
    dark_box, light_box = boxes if dark_left else boxes[::-1]
    regions = {dark_side: dark_box, 3 - dark_side: light_box}
    return lab, regions, shape


def _paint(background, regions, shape, colors, label_color):
    image = Image.fromarray(background)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=40)
    for number, (x1, y1, x2, y2) in regions.items():
        outline = (x1, y1, x2 - 1, y2 - 1)
        if shape == "disc":
            draw.ellipse(outline, fill=colors[number])
            draw.text(((x1 + x2) // 2, y1 + 10), str(number), fill=label_color, font=font, anchor="mt")
        else:
            draw.rectangle(outline, fill=colors[number])
            draw.text((x1 + 12, y1 + 10), str(number), fill=label_color, font=font, anchor="lt")
    return image


def make_pair(index, seed=0):
    """Return ({"same": image, "diff": image}, description) for one pair."""
    rng = np.random.default_rng([seed, index])
    kinds = list(KINDS)
    kind = kinds[index % len(kinds)]
    dark_side = 1 + int(rng.integers(2))
    base, changed = pick_colors(rng, dark_side)
    lab, regions, shape = _scene(rng, kind, base, dark_side)
    background = np.clip(np.rint(lab_to_srgb(lab)), 0, 255).astype(np.uint8)
    label_color = (0, 0, 0) if base[0] > 55 else (255, 255, 255)

    images, colors = {}, {}
    for version, second in (("same", base), ("diff", changed)):
        colors[version] = {1: to_rgb(base), 2: to_rgb(second)}
        images[version] = _paint(background, regions, shape, colors[version], label_color)
    return images, {
        "pair": index,
        "kind": kind,
        "regions": regions,
        "colors": colors,
        "difference": color_difference(to_rgb(base), to_rgb(changed)),
        # Alternate which option letter means "same", within every kind.
        "same_is_a": (index // len(kinds)) % 2 == 0,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    described = []
    for i in range(args.pairs):
        images, info = make_pair(i, args.seed)
        described.append(info)
        for version, image in images.items():
            image.save(os.path.join(args.out, f"{i:03d}_{info['kind']}_{version}.png"))
    with open(os.path.join(args.out, "pairs.json"), "w", encoding="utf-8") as f:
        json.dump(described, f, indent=1)
    print(f"Wrote {2 * args.pairs} images to {args.out}")
