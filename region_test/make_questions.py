"""Practice questions in ColorBench's format, about generated images with known colors.

They cover what the images in make_images.py do not: regions without a number on them,
rows of several objects, a single bar that may change color, and textured surfaces.
Every scene is a pair again. In "same" the colors are equal, in "diff" one of them differs
by 4 to 12 CIEDE2000 and the surroundings hide it.

    python region_test/make_questions.py --out some_folder     # to look at them
"""

import argparse
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from color_tool import lab_to_srgb
from make_images import CONTEXT, displayable, pick_colors

GROUPS = ("marked", "row", "bar", "objects")
LETTERS = "ABCDEF"


def _draw(draw, shape, box, color):
    x1, y1, x2, y2 = box
    points = {
        "triangle": [(0.5, 0), (1, 1), (0, 1)],
        "diamond": [(0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)],
        "plus sign": [(a, b) for a, b in (
            (.33, 0), (.67, 0), (.67, .33), (1, .33), (1, .67), (.67, .67),
            (.67, 1), (.33, 1), (.33, .67), (0, .67), (0, .33), (.33, .33))],
        "star": [(0.5 + r * np.sin(i * np.pi / 5), 0.5 - r * np.cos(i * np.pi / 5))
                 for i in range(10) for r in ((0.5, 0.25)[i % 2],)],
    }
    if shape == "circle":
        draw.ellipse(box, fill=color)
    elif shape == "square":
        draw.rectangle(box, fill=color)
    else:
        draw.polygon([(x1 + a * (x2 - x1), y1 + b * (y2 - y1)) for a, b in points[shape]], fill=color)


def _rgb_image(lab):
    return np.clip(np.rint(lab_to_srgb(lab)), 0, 255).astype(np.uint8)


def _color(lab):
    return tuple(int(v) for v in _rgb_image(lab))


def _two_sides(rng, darker, changed_left, width, height):
    """Lightness added to each half, so that the surroundings hide the change."""
    dark_left = changed_left == darker
    sides = np.full((height, width), float(CONTEXT))
    sides[:, :width // 2] = -CONTEXT if dark_left else CONTEXT
    sides[:, width // 2:] = CONTEXT if dark_left else -CONTEXT
    return sides


def _marked(rng, base, changed, darker):
    """Two textured surfaces with letters on them, as in an edited photo."""
    width, height = 1000, 640
    changed_left = bool(rng.integers(2))
    coarse = Image.fromarray(rng.normal(0, 2.5, (8, 12)).astype(np.float32))
    texture = np.asarray(coarse.resize((width, height), Image.BICUBIC)) + rng.normal(0, 2, (height, width))
    lab = np.tile(base, (height, width, 1))
    lab[..., 0] += _two_sides(rng, darker, changed_left, width, height) + texture
    names = [("A", "B"), ("P", "Q"), ("X", "Y"), ("a", "b")][int(rng.integers(4))]
    boxes = []
    for center in (width // 4, 3 * width // 4):
        w, h = int(rng.integers(200, 321)), int(rng.integers(200, 361))
        x, y = center - w // 2 + int(rng.integers(-60, 61)), int(rng.integers(40, height - 40 - h))
        boxes.append((x, y, x + w, y + h))
    images = {}
    for version in ("same", "diff"):
        scene = lab.copy()
        for left, (x1, y1, x2, y2) in zip((True, False), boxes):
            part = texture[y1:y2, x1:x2]
            scene[y1:y2, x1:x2] = changed if version == "diff" and left == changed_left else base
            scene[y1:y2, x1:x2, 0] += part - np.median(part)
        image = Image.fromarray(_rgb_image(scene))
        for name, (x1, y1, x2, y2) in zip(names, boxes):
            ImageDraw.Draw(image).text(((x1 + x2) / 2, (y1 + y2) / 2), name, anchor="mm",
                                       fill="white" if base[0] < 55 else "black",
                                       font=ImageFont.load_default(size=36))
        images[version] = image
    dark_name = names[0] if changed_left == darker else names[1]
    question = [
        (f"Do the areas marked {names[0]} and {names[1]} have the same color?", "Yes", ["No"]),
        (f"Are the surfaces marked {names[0]} and {names[1]} different in color?", "No", ["Yes"]),
        (f"Do the surfaces {names[0]} and {names[1]} have the same shade?", "Yes, exactly the same",
         [f"No, {n} is darker" for n in sorted(names, key=lambda n: n != dark_name)]),
    ][int(rng.integers(3))]
    return images, boxes, question


def _row(rng, base, changed, darker):
    """A row of shapes on a gradient. The one at the end may be the darkest or lightest."""
    width, height, count = 1000, int(rng.integers(220, 401)), int(rng.integers(3, 5))
    shape = str(rng.choice(["circle", "square", "triangle"]))
    dark_left = bool(rng.integers(2))
    ramp = np.linspace(-CONTEXT, CONTEXT, width)
    lab = np.tile(base, (height, width, 1))
    lab[..., 0] += ramp if dark_left else ramp[::-1]
    size, y = int(rng.integers(80, 121)), int(rng.integers(40, height - 160))
    boxes = [(x - size // 2, y, x + size // 2, y + size)
             for x in (int(width * (i + 1) / (count + 1)) for i in range(count))]
    odd = 0 if dark_left == darker else count - 1
    images = {}
    for version in ("same", "diff"):
        images[version] = Image.fromarray(_rgb_image(lab))
        for i, box in enumerate(boxes):
            _draw(ImageDraw.Draw(images[version]), shape, box,
                  _color(changed if version == "diff" and i == odd else base))
    numbers = [str(i + 1) for i in range(count)]
    return images, boxes, (
        f"Which {shape} is the {'darkest' if darker else 'lightest'}? The {shape}s are numbered "
        "from left to right, starting at 1.", "They are all the same",
        sorted(numbers, key=lambda n: n != numbers[odd]))


def _bar(rng, base, changed, darker):
    """One bar on a gradient. Its color may drift from one end to the other."""
    width, height = 1000, int(rng.integers(220, 401))
    dark_left, vertical = bool(rng.integers(2)), bool(rng.integers(2))
    ramp = np.linspace(-CONTEXT, CONTEXT, width)
    lab = np.tile(base, (height, width, 1))
    lab[..., 0] += ramp if dark_left else ramp[::-1]
    w, h = int(rng.integers(500, 801)), int(rng.integers(40, 81))
    x, y = int(rng.integers(60, width - 60 - w)), int(rng.integers(40, height - 40 - h))
    images = {}
    for version in ("same", "diff"):
        scene = lab.copy()
        scene[y:y + h, x:x + w] = base
        if version == "diff":
            share = np.linspace(1, 0, w) if dark_left == darker else np.linspace(0, 1, w)
            scene[y:y + h, x:x + w] += share[None, :, None] * (changed - base)
        pixels = _rgb_image(scene)
        images[version] = Image.fromarray(np.ascontiguousarray(
            pixels.transpose(1, 0, 2) if vertical else pixels))
    name = "vertical" if vertical else "horizontal"
    question = [(f"Is the {name} bar one uniform color?", "Yes", ["No"]),
                (f"Does the color change along the {name} bar?", "No", ["Yes"])][int(rng.integers(2))]
    return images, [(y, x, y + h, x + w) if vertical else (x, y, x + w, y + h)], question


def _objects(rng, base, changed, darker):
    """Two unmarked objects on backgrounds of different colors."""
    width, height = 800, 440
    changed_left = bool(rng.integers(2))
    lab = np.tile(base, (height, width, 1))
    lab[..., 0] += _two_sides(rng, darker, changed_left, width, height)
    for half in (slice(0, width // 2), slice(width // 2, width)):
        while True:
            hue, chroma = rng.uniform(0, 2 * np.pi), rng.uniform(10, 35)
            tint = lab[0, half.start].copy()
            tint[1:] = chroma * np.cos(hue), chroma * np.sin(hue)
            if displayable(tint):
                break
        lab[:, half] = tint
    shape = str(rng.choice(["plus sign", "star", "diamond", "triangle"]))
    boxes = []
    for center in (width // 4, 3 * width // 4):
        size = int(rng.integers(130, 221))
        x = center - size // 2 + int(rng.integers(-40, 41))
        y = int(rng.integers(30, height - 30 - size))
        boxes.append((x, y, x + size, y + size))
    images = {}
    for version in ("same", "diff"):
        images[version] = Image.fromarray(_rgb_image(lab))
        for left, box in zip((True, False), boxes):
            _draw(ImageDraw.Draw(images[version]), shape, box,
                  _color(changed if version == "diff" and left == changed_left else base))
    sides = ["left", "right"] if changed_left == darker else ["right", "left"]
    question = [
        (f"Do the two {shape}s have the same color?", "Yes", ["No"]),
        (f"Do the two {shape}s have different colors?", "No", ["Yes"]),
        (f"Are both {shape}s the same color?", "Yes", [f"No, the {s} one is darker" for s in sides]),
    ][int(rng.integers(3))]
    return images, boxes, question


def make_question_pair(index, seed):
    """Two questions with the same wording, options and scene: {"same": ..., "diff": ...}.

    `regions` holds the true boxes. It is for checking only and is never given to a model.
    """
    rng = np.random.default_rng([seed, index, 1])
    group = GROUPS[index % len(GROUPS)]
    darker = bool(rng.integers(2))  # whether the changed region is darker or lighter
    base, changed = pick_colors(rng, dark_side=2 if darker else 1)
    images, regions, (question, same, others) = globals()["_" + group](rng, base, changed, darker)
    choices = [same, *others, str(rng.choice(["Hard to tell", "Cannot tell from the image"]))]
    order = [choices[i] for i in rng.permutation(len(choices))]
    return {version: {
        "id": f"{index}-{version}", "pair": index, "version": version, "group": group,
        "question": question, "choices": order, "answer": LETTERS[order.index(right)],
        "image": images[version], "regions": regions,
    } for version, right in (("same", same), ("diff", others[0]))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for i in range(args.pairs):
        for version, q in make_question_pair(i, args.seed).items():
            q["image"].save(os.path.join(args.out, f"{i:03d}_{q['group']}_{version}.png"))
            print(q["id"], q["question"], q["choices"], q["answer"])
