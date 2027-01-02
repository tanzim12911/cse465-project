"""Ways for the model to find the two labeled regions.

  plain:   ask once (the first test used this)
  clear:   ask once, saying exactly what to box
  zoomed:  like clear, then look again at an enlarged crop around each box in which the
           tool sees mixed colors
  zoomed_all: like zoomed, but look again at every box

No method uses the true regions.
"""

import math
import re

import numpy as np

from color_tool import measure, middle, srgb_to_lab

BOX_FORMAT = '{{"bbox_2d": [x1, y1, x2, y2], "label": "{}"}}'
ONE_COLOR = 0.97         # share of the measured area that must have the measured color
MIN_IMAGE_TOKENS = 1024  # Qwen2.5-VL boxes regions badly below this; one token is 28 x 28 pixels
MAX_REGIONS = 8          # per question; more than this is the model repeating itself
# Four numbers after a bracket. What follows them may be a stray label.
BOX = r"\[" + ",".join([r"\s*(-?\d+(?:\.\d+)?)\s*"] * 4) + r"[,\]]"


def parse_boxes(text):
    """{1: box, 2: box} from the model's JSON, with missing regions left out.

    The JSON is often slightly off, such as [50, 304, 214, 712, "1"], so only the four
    numbers after each bracket and the labels are read.
    """
    boxes = {}
    for entry in re.findall(r"\{[^{}]*", text):
        box = re.search(BOX, entry)
        label = re.search(r'"label"\s*:\s*"?[^"\d]*([12])\b', entry)
        if box and label:
            boxes.setdefault(int(label.group(1)), [float(v) for v in box.groups()])
    if not boxes:  # no usable labels: take the boxes in the order asked for
        found = re.findall(BOX, text)
        if len(found) == 2:
            boxes = {i: [float(v) for v in box] for i, box in enumerate(found, 1)}
    return boxes


def one_color_share(image, box):
    """Share of the measured area that has the measured color; 0 if the box is unusable."""
    color = measure(image, box)
    if color is None:
        return 0.0
    difference = np.abs(srgb_to_lab(middle(image, box)) - srgb_to_lab(color)).max(axis=-1)
    return float((difference < 3).mean())


def plain_prompt(noun):
    return (
        f"Locate the {noun} labeled 1 and the {noun} labeled 2. Each box must cover the whole "
        f"{noun}, not just its number. Reply with only this JSON list:\n"
        f"[{BOX_FORMAT.format(1)}, {BOX_FORMAT.format(2)}]"
    )


def clear_prompt(noun, numbers=(1, 2)):
    which = " and ".join(f"the {noun} labeled {n}" for n in numbers)
    return (
        f"Locate {which}. The number is printed on the {noun} itself. Box only the area of one "
        "flat color that the number is printed on, and stop where that color ends. Do not "
        "include the background or anything else around it. Reply with only this JSON "
        f"list:\n[{', '.join(BOX_FORMAT.format(n) for n in numbers)}]"
    )


def plain(model, image, noun):
    return parse_boxes(model.ask(image, plain_prompt(noun), 160))


def clear(model, image, noun):
    return parse_boxes(model.ask(image, clear_prompt(noun), 160))


def enlarged_crop(image, box, margin=0.5):
    """The box plus a margin, enlarged for the model, and a function that maps boxes back.

    The margin is wide so that a box on the wrong neighbor still shows the right region.
    """
    x1, x2 = sorted((box[0], box[2]))
    y1, y2 = sorted((box[1], box[3]))
    # At least 160 pixels, so that a tiny box still shows some of its surroundings.
    pad_x, pad_y = (max((b - a) * margin, (160 - (b - a)) / 2) for a, b in ((x1, x2), (y1, y2)))
    left, top = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
    right, bottom = min(image.width, math.ceil(x2 + pad_x)), min(image.height, math.ceil(y2 + pad_y))
    if right - left < 8 or bottom - top < 8:
        return None, None
    crop = image.crop((left, top, right, bottom))
    scale = math.sqrt(MIN_IMAGE_TOKENS * 28 * 28 / (crop.width * crop.height))
    size = [math.ceil(side * scale / 28) * 28 for side in crop.size]
    fx, fy = crop.width / size[0], crop.height / size[1]

    def back(b):
        return [left + b[0] * fx, top + b[1] * fy, left + b[2] * fx, top + b[3] * fy]
    return crop.resize(size), back


def zoomed(model, image, noun, every_box=False):
    boxes = clear(model, image, noun)
    for n, box in list(boxes.items()):
        if not every_box and one_color_share(image, box) >= ONE_COLOR:
            continue
        crop, back = enlarged_crop(image, box)
        if crop is None:
            continue
        reply = parse_boxes(model.ask(crop, clear_prompt(noun, (n,)), 80))
        if n in reply:
            closer = back(reply[n])
            # Keep the first box if the second look is less uniform.
            if one_color_share(image, closer) >= min(ONE_COLOR, one_color_share(image, box)):
                boxes[n] = closer
    return boxes


def zoomed_all(model, image, noun):
    return zoomed(model, image, noun, every_box=True)


METHODS = {"plain": plain, "clear": clear, "zoomed": zoomed, "zoomed_all": zoomed_all}


# The functions below do the same for any question, without knowing which regions it is about.

def parse_named_boxes(text):
    """[(name, box), ...] from the model's JSON, in the order given."""
    found = []
    for entry in re.findall(r"\{[^{}]*", text):
        box = re.search(BOX, entry)
        name = re.search(r'"label"\s*:\s*"([^"]+)"', entry)
        if box and name:
            found.append((name.group(1).strip(), [float(v) for v in box.groups()]))
    names = [name for name, _ in found]
    return [(f"{name} ({names[:i].count(name) + 1})" if names.count(name) > 1 else name, box)
            for i, (name, box) in enumerate(found)]


def question_prompt(question):
    return (
        "A color meter will be used to answer this question about the image:\n"
        f'"{question}"\n'
        "Locate every area that has to be measured, each with its own box and a short name that "
        "tells it apart from the others. Box only the area of one flat color, and stop where that "
        "color ends. Reply with only a JSON list in this form:\n"
        f"[{BOX_FORMAT.format('name')}, ...]"
    )


def closer_prompt(name):
    return (
        f"Locate this area: {name}. Box only the area of one flat color, and stop where that "
        "color ends. Do not include the background or anything else around it. Reply with only "
        f"this JSON list:\n[{BOX_FORMAT.format(name)}]"
    )


def full_view(image):
    """The whole image at a size the model boxes well, and a function that maps boxes back."""
    return enlarged_crop(image, (0, 0, image.width, image.height), margin=0)


def find_for_question(model, image, question):
    """zoomed_all for any question: [(name, box), ...]."""
    view, back = full_view(image)
    regions = []
    for name, box in parse_named_boxes(model.ask(view, question_prompt(question), 400))[:MAX_REGIONS]:
        box = back(box)
        crop, crop_back = enlarged_crop(image, box)
        if crop is None:
            continue
        reply = parse_named_boxes(model.ask(crop, closer_prompt(name), 80))
        if reply:
            closer = crop_back(reply[0][1])
            # Keep the first box if the second look is less uniform.
            if one_color_share(image, closer) >= min(ONE_COLOR, one_color_share(image, box)):
                box = closer
        regions.append((name, box))
    return regions
