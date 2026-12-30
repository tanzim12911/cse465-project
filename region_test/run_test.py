"""Does measuring colors help the model, and can it find the regions by itself?

Every image is answered in three setups:
  baseline: the model alone
  oracle:   the model, given measurements taken at the true regions
  self:     the model locates the regions, the tool measures there, the model answers

    python region_test/run_test.py                          # a running llama-server
    python region_test/run_test.py --backend transformers   # Colab, via qwen_solver.py

Results are saved after every image. Run the same command again to resume.
"""

import argparse
import base64
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

from color_tool import color_difference, describe, measure
from make_images import HEIGHT, KINDS, WIDTH, make_pair
from report import build_report

BOX_FORMAT = '{{"bbox_2d": [x1, y1, x2, y2], "label": "{}"}}'


class ServerModel:
    """A vision model behind an OpenAI-compatible server such as llama-server."""

    def __init__(self, url):
        self.url = url.rstrip("/")
        self.name = os.path.basename(self._request("/v1/models")["data"][0]["id"])

    def _request(self, path, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.url + path, data, {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            sys.exit(f"The server rejected the request: {error.read().decode(errors='replace')}")
        except urllib.error.URLError as error:
            sys.exit(f"No answer from {self.url} ({error.reason}). Is llama-server running?")

    def ask(self, image, prompt, max_tokens):
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        reply = self._request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt},
            ]}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "cache_prompt": True,  # the calls for one image share its (slow) image tokens
        })
        return reply["choices"][0]["message"]["content"] or ""


class TransformersModel:
    """The project's own 4-bit solver. Needs an NVIDIA GPU."""

    def __init__(self, model_id):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from qwen_solver import QwenSolver
        self.solver = QwenSolver(model_id)
        self.name = self.solver.model_id

    def ask(self, image, prompt, max_tokens):
        return self.solver.generate_text("", prompt, image=image, max_new_tokens=max_tokens)


def question(info, measurement=""):
    noun = KINDS[info["kind"]]
    same, different = "Yes, exactly the same color", "No, different colors"
    first, second = (same, different) if info["same_is_a"] else (different, same)
    return (
        f"The image contains a {noun} labeled 1 and a {noun} labeled 2. Do they have exactly the "
        "same color in the image file, meaning identical pixel values? Judge the actual colors, "
        "not how they look against their surroundings.\n"
        + (f"\n{measurement}\n" if measurement else "")
        + f"\n(A) {first}\n(B) {second}\n\nReply with only (A) or (B)."
    )


def locate_prompt(kind):
    noun = KINDS[kind]
    return (
        f"Locate the {noun} labeled 1 and the {noun} labeled 2. Each box must cover the whole "
        f"{noun}, not just its number. Reply with only this JSON list:\n"
        f"[{BOX_FORMAT.format(1)}, {BOX_FORMAT.format(2)}]"
    )


def parse_answer(text):
    """"A", "B", or None when the reply does not clearly pick one."""
    letters = set(re.findall(r"\(([AB])\)", text))
    if letters:
        return letters.pop() if len(letters) == 1 else None
    match = re.match(r"\W*([AB])\s*(?:[).:,*\n]|$)", text)
    return match.group(1) if match else None


def parse_boxes(text):
    """{1: box, 2: box} from the model's JSON, with missing regions left out."""
    number = r"\s*(-?\d+(?:\.\d+)?)\s*"
    box_pattern = r"\[" + ",".join([number] * 4) + r"\]"
    boxes = {}
    for entry in re.findall(r"\{[^{}]*\}", text):
        box = re.search(box_pattern, entry)
        label = re.search(r'"label"\s*:\s*"?[^"\d]*([12])\b', entry)
        if box and label:
            boxes.setdefault(int(label.group(1)), [float(v) for v in box.groups()])
    if not boxes:  # no usable labels: take the boxes in the order asked for
        found = re.findall(box_pattern, text)
        if len(found) == 2:
            boxes = {i: [float(v) for v in box] for i, box in enumerate(found, 1)}
    return boxes


def overlap(box, truth):
    """Intersection over union."""
    width = min(box[2], truth[2]) - max(box[0], truth[0])
    height = min(box[3], truth[3]) - max(box[1], truth[1])
    if width <= 0 or height <= 0:
        return 0.0
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    return width * height / (area(box) + area(truth) - width * height)


def check_vision(model):
    """Stop early if the model cannot box a plain square, which means its setup is broken."""
    print("Checking the model's vision on three easy images...")
    passed = True
    for name, box in (("red", (100, 90, 340, 330)), ("blue", (640, 390, 940, 690)),
                      ("green", (420, 210, 620, 410))):
        image = Image.new("RGB", (WIDTH, HEIGHT), "white")
        ImageDraw.Draw(image).rectangle(box, fill=name)
        start = time.time()
        reply = model.ask(image, f"Locate the {name} square. Reply with only this JSON list:\n"
                                 f"[{BOX_FORMAT.format(1)}]", 80)
        found = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", reply)
        score = overlap([float(v) for v in found.groups()], box) if found else 0.0
        passed = passed and score >= 0.5
        print(f"  {name}: overlap {score:.2f} ({'ok' if score >= 0.5 else 'FAILED'}), "
              f"{time.time() - start:.1f} s" + ("" if score >= 0.5 else f", reply: {reply[:200]!a}"))
    return passed


def run_image(model, image, info, version):
    correct = "A" if info["same_is_a"] == (version == "same") else "B"

    def answer(measurement=""):
        reply = model.ask(image, question(info, measurement), 16)
        return {"reply": reply, "correct": parse_answer(reply) == correct}

    truth = info["regions"]
    colors = {n: measure(image, truth[n]) for n in (1, 2)}
    result = {"baseline": answer(), "oracle": answer(describe(colors[1], colors[2]))}

    reply = model.ask(image, locate_prompt(info["kind"]), 160)
    boxes = parse_boxes(reply)
    seen = {n: measure(image, boxes[n]) if n in boxes else None for n in (1, 2)}
    if seen[1] and seen[2]:
        result["self"] = answer(describe(seen[1], seen[2]))
    else:  # nothing was measured, so the prompt would be identical to the baseline's
        result["self"] = dict(result["baseline"])
    return {
        "pair": info["pair"], "kind": info["kind"], "version": version,
        "difference": info["difference"], "answers": result, "locate_reply": reply,
        "overlap": {n: overlap(boxes[n], truth[n]) if n in boxes else 0.0 for n in (1, 2)},
        # A region counts as found when the tool read its true color there.
        "found": {n: bool(seen[n]) and color_difference(seen[n], colors[n]) < 1 for n in (1, 2)},
        "measured_difference": color_difference(seen[1], seen[2]) if seen[1] and seen[2] else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=["server", "transformers"], default="server")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server address")
    parser.add_argument("--model", default="7b", help="model for --backend transformers")
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="results/region_test")
    parser.add_argument("--check-only", action="store_true", help="only check the model's vision")
    args = parser.parse_args()

    model = ServerModel(args.url) if args.backend == "server" else TransformersModel(args.model)
    print(f"Model: {model.name}")
    if not check_vision(model):
        sys.exit("The model could not find plain colored squares, so results would mean nothing. "
                 "See 'If the vision check fails' in region_test/README.md.")
    if args.check_only:
        return

    os.makedirs(args.out, exist_ok=True)
    settings = {"model": model.name, "backend": args.backend, "seed": args.seed}
    settings_path = os.path.join(args.out, "settings.json")
    if os.path.exists(settings_path):
        with open(settings_path, encoding="utf-8") as f:
            saved = json.load(f)
        if saved != settings:
            sys.exit(f"{args.out} holds results for {saved}. Choose another folder with --out.")
    else:
        with open(settings_path, "w", encoding="utf-8") as f:
            json.dump(settings, f)

    results_path = os.path.join(args.out, "results.jsonl")
    done = set()
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            done = {(r["pair"], r["version"]) for r in map(json.loads, f)}
    todo = [(i, v) for i in range(args.pairs) for v in ("same", "diff") if (i, v) not in done]
    print(f"{len(done)} images already done, {len(todo)} to go.")

    start = time.time()
    with open(results_path, "a", encoding="utf-8") as f:
        for count, (index, version) in enumerate(todo, 1):
            images, info = make_pair(index, args.seed)
            f.write(json.dumps(run_image(model, images[version], info, version)) + "\n")
            f.flush()
            per_image = (time.time() - start) / count
            if count == 1 or count % 10 == 0 or count == len(todo):
                print(f"{count}/{len(todo)} images, {per_image:.1f} s each, "
                      f"about {per_image * (len(todo) - count) / 60:.0f} min left", flush=True)

    text = build_report(results_path)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
