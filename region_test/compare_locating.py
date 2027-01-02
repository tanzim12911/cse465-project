"""Which way of finding the regions works best? See locate.py for the methods.

Seed 1 compared all methods on new images, because they were designed after looking
at the mistakes on seed 0. Seed 2 then decides between the finalists. Only the
locating step runs: in the first test the model's answer matched a fixed cutoff on
the measured difference for 198 of 200 images, so pairs are scored with that cutoff.

    python region_test/compare_locating.py                          # a running llama-server
    python region_test/compare_locating.py --backend transformers   # Colab
    ... --methods clear,zoomed_all --seed 2 --pairs 200 --out results/locating_final
"""

from functools import partial

import numpy as np

from color_tool import color_difference, measure
from locate import METHODS
from make_images import KINDS
from report import gain, load_pairs, mcnemar, right_by_cutoff, wilson
from run_test import run, run_options


class Remember:
    """Answers a repeated question about the same image only once, and counts all questions."""

    def __init__(self, model):
        self.model, self.replies, self.asked = model, {}, 0

    def ask(self, image, prompt, max_tokens):
        self.asked += 1
        key = (image.tobytes(), prompt)
        if key not in self.replies:
            self.replies[key] = self.model.ask(image, prompt, max_tokens)
        return self.replies[key]


def compare_image(methods, model, image, info, version):
    model = Remember(model)
    results = {}
    for name in methods:
        model.asked = 0
        boxes = METHODS[name](model, image, KINDS[info["kind"]])
        seen = {n: measure(image, boxes[n]) if n in boxes else None for n in (1, 2)}
        results[name] = {
            "boxes": boxes,
            "calls": model.asked,
            "found": [bool(seen[n]) and color_difference(seen[n], info["colors"][version][n]) < 1
                      for n in (1, 2)],
            "measured_difference":
                color_difference(seen[1], seen[2]) if seen[1] and seen[2] else None,
        }
    return {"pair": info["pair"], "kind": info["kind"], "version": version, "methods": results,
            "replies": list(model.replies.values())}


def build_report(path):
    pairs = load_pairs(path)
    if not pairs:
        return "No complete pairs yet."
    kinds = list(dict.fromkeys(p["same"]["kind"] for p in pairs))
    rows = [row for p in pairs for row in p.values()]
    methods = list(rows[0]["methods"])
    right = {m: np.array([right_by_cutoff(p, lambda row: row["methods"][m]["measured_difference"])
                          for p in pairs]) for m in methods}
    lines = [f"{len(pairs)} pairs. A pair counts only if both of its images are judged correctly.", "",
             f"{'Method':<10}{'Pairs right':>12}  {'95% range':<11}{'Regions found':>14}"
             f"{'Calls/image':>13}  " + "".join(f"{k:>10}" for k in kinds)]
    for m in methods:
        low, high = wilson(right[m].sum(), len(pairs))
        found = 100 * np.mean([row["methods"][m]["found"] for row in rows])
        calls = np.mean([row["methods"][m]["calls"] for row in rows])
        by_kind = [100 * np.mean([r for r, p in zip(right[m], pairs) if p["same"]["kind"] == k])
                   for k in kinds]
        lines.append(f"{m:<10}{100 * right[m].mean():>11.1f}%  "
                     f"{f'{100 * low:.0f}-{100 * high:.0f}%':<11}{found:>13.1f}%{calls:>13.1f}  "
                     + "".join(f"{v:>9.0f}%" for v in by_kind))
    unread = sum(len(row["methods"][m]["boxes"]) < 2 for row in rows for m in methods)
    lines += ["", f"Answers without two readable boxes: {unread} of {len(rows) * len(methods)}", ""]
    for i, m in enumerate(methods[1:], 1):
        for earlier in methods[:i]:
            change, low, high = gain(right[earlier], right[m])
            lines.append(f"{m} vs {earlier}: {change:+.1f} points (95% range {low:+.0f} to "
                         f"{high:+.0f}, p = {mcnemar(right[earlier], right[m]):.2g})")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = run_options(__doc__, "results/compare_locating", seed=1)
    parser.add_argument("--methods", type=lambda text: text.split(","), default=list(METHODS),
                        help="comma-separated, from: " + ", ".join(METHODS))
    args = parser.parse_args()
    if not set(args.methods) <= set(METHODS):
        parser.error("--methods must come from: " + ", ".join(METHODS))
    run(args, partial(compare_image, args.methods), build_report, {"methods": args.methods})
