"""The region color tool on ColorBench's 93 Color Illusion questions.

Every question is answered in three setups:
  alone: the model with ColorBench's own prompt
  hint:  also told to judge the actual pixel colors
  tool:  also given measurements of the regions that the model chose and located itself

The practice questions (make_questions.py) come first. ColorBench is only used if the tool
works there, because it can be tested fairly only once.

    python region_test/colorbench.py                          # a running llama-server
    python region_test/colorbench.py --backend transformers   # Colab

Results are saved after every question. Run the same command again to resume.
"""

import io
import json
import os
import re
from functools import partial

import numpy as np
from PIL import Image

from color_tool import describe_all, largest_difference, measure, measure_along, srgb_to_lab
from locate import find_for_question, full_view
from make_questions import LETTERS, make_question_pair
from report import gain, mcnemar, wilson
from run_test import open_model, parse_answer, run_options, run_tasks, save_report

# Chosen on practice images, like the wording of describe_all, before the tool was used on ColorBench.
MARGIN = 0.15  # share of a box left out at each edge
CUTOFF = 2.5   # smaller CIEDE2000 differences are measurement error

NEEDED_GAIN, NEEDED_SCORE = 20, 50  # practice pairs: points over `hint`, and % right

INSTRUCTION = (  # from the ColorBench paper, appendix F
    "You'll be given an image, an instruction and some options. You have to select the correct "
    "one. Do not explain your reasoning. Answer with only the letter that corresponds to the "
    "correct option. Do not repeat the entire answer.\n\n")
HINT = ("Judge the actual pixel colors in the image file, not how they look against their "
        "surroundings.\n\n")
SETUPS = {"alone": "Model alone", "hint": "Model + hint", "tool": "Model + tool",
          "cutoff": "Fixed cutoff", "always": 'Always "same"'}

# Photos that are also in RCID. All but number 23 have the opposite label there, because
# RCID records what people see and ColorBench what the pixels are.
IN_RCID = {*range(18), 20, 23, 29}


def same_option(question, choices):
    """The letter of the option that says the colors are equal, or None if there is none."""
    for letter, text in zip(LETTERS, choices):
        if re.search(r"\b(exact(ly)? )?same\b|^1 = 2 = 3$|^Yes, (all|one appears)", text):
            return letter
    if re.search(r"\b(same|uniform|different|differ|change)\b", question):
        answer = "No" if re.search(r"\b(different|differ|change)\b", question) else "Yes"
        if answer in choices:
            return LETTERS[choices.index(answer)]
    return None


def cutoff_answer(question, choices, colors):
    """What a fixed rule answers from the measured colors, or None if it cannot tell."""
    same = same_option(question, choices)
    if same is None or colors is None:
        return None
    if largest_difference(colors) < CUTOFF:
        return same
    others = {letter: text for letter, text in zip(LETTERS, choices)
              if letter != same and not re.match(r"(hard|cannot)\b", text, re.I)}
    if len(others) == 1:
        return next(iter(others))
    # Options such as "2", "No, b is darker" or "No, the left one is darker" name one region.
    light = [srgb_to_lab(c)[0] for c in colors]
    marks = re.findall(r"\b([A-Za-z]) and ([A-Za-z])\b", question)
    names = [["1", "left"], ["2", "right"], ["3"], ["4"]]
    for name, mark in zip(names, marks[0] if marks else ()):
        name.append(mark)
    for letter, text in others.items():
        named = [i for i, words in enumerate(names) if any(re.search(rf"\b{w}\b", text) for w in words)]
        lightest = re.search(r"light", text) or re.search(r"light", question)
        wanted = int(np.argmax(light) if lightest else np.argmin(light))
        if named == [wanted]:
            return letter
    return None


def load_colorbench():
    """The 93 Color Illusion questions. Downloads only the part of the dataset that has them."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    path = ("datasets/umd-zhou-lab/ColorBench@18863f1ae0fbbd90553f3caa5d09bef5993c04b1/"
            "data/test-00000-of-00002.parquet")
    return colorbench_questions(pq.read_table(path, filesystem=HfFileSystem(),
                                              filters=[("task", "==", "Color Illusion")]))


def colorbench_questions(table):
    def group(row):
        if row["question"].startswith("Does the color A and color B"):
            return "photo in RCID" if row["idx"] in IN_RCID else "other photo"
        if row["question"].startswith("Which circles"):
            return "circles"
        return "bar" if "horizontal bar" in row["question"] else "classic"
    return [{"id": row["idx"], "group": group(row), "question": row["question"],
             "choices": row["choices"], "answer": row["answer"].strip("()"),
             "image": Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")}
            for row in table.to_pylist()]


def measure_regions(image, regions):
    """[(name, RGB), ...]. A single region is measured at five points, to see if it is uniform."""
    if len(regions) == 1:
        name, box = regions[0]
        colors = measure_along(image, box, MARGIN) or []
        return [(f"{name}, part {i} of {len(colors)}", c) for i, c in enumerate(colors, 1)]
    measured = [(name, measure(image, box, MARGIN)) for name, box in regions]
    return [(name, color) for name, color in measured if color]


def answer_question(model, q):
    question, choices = q["question"], list(q["choices"])
    options = " ".join(f"({letter}) {text}" for letter, text in zip(LETTERS, choices))
    prompt = f"{question} Select from the following choices. {options}"
    letters = LETTERS[:len(choices)]
    view, _ = full_view(q["image"])
    replies = {setup: model.ask(view, INSTRUCTION + extra + prompt, 16)
               for setup, extra in (("alone", ""), ("hint", HINT))}
    regions = find_for_question(model, q["image"], question)
    measured = measure_regions(q["image"], regions)
    colors = [color for _, color in measured] if len(measured) > 1 else None
    if colors:
        whole = regions[0][0] if len(regions) == 1 else None
        told = HINT + describe_all(measured, CUTOFF, whole) + "\n\n"
        replies["tool"] = model.ask(view, INSTRUCTION + told + prompt, 16)
    else:  # nothing to compare
        replies["tool"] = replies["hint"]
    answers = {setup: parse_answer(reply, letters) for setup, reply in replies.items()}
    same = same_option(question, choices)
    # Like the tool, the rule falls back on the model when it has nothing to go on.
    answers["cutoff"] = cutoff_answer(question, choices, colors) or answers["hint"]
    answers["always"] = same
    return {
        **{k: q[k] for k in ("id", "pair", "version", "group", "question", "answer") if k in q},
        "answers": answers, "replies": replies, "regions": regions, "measured": measured,
        "difference": largest_difference(colors) if colors else None,
        "answer_is_same": same == q["answer"],
    }


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def percent(values):
    return f"{100 * np.mean(values):.1f}%" if len(values) else "-"


def table(right, groups, same):
    """Score lines: overall, by whether the correct answer is "same", and by group."""
    names = list(dict.fromkeys(groups))
    total = len(groups)
    lines = [f"{'Setup':<16}{'Right':>8}  {'95% range':<11}"
             + (f"{'Same':>8}{'Other':>8}" if same is not None else "")
             + "".join(f"{f'{g} ({groups.count(g)})':>20}" for g in names)]
    for setup, name in SETUPS.items():
        r = right[setup]
        low, high = wilson(r.sum(), total)
        lines.append(f"{name:<16}{percent(r):>8}  {f'{100 * low:.0f}-{100 * high:.0f}%':<11}"
                     + (f"{percent(r[same]):>8}{percent(r[~same]):>8}" if same is not None else "")
                     + "".join(f"{percent(r[np.array(groups) == g]):>20}" for g in names))
    lines.append("")
    for other in ("alone", "hint", "always", "cutoff"):
        change, low, high = gain(right[other], right["tool"])
        lines.append(f"{SETUPS['tool']} vs {SETUPS[other].lower()}: {change:+.1f} points (95% range "
                     f"{low:+.0f} to {high:+.0f}, p = {mcnemar(right[other], right['tool']):.2g})")
    return lines


def practice_report(path):
    """The report, and whether the tool works well enough to go on to ColorBench."""
    pairs = {}
    for row in load_rows(path):
        pairs.setdefault(row["pair"], []).append(row)
    pairs = [p for p in pairs.values() if len(p) == 2]
    right = {s: np.array([all(r["answers"][s] == r["answer"] for r in p) for p in pairs]) for s in SETUPS}
    lines = [f"Practice: {len(pairs)} pairs of questions about generated images. A pair counts only "
             "if both questions are answered correctly.", "",
             *table(right, [p[0]["group"] for p in pairs], None)]
    score = 100 * right["tool"].mean()
    passed = score >= NEEDED_SCORE and score - 100 * right["hint"].mean() >= NEEDED_GAIN
    lines += ["", "PASSED: the tool works here, so ColorBench is next." if passed else
              f"STOPPED before ColorBench: the tool needs {NEEDED_SCORE}% of the pairs and "
              f"{NEEDED_GAIN} points more than the model with the hint."]
    return "\n".join(lines), bool(passed)


def colorbench_report(path):
    rows = load_rows(path)
    right = {s: np.array([r["answers"][s] == r["answer"] for r in rows]) for s in SETUPS}
    return "\n".join([
        f"ColorBench Color Illusion: {len(rows)} questions. \"Same\" and \"Other\" split them by "
        "the kind of correct answer.", "",
        *table(right, [r["group"] for r in rows], np.array([r["answer_is_same"] for r in rows])), "",
        f"Questions where the tool had nothing to compare: {sum(r['difference'] is None for r in rows)}"])


def main():
    parser = run_options(__doc__, "results/colorbench", seed=4)
    parser.set_defaults(pairs=40)
    args = parser.parse_args()
    model = open_model(args)
    if args.check_only:
        return
    settings = {"model": model.name, "backend": args.backend, "margin": MARGIN, "cutoff": CUTOFF}

    def practice(index, version):
        return answer_question(model, make_question_pair(index, args.seed)[version])

    print("\nPractice questions")
    folder = os.path.join(args.out, "practice")
    text, passed = practice_report(run_tasks(folder, {**settings, "seed": args.seed}, [
        ({"pair": i, "version": v}, partial(practice, i, v))
        for i in range(args.pairs) for v in ("same", "diff")]))
    save_report(folder, text)
    if not passed:
        return

    print("\nColorBench")
    folder = os.path.join(args.out, "colorbench")
    path = run_tasks(folder, settings, [({"id": q["id"]}, partial(answer_question, model, q))
                                        for q in load_colorbench()])
    save_report(folder, colorbench_report(path))


if __name__ == "__main__":
    main()
