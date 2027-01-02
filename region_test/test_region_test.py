"""Run with: python region_test/test_region_test.py"""

import contextlib
import io
import json
import os
import re
import tempfile
import unittest

import numpy as np

import colorbench
import locate
import report
import run_test
from color_tool import ciede2000, color_difference, describe_all, lab_to_srgb, measure, srgb_to_lab
from make_images import HEIGHT, WIDTH, make_pair
from make_questions import make_question_pair

PAIRS = [make_pair(i) for i in range(40)]


class ColorTool(unittest.TestCase):
    def test_ciede2000_matches_published_values(self):
        # Reference pairs from Sharma, Wu & Dalal (2005).
        for lab1, lab2, expected in [
            ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
            ((50, 2.8361, -74.0200), (50, 0, -82.7485), 3.4412),
            ((50, 2.5, 0), (73, 25, -18), 27.1492),
            ((50, 2.5, 0), (50, 0, -2.5), 4.3065),
            ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
            ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
        ]:
            self.assertAlmostEqual(ciede2000(lab1, lab2), expected, places=4)

    def test_lab_round_trip(self):
        colors = np.random.default_rng(1).integers(0, 256, (500, 3))
        np.testing.assert_allclose(lab_to_srgb(srgb_to_lab(colors)), colors, atol=1e-6)

    def test_measure_handles_bad_boxes(self):
        image = PAIRS[0][0]["same"]
        self.assertIsNone(measure(image, (WIDTH + 5, 0, WIDTH + 50, 40)))
        self.assertIsNone(measure(image, (10, 10, 10, 10)))
        self.assertEqual(measure(image, (90, 80, 10, 20)), measure(image, (10, 20, 90, 80)))


class Images(unittest.TestCase):
    def test_pixels_match_the_labels(self):
        for images, info in PAIRS:
            box1, box2 = info["regions"][1], info["regions"][2]
            self.assertEqual(measure(images["same"], box1), measure(images["same"], box2))
            for version in images:
                for n in (1, 2):
                    self.assertEqual(measure(images[version], info["regions"][n]),
                                     info["colors"][version][n])
            self.assertTrue(4 <= info["difference"] < 14, info["difference"])

    def test_only_region_2_differs_within_a_pair(self):
        for images, info in PAIRS:
            changed = (np.asarray(images["same"]) != np.asarray(images["diff"])).any(axis=2)
            ys, xs = np.nonzero(changed)
            x1, y1, x2, y2 = info["regions"][2]
            self.assertTrue(x1 <= xs.min() and xs.max() < x2 and y1 <= ys.min() and ys.max() < y2)

    def test_surroundings_hide_the_change(self):
        """Region 2 gets darker exactly when its surroundings are darker than region 1's."""
        for images, info in PAIRS:
            light = srgb_to_lab(np.asarray(images["same"]))[..., 0]

            def around(n):
                x1, y1, x2, y2 = info["regions"][n]
                # Stripes and tiles touch other surfaces above and below, so look sideways there.
                pad = 12
                sides = [light[y1:y2, max(x1 - pad, 0):x1], light[y1:y2, x2:x2 + pad]]
                return np.mean(np.concatenate([s.ravel() for s in sides]))

            darker = sum(info["colors"]["diff"][2]) < sum(info["colors"]["same"][2])
            self.assertEqual(darker, around(2) < around(1), info)

    def test_balanced_and_repeatable(self):
        self.assertEqual(sum(info["same_is_a"] for _, info in PAIRS), 20)
        again, info = make_pair(7)
        self.assertEqual(info, PAIRS[7][1])
        self.assertEqual(again["diff"].tobytes(), PAIRS[7][0]["diff"].tobytes())
        self.assertNotEqual(make_pair(7, seed=1)[1], info)
        self.assertEqual(again["same"].size, (WIDTH, HEIGHT))


class Parsing(unittest.TestCase):
    def test_answers(self):
        for text, expected in [("(A)", "A"), ("B", "B"), ("(B) No, different colors", "B"),
                               ("**A**", "A"), ("The answer is (B).", "B"), ("A.", "A"),
                               ("A closer look shows", None), ("(A) or (B)?", None), ("", None)]:
            self.assertEqual(run_test.parse_answer(text), expected, text)

    def test_boxes(self):
        reply = '```json\n[{"bbox_2d": [1, 2, 3, 4], "label": "2"}, {"bbox_2d": [5, 6.5, 7, 8], "label": "bar 1"}]\n```'
        self.assertEqual(locate.parse_boxes(reply), {2: [1, 2, 3, 4], 1: [5, 6.5, 7, 8]})
        self.assertEqual(locate.parse_boxes("[1,2,3,4] and [5,6,7,8]"), {1: [1, 2, 3, 4], 2: [5, 6, 7, 8]})
        self.assertEqual(locate.parse_boxes("I cannot see them."), {})
        # A real reply from the first run, which used to be read as "no boxes".
        reply = ('```json\n[\n    {"bbox_2d": [50, 304, 214, 712, "1"],\n    "label": "1"},\n'
                 '    {"bbox_2d": [812, 279, 1006, 686, "2"],\n    "label": "2"}\n]\n```')
        self.assertEqual(locate.parse_boxes(reply), {1: [50, 304, 214, 712], 2: [812, 279, 1006, 686]})


class LocatingModel:
    """Gives the `first` boxes (default: half of the image each), and the truth in a crop."""

    def __init__(self, image, info, first=None):
        self.image, self.info, self.calls = image, info, 0
        self.first = first or {
            n: [0, 0, WIDTH // 2, HEIGHT] if b[0] < WIDTH // 2 else [WIDTH // 2, 0, WIDTH, HEIGHT]
            for n, b in info["regions"].items()}

    def ask(self, image, prompt, max_tokens):
        self.calls += 1
        boxes = self.first
        if image is not self.image:  # an enlarged crop: answer in the crop's own pixels
            n = 1 if "labeled 1" in prompt else 2
            _, back = locate.enlarged_crop(self.image, self.first[n])
            (left, top, _, _), (right, bottom, _, _) = back([0, 0, 0, 0]), back([1, 1, 0, 0])
            boxes = {n: [(v - o) / f for v, o, f in zip(
                self.info["regions"][n], (left, top) * 2, (right - left, bottom - top) * 2)]}
        return json.dumps([{"bbox_2d": list(b), "label": str(n)} for n, b in boxes.items()])


class Locating(unittest.TestCase):
    def test_true_regions_have_one_color_and_half_images_do_not(self):
        for images, info in PAIRS:
            for n in (1, 2):
                self.assertGreater(locate.one_color_share(images["diff"], info["regions"][n]), locate.ONE_COLOR)
            if info["kind"] == "contrast":
                self.assertLess(locate.one_color_share(images["diff"], (0, 0, WIDTH, HEIGHT)), 0.9)
        self.assertEqual(locate.one_color_share(images["diff"], (5, 5, 5, 5)), 0)

    def test_enlarged_crop(self):
        image = PAIRS[0][0]["same"]
        for box in ((0, 0, 518, 784), (0, 490, 945, 620), (500, 300, 512, 310), (900, 700, 1200, 900)):
            crop, back = locate.enlarged_crop(image, box)
            self.assertEqual((crop.width % 28, crop.height % 28), (0, 0))
            tokens = crop.width * crop.height / 28 ** 2
            self.assertTrue(locate.MIN_IMAGE_TOKENS <= tokens <= 1280, tokens)  # 1280: limit in config.py
            left, top, right, bottom = back([0, 0, *crop.size])
            self.assertTrue(0 <= left <= box[0] and 0 <= top <= box[1])
            self.assertTrue(min(box[2], WIDTH) <= right + 1e-6 <= WIDTH + 1e-3)
            self.assertTrue(min(box[3], HEIGHT) <= bottom + 1e-6 <= HEIGHT + 1e-3)
        self.assertEqual(locate.enlarged_crop(image, (WIDTH + 400, 0, WIDTH + 500, 50)), (None, None))

    def test_second_look_fixes_large_boxes(self):
        for images, info in (p for p in PAIRS if p[1]["kind"] == "contrast"):
            image = images["diff"]
            boxes = locate.zoomed_all(LocatingModel(image, info), image, "patch")
            for n in (1, 2):
                self.assertGreater(run_test.overlap(boxes[n], info["regions"][n]), 0.95)

    def test_only_doubtful_boxes_get_a_second_look(self):
        images, info = PAIRS[0]
        for boxes, looks in ((info["regions"], 0), ({**info["regions"], 1: [0, 0, WIDTH, HEIGHT]}, 1)):
            model = LocatingModel(images["diff"], info, first=boxes)
            locate.zoomed(model, images["diff"], "patch")
            self.assertEqual(model.calls, 1 + looks)


class StubModel:
    """Reads the tool's numbers perfectly, guesses "same" without them."""

    def __init__(self, info, boxes):
        self.info, self.boxes = info, boxes

    def ask(self, image, prompt, max_tokens):
        if prompt.startswith("Locate"):
            return json.dumps([{"bbox_2d": b, "label": str(n)} for n, b in self.boxes.items()])
        same = "CIEDE2000" not in prompt or "(CIEDE2000): 0.0" in prompt
        return "(A)" if same == self.info["same_is_a"] else "(B)"


class WholeRun(unittest.TestCase):
    def report_for(self, choose_boxes):
        rows = [run_test.run_image(StubModel(info, choose_boxes(info)), images[v], info, v)
                for images, info in PAIRS for v in images]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "results.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            return rows, report.build_report(path)

    def test_good_boxes(self):
        rows, text = self.report_for(lambda info: info["regions"])
        self.assertTrue(all(r["answers"]["self"]["correct"] for r in rows))
        self.assertRegex(text, r"Model alone +0\.0%")  # a constant answer gets no pair
        self.assertRegex(text, r"finds regions \+ tool +100\.0%")

    def test_no_boxes_falls_back_to_the_model_alone(self):
        rows, text = self.report_for(lambda info: {})
        self.assertTrue(all(r["answers"]["self"] == r["answers"]["baseline"] for r in rows))
        self.assertRegex(text, r"true-region measurements +100\.0%")

    def test_decision(self):
        self.assertTrue(report.decide(25, 60).startswith("GO"))
        self.assertTrue(report.decide(10, 60).startswith("FINDING"))
        self.assertTrue(report.decide(10, 10).startswith("NO GO"))
        before, after = np.zeros(10, bool), np.ones(10, bool)
        self.assertAlmostEqual(report.mcnemar(before, after), 2 / 1024)


QUESTIONS = [make_question_pair(i, seed=9) for i in range(16)]


class QuestionModel:
    """Boxes the true regions, and answers "same" unless the tool reports a difference."""

    def __init__(self, q, finds=True):
        self.q, self.finds = q, finds
        self.names = [f"thing {i}" for i in range(1, len(q["regions"]) + 1)]
        self.view, self.view_back = locate.full_view(q["image"])

    def boxes(self, names, back):
        (left, top, _, _), (right, bottom, _, _) = back([0, 0, 0, 0]), back([1, 1, 0, 0])
        return json.dumps([{"bbox_2d": [(v - o) / f for v, o, f in zip(
            self.q["regions"][self.names.index(n)], (left, top) * 2, (right - left, bottom - top) * 2)],
            "label": n} for n in names])

    def ask(self, image, prompt, max_tokens):
        if prompt.startswith("A color meter"):
            return self.boxes(self.names, self.view_back) if self.finds else "I see no such areas."
        if prompt.startswith("Locate this area: "):
            name = re.match(r"Locate this area: (.+?)\.", prompt).group(1)
            _, back = locate.enlarged_crop(self.q["image"], self.q["regions"][self.names.index(name)])
            return self.boxes([name], back)
        same = colorbench.same_option(self.q["question"], self.q["choices"])
        found = re.search(r"\(CIEDE2000\): (\d+\.\d)", prompt)
        return f"({same if not found or float(found.group(1)) < 2.5 else self.q['answer']})"


class Questions(unittest.TestCase):
    def test_report_for_the_model(self):
        text = describe_all([("left", (90, 90, 90)), ("right", (120, 120, 120))], error=2.5)
        self.assertIn("left: RGB (90, 90, 90), lightness 38.", text)
        self.assertIn("are different. The lightest is right and the darkest is left.", text)
        text = describe_all([("left", (90, 90, 90)), ("right", (91, 90, 90))], error=2.5)
        self.assertTrue(text.endswith("so these colors are the same."), text)
        parts = [("bar, part 1 of 2", (90, 90, 90)), ("bar, part 2 of 2", (120, 120, 120))]
        self.assertIn("so bar does not have one uniform color", describe_all(parts, 2.5, "bar"))
        self.assertIn("so bar has one uniform color", describe_all(parts, 50, "bar"))

    def test_repeated_names_are_numbered(self):
        reply = ('[{"bbox_2d": [1, 2, 3, 4], "label": "pill"}, {"bbox_2d": [5, 6, 7, 8], "label": "pill"}, '
                 '{"bbox_2d": [5, 6, 7, 9, "x"], "label": "hand"}]')
        self.assertEqual(locate.parse_named_boxes(reply),
                         [("pill (1)", [1, 2, 3, 4]), ("pill (2)", [5, 6, 7, 8]), ("hand", [5, 6, 7, 9])])

    def test_measuring_the_true_regions_gives_the_right_answer(self):
        for pair in QUESTIONS:
            for version, q in pair.items():
                self.assertEqual(colorbench.same_option(q["question"], q["choices"]) == q["answer"],
                                 version == "same", q["question"])
                colors = [c for _, c in colorbench.measure_regions(
                    q["image"], [(str(i), box) for i, box in enumerate(q["regions"])])]
                self.assertEqual(colorbench.cutoff_answer(q["question"], q["choices"], colors), q["answer"])

    def test_pairs_differ_only_in_the_image(self):
        for index, pair in enumerate(QUESTIONS):
            same, diff = pair["same"], pair["diff"]
            self.assertEqual((same["question"], same["choices"]), (diff["question"], diff["choices"]))
            self.assertNotEqual(same["image"].tobytes(), diff["image"].tobytes())
            self.assertEqual(make_question_pair(index, seed=9)["diff"]["image"].tobytes(), diff["image"].tobytes())

    def test_options_in_colorbench_wording(self):
        dark, light = (90, 90, 90), (120, 120, 120)
        for question, choices, colors, same, answer in [
            ("Does the color A and color B have the same color?", ["Hard to tell", "Yes", "No"], [dark, light], "B", "C"),
            ("Which circles has the darkest color?", ["All the same", "1", "2", "3"], [light, light, dark], "A", "D"),
            ("Do the tiles a and b have the same color?",
             ["Yes", "No, tile b is darker", "Hard to tell without more context", "No, tile a is darker"], [dark, light], "A", "D"),
            ("Between the stripes labeled a and b, which has the lighter color?",
             ["Stripes labeled b", "Cannot tell from the image", "Stripes labeled a", "Both are of the same color"], [dark, light], "D", "A"),
            ("Do the two pills have different colors?", ["Yes", "Cannot tell from this image", "No"], [dark, light], "C", "A"),
            ("How many pale yellow regions are in this image?", ["None", "Three"], [dark, light], None, None),
        ]:
            self.assertEqual(colorbench.same_option(question, choices), same, question)
            self.assertEqual(colorbench.cutoff_answer(question, choices, colors), answer, question)
            self.assertEqual(colorbench.cutoff_answer(question, choices, [dark, dark]), same, question)
            self.assertIsNone(colorbench.cutoff_answer(question, choices, None))

    def test_boxes_are_mapped_back_to_the_image(self):
        for q in (pair["diff"] for pair in QUESTIONS[:8]):
            found = locate.find_for_question(QuestionModel(q), q["image"], q["question"])
            self.assertEqual(len(found), len(q["regions"]))
            for (_, box), truth in zip(found, q["regions"]):
                self.assertGreater(run_test.overlap(box, truth), 0.95)

    def run_practice(self, finds):
        with tempfile.TemporaryDirectory() as folder:
            tasks = [({"pair": q["pair"], "version": v}, lambda q=q: colorbench.answer_question(QuestionModel(q, finds), q))
                     for pair in QUESTIONS[:8] for v, q in pair.items()]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                run_test.run_tasks(folder, {"a": 1}, tasks[:5])
                path = run_test.run_tasks(folder, {"a": 1}, tasks)  # continues after the first five
            self.assertIn("5 images already done, 11 to go", out.getvalue())
            return colorbench.practice_report(path), colorbench.colorbench_report(path)

    def test_whole_run(self):
        (text, passed), full = self.run_practice(finds=True)
        self.assertTrue(passed)
        self.assertRegex(text, r"Model \+ tool +100\.0%")
        self.assertRegex(text, r"Model \+ hint +0\.0%")
        self.assertRegex(full, r"Always \"same\" +50\.0% .* 100\.0% +0\.0%")

    def test_stops_when_the_tool_does_not_help(self):
        (text, passed), full = self.run_practice(finds=False)
        self.assertFalse(passed)
        self.assertIn("STOPPED", text)
        self.assertIn("nothing to compare: 16", full)


if __name__ == "__main__":
    unittest.main()
