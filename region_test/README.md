# Region measurement test

A go/no-go experiment: does Qwen2.5-VL answer color illusions better when it is given measured colors, and can it find the right regions by itself?

It generates 100 image pairs with known pixel colors. In each pair one image has two identical regions and the other has a small, hidden difference. Every image is answered in three setups:

| Setup | What the model gets |
| --- | --- |
| Model alone | The image and the question |
| Model + true-region measurements | Also the measured colors of the correct regions |
| Model finds regions + tool | The model boxes the regions, the tool measures there, then the model answers |

A pair counts only if both images are answered correctly, so always giving the same answer scores 0%.

## Decision rule (fixed before any run)

- **Setup 3 beats setup 1 by 20+ points:** go. Build the full method and add ACE.
- **Only setup 2 does:** finding regions is the bottleneck. Try a model that locates better.
- **Neither does:** write the benchmark audit and test-set paper instead.

## Results so far

First run, 2026-12-30 (Qwen2.5-VL-7B, 4-bit, Colab T4, 100 pairs, seed 0): **go**.

| Setup | Pairs right |
| --- | --- |
| Model alone | 4% |
| Model + true-region measurements | 100% |
| Model finds regions + tool | 70% |
| Found regions with a fixed cutoff, no model answer | 70% |

The remaining errors come from finding the regions, mostly in the stripes (32%) and checkerboard (72%) scenes: the model tends to box a whole stripe or half of the image. Because a fixed cutoff does as well as the model's own answer, any later method has to be compared with that cutoff.

## Finding the regions

`compare_locating.py` compares ways of finding the regions (listed in `locate.py`). First comparison (Colab T4, 100 new pairs, seed 1):

| Method | Pairs right | Model calls per image |
| --- | --- | --- |
| plain (original wording) | 73% | 1.0 |
| clear (better wording) | 81% | 1.0 |
| zoomed (second look at doubtful boxes) | 83% | 1.3 |
| zoomed_all (second look at every box) | 86% | 2.9 |

These scores are slightly too low. Replies such as `[50, 304, 214, 712, "1"]` were wrongly read as "no boxes", which cost `plain` 1 pair and the other methods up to 6 pairs each. That is fixed, and raw replies are now saved. In the first go/no-go run the same bug cost one pair: the fixed-cutoff score is 71%, not 70%.

The rule set before that run (a method needing more calls must win by 5 points) left `clear` and `zoomed_all` open: `zoomed_all` beats `clear` by exactly 5 points but `zoomed` by only 3.

**Deciding run, rule fixed in advance:** `clear` against `zoomed_all` on 200 new pairs (seed 2). `zoomed_all` is used if it beats `clear` by at least 5 points, otherwise `clear`.

```
python region_test/compare_locating.py --methods clear,zoomed_all --seed 2 --pairs 200 --out results/locating_final
```

Result (Colab T4, 2027-01-02): **`zoomed_all` is the chosen method.** It wins by 9.5 points (95% range 6 to 14, p = 2e-5).

| Method | Pairs right | 95% range | Contrast | Gradient | Checkerboard | Stripes |
| --- | --- | --- | --- | --- | --- | --- |
| clear | 85.5% | 80-90% | 96% | 100% | 84% | 62% |
| zoomed_all | 95.0% | 91-97% | 98% | 100% | 96% | 86% |

Every reply was readable. In 3 of the 190 pairs `zoomed_all` got right, one box was on the wrong area and the answer was right by luck, so 93.5% is the stricter score. All 10 wrong pairs failed on the image with identical regions, where a misplaced box makes them look different.

The method is now frozen: it should not be changed after looking at ColorBench results.

## ColorBench Color Illusion

`colorbench.py` runs the method on ColorBench's 93 Color Illusion questions. Unlike our own images, most of these have no numbered regions, so the model gets the question and decides itself what to measure:

1. It names and boxes every area that matters for the question.
2. It looks again at an enlarged crop around each box, as in `zoomed_all`.
3. The tool measures each area. If there is only one, such as a bar, it measures five points along it. It reports the colors, whether they differ by more than the measurement error, and which is lightest and darkest.
4. The model answers with this report in the prompt.

| Setup | What it is |
| --- | --- |
| Model alone | ColorBench's own prompt |
| Model + hint | Also told to judge the actual pixel colors |
| Model + tool | Also given the measurements |
| Fixed cutoff | No model answer: a difference below 2.5 means "same". Falls back on the model with the hint if there is nothing to compare |
| Always "same" | Scores 54 of 93 (58.1%), as much as the best model in the ColorBench paper |

**Practice first.** The run starts with 40 new pairs of questions about generated images in the same format (`make_questions.py`, seed 4): marked textured surfaces, rows of shapes, single bars, and pairs of objects. ColorBench is only used if the tool gets at least 50% of these pairs right and 20 points more than the model with the hint. This matters because ColorBench can be tested fairly only once.

**Rule for ColorBench, fixed in advance:** the method is a success if the tool beats both the model with the hint and always "same", each with p < 0.05.

### Result (Colab T4, 2027-01-02)

Practice passed: the tool got 85% of the 40 pairs right, the model with the hint 0%.

**On ColorBench the success rule was not met.** The tool clearly beats the same model without it, but not always "same".

| Setup | Right | Correct answer is "same" (54) | Other answer (39) |
| --- | --- | --- | --- |
| Model alone | 37.6% | 50.0% | 20.5% |
| Model + hint | 40.9% | 53.7% | 23.1% |
| Model + tool | **62.4%** | 57.4% | 69.2% |
| Fixed cutoff | 59.1% | 57.4% | 61.5% |
| Always "same" | 58.1% | 100% | 0% |

- Tool against model + hint: +21.5 points (95% range 9 to 34, p = 0.002).
- Tool against always "same": +4.3 points (95% range -11 to 19, p = 0.67).

Two further analyses were chosen after seeing the result, so they are exploratory:

- The average of the two right-hand columns is 63.3% with the tool (95% range 53 to 73), 38.4% for the model with the hint, and 50% for always "same".
- The circle and bar questions form 20 matched pairs. The tool gets both questions right in 9 of them, every setup without measurements in none (p = 0.004).

Where the 35 errors come from:

- **26 from the regions.** Small objects on a large background got a box around the whole background (pills, plus signs, stripes), some boxes only held the printed letter, sometimes only one of two regions was named, and on 7 circle questions the gradient next to a circle was boxed.
- **9 from the cutoff.** In 7 bars the color really changes, but only by 1.4 to 2.0, below the 2.5 cutoff that was chosen for textured surfaces. Two photos measured 2.6 and 3.4 although the answer is "same". One cutoff does not fit both flat and textured areas.

ColorBench has now been used. Changes made in response to these errors have to be developed on practice images and tested on new data. A second ColorBench run must be reported as a second run.

What to keep in mind when reading the result:

- The method was designed knowing ColorBench's questions, images and correct answers, and the practice questions imitate their format. The settings (2.5 cutoff, 15% margin, wording of the report) were chosen on practice images only, and this method had not been run on ColorBench before. An earlier pixel check had: with regions placed by hand-written rules, pixel colors separated all 71 template questions, so it was known that measuring can work there.
- 93 questions reliably show only gains of about 20 points.
- 71 of the 93 questions follow three templates. The report lists them separately from the 22 classic illusions.
- 21 of the 30 photos are also in RCID, 20 of them with the opposite label, because RCID records what people see and ColorBench what the pixels are. They are listed separately too.

## Run on an Intel Arc A750 (Windows)

You need a current Intel graphics driver, Python 3.10+, about 6 GB of disk space, and most of the card's 8 GB free, so close games and other GPU programs.

1. Download `llama-<version>-bin-win-vulkan-x64.zip` from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and unzip it.
2. In that folder, start the model. The first start downloads about 5.5 GB.

   ```powershell
   .\llama-server.exe -hf ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M -ngl 99 -c 4096 -np 1
   ```

   If the PC also has integrated graphics, run `.\llama-server.exe --list-devices` and add `-dev` with the Arc's name, for example `-dev Vulkan0`.
3. Leave it running. In a second terminal, from the project folder:

   ```powershell
   pip install numpy "pillow>=10.1"
   python region_test/run_test.py --pairs 4 --out results/region_trial
   python region_test/run_test.py
   ```

   The first run is a short trial that shows the real speed. The second is the full test, which should take roughly 20-45 minutes on an A750 (an estimate, not yet measured). It can be stopped at any time; run the same command again to continue.

The report is printed at the end and saved to `results/region_test/report.txt`.

### If the vision check fails

The run starts by asking the model to box three plain squares. If it can't, image processing is broken on that setup and any results would be meaningless. Restart the server with `--no-mmproj-offload`, which runs image processing on the CPU (slower). If it then passes, the graphics driver or the Vulkan build is at fault, so update the driver or try the `win-sycl-x64` build.

## Run on Colab

Open `region_test/colab.ipynb`, choose the test in the first code cell, choose a T4 GPU and run all cells. The runtime disconnects by itself when the run ends, after saving everything to Google Drive. The notebook clones this branch from GitHub, so the branch must be pushed first.

Colab and the A750 use different 4-bit versions of the model, so don't mix their results in one table.

## Files

- `make_images.py`: generates the image pairs. Run it with `--out some_folder` to look at them.
- `color_tool.py`: measures a region and describes the result in numbers. It never says "same" or "different".
- `run_test.py`: runs the three setups.
- `locate.py`: ways for the model to find the regions.
- `compare_locating.py`: compares them.
- `colorbench.py`: runs the method on ColorBench, after practice questions.
- `make_questions.py`: generates the practice questions. Run it with `--out some_folder` to look at them.
- `report.py`: scores a results file.
- `test_region_test.py`: unit tests.

## Limits

- The scenes are synthetic and simple. A pass shows the idea can work, not that it works on photos.
- Differences are in lightness only, from about 4 to 12 CIEDE2000 units.
- In the checkerboard scenes, other tiles share the regions' color, which gives the model an extra clue.
