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

Open `region_test/colab.ipynb`, choose a T4 GPU and run all cells. The runtime disconnects by itself when the run ends, after saving everything to Google Drive. The notebook clones this branch from GitHub, so the branch must be pushed first.

Colab and the A750 use different 4-bit versions of the model, so don't mix their results in one table.

## Files

- `make_images.py`: generates the image pairs. Run it with `--out some_folder` to look at them.
- `color_tool.py`: measures a region and describes the result in numbers. It never says "same" or "different".
- `run_test.py`: runs the three setups.
- `report.py`: scores a results file.
- `test_region_test.py`: unit tests.

## Limits

- The scenes are synthetic and simple. A pass shows the idea can work, not that it works on photos.
- Differences are in lightness only, from about 4 to 12 CIEDE2000 units.
- In the checkerboard scenes, other tiles share the regions' color, which gives the model an extra clue.
