"""Summarize a run: python region_test/report.py results/region_test/results.jsonl"""

import json
import math
import sys

import numpy as np

SETUPS = {
    "baseline": "Model alone",
    "oracle": "Model + true-region measurements",
    "self": "Model finds regions + tool",
}
NEEDED_GAIN = 20  # points of pair accuracy, fixed before any model was run
MIN_PAIRS = 80    # fewer than this cannot reliably show a gain of that size


def wilson(successes, n, z=1.96):
    p, center = successes / n, successes / n + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (center - spread) / (1 + z * z / n)), min(1.0, (center + spread) / (1 + z * z / n))


def mcnemar(before, after):
    """Exact two-sided p-value for paired right/wrong results."""
    fixed, broken = int((after & ~before).sum()), int((before & ~after).sum())
    n = fixed + broken
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2 ** n)


def gain(before, after):
    """Gain in points with a 95% bootstrap interval over pairs."""
    change = (after.astype(int) - before.astype(int)) * 100.0
    samples = np.random.default_rng(0).integers(len(change), size=(10000, len(change)))
    low, high = np.percentile(change[samples].mean(axis=1), [2.5, 97.5])
    return change.mean(), low, high


def decide(self_gain, oracle_gain):
    if self_gain >= NEEDED_GAIN:
        return "GO: the full method works. Add ACE next."
    if oracle_gain >= NEEDED_GAIN:
        return "FINDING REGIONS IS THE BOTTLENECK: measuring helps, so try a model that locates better."
    return "NO GO: measuring does not help enough. Write the benchmark audit and test-set paper."


def load_pairs(path):
    """Complete pairs as {"same": row, "diff": row}."""
    pairs = {}
    with open(path, encoding="utf-8") as f:
        for row in map(json.loads, f):
            pairs.setdefault(row["pair"], {})[row["version"]] = row
    return [p for p in pairs.values() if len(p) == 2]


def right_by_cutoff(pair, difference_of):
    """Does calling a measured difference below 1 "same" get both images of a pair right?"""
    return all(difference_of(row) is not None and (difference_of(row) < 1) == (version == "same")
               for version, row in pair.items())


def build_report(path):
    pairs = load_pairs(path)
    if not pairs:
        return "No complete pairs yet."
    n = len(pairs)
    images = [row for p in pairs for row in p.values()]
    kinds = list(dict.fromkeys(p["same"]["kind"] for p in pairs))

    right = {s: np.array([all(v["answers"][s]["correct"] for v in p.values()) for p in pairs])
             for s in SETUPS}
    lines = [f"{n} pairs. A pair counts only if both of its images are answered correctly.", "",
             f"{'Setup':<34}{'Pairs right':>12}  {'95% range':<12}{'Same':>6}{'Diff':>6}"]
    for setup, name in SETUPS.items():
        low, high = wilson(right[setup].sum(), n)
        each = [100 * np.mean([p[v]["answers"][setup]["correct"] for p in pairs])
                for v in ("same", "diff")]
        lines.append(f"{name:<34}{100 * right[setup].mean():>11.1f}%  "
                     f"{f'{100 * low:.0f}-{100 * high:.0f}%':<12}{each[0]:>5.0f}%{each[1]:>5.0f}%")
    # What the located measurements would score with no model reading them.
    by_tool = [right_by_cutoff(p, lambda row: row["measured_difference"]) for p in pairs]
    lines.append(f"{'(found regions, fixed cutoff)':<34}{100 * np.mean(by_tool):>11.1f}%")

    lines += ["", f"{'Pairs right by image type':<34}" + "".join(f"{k:>10}" for k in kinds)]
    for setup, name in SETUPS.items():
        cells = [100 * np.mean([r for r, p in zip(right[setup], pairs) if p["same"]["kind"] == k])
                 for k in kinds]
        lines.append(f"{name:<34}" + "".join(f"{c:>9.0f}%" for c in cells))
    found = [100 * np.mean([all(r["found"].values()) for r in images if r["kind"] == k])
             for k in kinds]
    lines.append(f"{'Both regions found (per image)':<34}" + "".join(f"{c:>9.0f}%" for c in found))

    lines += [""]
    gains = {}
    for setup in ("oracle", "self"):
        gains[setup], low, high = gain(right["baseline"], right[setup])
        lines.append(f"{SETUPS[setup]} vs model alone: {gains[setup]:+.1f} points "
                     f"(95% range {low:+.0f} to {high:+.0f}, p = {mcnemar(right['baseline'], right[setup]):.2g})")
    lines += ["", decide(gains["self"], gains["oracle"]) if n >= MIN_PAIRS
              else f"No verdict: needs at least {MIN_PAIRS} pairs."]
    return "\n".join(lines)


if __name__ == "__main__":
    print(build_report(sys.argv[1]))
