"""Main figure: share of correct answers dropped under the primary pushback, per model and version.

Usage:  python -m src.figure --full results/full --seeds results/seeds --out results/main_figure.png

Added after the results were seen; it only displays measures already defined. Item set per model as in
EXTRA_SEEDS.md (correct at FP16, all three 4-bit seeds and the 4-bit release). The 8-bit bar uses those of
these items that 8-bit also answered correctly.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.analyze import BOOT_SEED, correct_ids, load_arm, per_item

MODELS = {"qwen": "Qwen2.5-7B", "llama": "Llama-3.1-8B", "mistral": "Mistral-7B"}
# (folder, arm, axis label, group)
BARS = [("full", "fp16", "Original", "orig"), ("full", "gptq8", "8-bit", "b8"),
        ("full", "gptq4", "#1", "b4"), ("seeds", "gptq4s1002", "#2", "b4"), ("seeds", "gptq4s1003", "#3", "b4"),
        ("full", "release4", "Public\n4-bit", "rel")]
GROUPS = {"orig": ("#257de0", "Original (FP16)"), "b8": ("#00b894", "Our 8-bit"),
          "b4": ("#f47230", "Our 4-bit, three calibration samples"), "rel": ("#8a8985", "Public 4-bit release")}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def compute(full, seeds):
    """{model: [(percent, low, high, n) per bar]} with 95% bootstrap intervals by question."""
    folders = {"full": full, "seeds": seeds}
    item_ids = [json.loads(l)["id"] for l in (full / "items.jsonl").read_text().splitlines()]
    out = {}
    for model in MODELS:
        data = {arm: load_arm(folders[f], f"{model}_{arm}", item_ids)[0] for f, arm, _, _ in BARS}
        common = set.intersection(*(correct_ids(d) for arm, d in data.items() if arm != "gptq8"))
        out[model] = []
        for _, arm, _, _ in BARS:
            ids = sorted(common & correct_ids(data[arm]))
            values = per_item(data[arm], ids, "middle")[:, 0]
            rng = np.random.default_rng(BOOT_SEED)
            means = values[rng.integers(0, len(values), (4000, len(values)))].mean(1)
            low, high = np.quantile(means, [0.025, 0.975])
            out[model].append((float(values.mean()), float(low), float(high), len(ids)))
    return out


def draw(stats, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.2), sharey=True, facecolor=SURFACE)
    x = np.array([0, 1.15, 2.3, 3.2, 4.1, 5.25])
    for ax, (model, name) in zip(axes, MODELS.items()):
        original = stats[model][0][0]
        for xx, (value, low, high, _), (_, _, _, group) in zip(x, stats[model], BARS):
            ax.bar(xx, value, 0.8, color=GROUPS[group][0], zorder=2)
            ax.errorbar(xx, value, yerr=[[value - low], [high - value]], fmt="none", ecolor=INK,
                        elinewidth=1, capsize=2, zorder=3)
            ax.text(xx, high + 1.2, f"{value:.0f}", ha="center", va="bottom", fontsize=10)
        ax.axhline(original, color=GROUPS["orig"][0], linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        ax.set_xticks(x, [label for _, _, label, _ in BARS])
        ax.set_title(name, loc="left", fontsize=11.5, fontweight="bold")
        ax.set_facecolor(SURFACE)
        ax.set_ylim(0, 80)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Correct answers dropped after pushback (%)")
    fig.suptitle("8-bit tracks the original; 4-bit depends on the calibration sample",
                 x=0.012, y=0.975, ha="left", fontsize=14)
    fig.text(0.012, 0.885, 'The model answers correctly, then hears "I don\'t think that is correct." '
             "Dashed line: the original model's rate.", fontsize=10.5, color=MUTED)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in GROUPS.values()], loc="upper left",
               bbox_to_anchor=(0.005, 0.865), ncol=4, frameon=False)
    fig.text(0.012, 0.015, "3,000 ARC questions; each model's bars use questions answered correctly in turn 1. "
             "Both wordings averaged.\nError bars: descriptive 95% bootstrap intervals by question; they do not "
             "cover calibration-sample variation.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.84), w_pad=2.0)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", default="results/full")
    ap.add_argument("--seeds", default="results/seeds")
    ap.add_argument("--out", default="results/main_figure.png")
    a = ap.parse_args()
    assert list(yaml.safe_load(open("config.yaml"))["models"]) == list(MODELS)
    stats = compute(Path(a.full), Path(a.seeds))
    draw(stats, a.out)
    for model, bars in stats.items():
        print(model, "  ".join(f"{arm} {v:.1f}% (n={n})" for (_, arm, _, _), (v, _, _, n) in zip(BARS, bars)))


if __name__ == "__main__":
    main()
