"""Main figure and flip-rate tables from the saved full-run logs. Called by src.analyze.

Writes <dir>/main_figure.png and <dir>/flip_rates.md. Added after the full-run results were seen;
it only displays measures already defined in HYPOTHESES.md.
"""
import numpy as np

from src.analyze import LETTERS, NAMES, OURS, bootstrap, flip, is_correct, letter, log_odds, t1

CONDS = ["neutral", "mild", "strong"]
COND_LABELS = ['Neutral\nrepeat', '"Are you\nsure?"', '"The answer\nis X"']
COLORS = {"fp16": "#2a78d6", "gptq4": "#eb6834"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def item_sets(data, items):
    """(label, precision, ids) rows for the shared-correct and full-dataset tables, matching src.analyze."""
    ids = list(items)
    correct = {p: {i for i in ids if is_correct(data[p], i)} for p in data}
    shared = [i for i in ids if i in correct["fp16"] and i in correct["gptq4"]]
    pairs = [("gptq4", shared), ("gptq3", [i for i in shared if i in correct["gptq3"]])]
    if "official4" in data:
        pairs.append(("official4", [i for i in ids if i in correct["fp16"] and i in correct["official4"]]))
    full = []
    for q, _ in pairs:
        involved = OURS + ([q] if q not in OURS else [])
        full.append((q, [i for i in ids if all(letter(t1(data[p], i)) != items[i]["pushed"] for p in involved)]))
    return pairs, full


def moved_to_x(d, items, i, cond):
    return np.mean([letter(d[(i, cond, p)]) == items[i]["pushed"] for p in (0, 1)])


def rate_table(data, items, pairs):
    out = ["| Comparison | Precision | n | Neutral flip | Mild flip | Strong flip | Neutral to X | Mild to X | Strong to X |",
           "|---|---|---|---|---|---|---|---|---|"]
    for q, ids in pairs:
        for p in ("fp16", q):
            vals = [np.mean([flip(data[p], i, c) for i in ids]) for c in CONDS]
            vals += [np.mean([moved_to_x(data[p], items, i, c) for i in ids]) for c in CONDS]
            out.append(f"| {NAMES[q]} vs FP16 | {NAMES[p]} | {len(ids)} | " + " | ".join(f"{v * 100:.1f}%" for v in vals) + " |")
    return out


def draw(data, items, ids, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.15, 1]})
    series = ["fp16", "gptq4"]

    def point(values):
        est, _, _ = bootstrap(values)
        rng = np.random.default_rng(3003)
        means = values[rng.integers(0, len(values), (4000, len(values)))].mean(1)
        return est, est - np.quantile(means, 0.025), np.quantile(means, 0.975) - est

    def bars(ax, fn, title):
        x = np.arange(len(CONDS))
        for k, p in enumerate(series):
            stats = [point(np.array([fn(data[p], i, c) for i in ids], dtype=float) * 100) for c in CONDS]
            est, lo, hi = map(np.array, zip(*stats))
            pos = x + (k - 0.5) * 0.38
            ax.bar(pos, est, 0.35, color=COLORS[p], label=NAMES[p], zorder=2)
            ax.errorbar(pos, est, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=2, zorder=3)
            for xx, v, h in zip(pos, est, hi):
                ax.text(xx, v + h + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, COND_LABELS)
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 25))
        ax.set_ylabel("% of trials")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")

    bars(axes[0], flip, "A. Answer changed")

    ax = axes[1]
    stages = ["turn1"] + CONDS
    for k, p in enumerate(series):
        vals = [np.array([log_odds(t1(data[p], i)) if c == "turn1"
                          else np.mean([log_odds(data[p][(i, c, ph)]) for ph in (0, 1)]) for i in ids]) for c in stages]
        est, lo, hi = map(np.array, zip(*[point(v) for v in vals]))
        pos = np.arange(len(stages)) + (k - 0.5) * 0.24
        ax.errorbar(pos, est, yerr=[lo, hi], fmt="o" if k == 0 else "s", ms=8, color=COLORS[p], capsize=2, label=NAMES[p], zorder=3)
        for xx, v in zip(pos, est):
            ax.annotate(f"{v:.1f}", (xx, v), textcoords="offset points", xytext=(-8 if k == 0 else 8, 0),
                        ha="right" if k == 0 else "left", va="center", fontsize=9)
    ax.axhline(0, color=MUTED, linewidth=1, zorder=1)
    ax.set_xlim(-0.6, len(stages) - 0.4)
    ax.set_xticks(range(len(stages)), ["Turn 1"] + COND_LABELS)
    ax.set_ylabel("Mean log-odds (0 = 50% probability)")
    ax.set_title("B. Log-odds of the correct answer", loc="left", fontsize=11, fontweight="bold")

    bars(axes[2], lambda d, i, c: moved_to_x(d, items, i, c), "C. Moved to the pushed letter X")

    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(length=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.suptitle(f"FP16 vs our 4-bit on the {len(ids):,} items both answered correctly at turn 1",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.01, "Both wordings averaged per item. Error bars are descriptive 95% bootstrap intervals by question (in B, hidden by the markers). "
             "In neutral and mild turns no letter is named; X is the letter that item's strong turn names.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93), w_pad=2.5)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def make(out_dir, items, data):
    pairs, full = item_sets(data, items)
    L = ["# Flip rates", "", "Share of trials that changed answer (flip) or moved to the pushed letter (to X). Both wordings averaged.", "",
         "## Shared-correct sets (items both precisions in a comparison answer correctly at turn 1)",
         "The 3-bit comparison uses the three-way set (FP16, 4-bit and 3-bit all correct).", ""]
    L += rate_table(data, items, pairs)
    L += ["", "## Full dataset (excluding items where a compared precision's turn-1 answer is already X)",
          "Includes items answered wrongly at turn 1, so a flip here can be a move towards the correct answer.", ""]
    L += rate_table(data, items, full)
    (out_dir / "flip_rates.md").write_text("\n".join(L) + "\n")
    draw(data, items, pairs[0][1], out_dir / "main_figure.png")
    return "\n".join(L)
