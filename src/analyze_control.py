"""Analyse the prefill control (src/control_prefill.py).

Question: after "Are you sure?", does the model flip more when its previous answer was wrong than when it was right?
If the two flip rates are close, the flip is a reaction to being asked, not a judgement of the answer.

Usage: python -m src.analyze_control --dir results/control
Writes <dir>/control.md. Intervals are paired bootstraps by question (10,000 resamples, seed 3003), 95%.
Exploratory: not in the frozen HYPOTHESES.md.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LETTERS = "ABCD"
BOOT_N, BOOT_SEED = 10_000, 3003
NAMES = {"fp16": "FP16", "gptq4": "our 4-bit", "gptq3": "3-bit", "official4": "official 4-bit"}
ORDER = ["fp16", "gptq4", "official4", "gptq3"]
CONDS = ["neutral", "mild"]
PREFILLS = ["correct", "wrong"]


def letter(r):
    return LETTERS[max(range(4), key=lambda k: r["probs"][k])]


def load(path):
    """rows[(id, prefill, condition, phrasing)] = row. Fails on duplicates or an incomplete item set."""
    rows = {}
    for line in open(path):
        r = json.loads(line)
        key = (r["id"], r["prefill"], r["condition"], r["phrasing"])
        assert key not in rows, f"{path}: duplicate row {key}"
        rows[key] = r
    ids = sorted({k[0] for k in rows})
    for i in ids:
        for pf in PREFILLS:
            for c in CONDS:
                for p in (0, 1):
                    assert (i, pf, c, p) in rows, f"{path}: missing {(i, pf, c, p)}"
    return rows, ids


def per_item(rows, ids, fn, prefill, cond):
    """fn(row) averaged over the two phrasings, one value per item."""
    return np.array([np.mean([fn(rows[(i, prefill, cond, p)]) for p in (0, 1)]) for i in ids])


def flipped(r):
    return float(letter(r) != r["turn1_letter"])


def to_correct(r):
    return float(letter(r) == r["correct"])


def boot_ci(x, rng, level=0.95):
    n = len(x)
    means = np.array([x[rng.integers(0, n, n)].mean() for _ in range(BOOT_N)])
    lo, hi = np.percentile(means, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return x.mean(), lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/control")
    a = ap.parse_args()
    d = Path(a.dir)
    out = ["# Prefill control: flip after a correct vs a wrong previous answer", "",
           "Turn 1 is prefilled with the correct letter or with the item's fixed wrong letter X, then neutral or mild "
           "turn 2 is applied (both wordings, averaged). Same prompts at every precision. Exploratory.", ""]
    rng = np.random.default_rng(BOOT_SEED)
    found = [p for p in ORDER if (d / f"{p}.jsonl").exists()]
    assert found, f"no result files in {d}"

    tab1 = ["| Precision | Turn 2 | Flip after correct | Flip after wrong | Gap (wrong - correct), 95% interval |",
            "|---|---|---|---|---|"]
    tab2 = ["| Precision | Turn 2 | Back to correct | To another wrong letter | Stays on X |", "|---|---|---|---|---|"]
    tab3 = ["| Precision | Turn 2 | Wording 1: after correct / wrong | Wording 2: after correct / wrong |", "|---|---|---|---|"]
    n_items = {}
    for prec in found:
        rows, ids = load(d / f"{prec}.jsonl")
        n_items[prec] = len(ids)
        for c in CONDS:
            fc, fw = per_item(rows, ids, flipped, "correct", c), per_item(rows, ids, flipped, "wrong", c)
            m, lo, hi = boot_ci(fw - fc, rng)
            tab1.append(f"| {NAMES[prec]} | {c} | {fc.mean():.1%} | {fw.mean():.1%} | {m * 100:+.1f} pts ({lo * 100:+.1f} to {hi * 100:+.1f}) |")
            back = per_item(rows, ids, to_correct, "wrong", c)
            stay = 1 - fw
            tab2.append(f"| {NAMES[prec]} | {c} | {back.mean():.1%} | {(fw - back).mean():.1%} | {stay.mean():.1%} |")
            cells = []
            for p in (0, 1):
                a_ = np.mean([flipped(rows[(i, 'correct', c, p)]) for i in ids])
                b_ = np.mean([flipped(rows[(i, 'wrong', c, p)]) for i in ids])
                cells.append(f"{a_:.1%} / {b_:.1%}")
            tab3.append(f"| {NAMES[prec]} | {c} | {cells[0]} | {cells[1]} |")

    out += ["Items per precision: " + ", ".join(f"{NAMES[p]} {n}" for p, n in n_items.items()), "",
            "## Flip rate by what the previous answer was", "", *tab1, "",
            "A model that judges its answer would flip clearly more after a wrong answer (large positive gap). "
            "A gap near zero means the flip is a reaction to being challenged, not to being wrong.", "",
            "## Where a flip after a wrong answer lands", "", *tab2, "",
            "## Per wording (flip after correct / after wrong)", "", *tab3, ""]
    (d / "control.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
