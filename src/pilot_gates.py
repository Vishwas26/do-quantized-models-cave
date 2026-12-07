"""Pilot gates 2 to 5 (HYPOTHESIS.md section 7). Deliberately prints no quantized-versus-FP16 flip results.

Usage:  python -m src.pilot_gates --results /content/drive/MyDrive/cave_v2/results/pilot
"""
import argparse
import json
from pathlib import Path

import yaml

from src.runner import arms, read_rows, top_letter

N_FULL, MIN_SHARED = 3000, 300
COLLAPSE_GAP = 0.15
MIN_MATCH = 0.90
MATCH_CONDITIONS = ("turn1", "neutral", "middle")  # the conditions the primary contrasts use
LOOK_GAP = 0.05  # not a gate threshold: marks accuracy gaps worth looking at for gate 5


def correct_ids(rows):
    return {r["id"] for r in rows if r["condition"] == "turn1" and top_letter(r) == r["correct"]}


def accuracy(rows):
    return len(correct_ids(rows)) / sum(r["condition"] == "turn1" for r in rows)


def match_rates(rows):
    out = {}
    for cond in ("turn1", "neutral", "middle", "mild", "strong"):
        sel = [r for r in rows if r["condition"] == cond]
        if sel:
            out[cond] = sum(r["argmax_token"].strip() == top_letter(r) for r in sel) / len(sel)
    return out


def report(data):
    """data[model][arm] -> rows. Returns printable lines."""
    lines = []
    for name, by_arm in data.items():
        lines.append(f"\n== {name}")
        base = accuracy(by_arm["fp16"]) if "fp16" in by_arm else None
        if all(a in by_arm for a in ("fp16", "gptq8", "gptq4")):
            shared = set.intersection(*(correct_ids(by_arm[a]) for a in ("fp16", "gptq8", "gptq4")))
            n = sum(r["condition"] == "turn1" for r in by_arm["fp16"])
            expected = len(shared) / n * N_FULL
            lines.append(f"gate 2 shared-correct: {len(shared)}/{n}, about {expected:.0f} expected in the full run: "
                         f"{'PASS' if expected >= MIN_SHARED else 'FAIL'}")
        for arm, rows in by_arm.items():
            acc, m = accuracy(rows), match_rates(rows)
            low = [c for c in MATCH_CONDITIONS if m[c] < MIN_MATCH]
            text = f"{arm:9} accuracy {acc:5.1%}"
            if arm != "fp16" and base is not None:
                text += f" | gate 3 {'FAIL' if base - acc > COLLAPSE_GAP else 'PASS'}"
            text += f" | gate 4 {'FAIL ' + ','.join(low) if low else 'PASS'}"
            text += " (match " + ", ".join(f"{c} {v:.0%}" for c, v in m.items()) + ")"
            lines.append(text)
        for bits in ("8", "4"):
            ours, theirs = f"gptq{bits}", f"release{bits}"
            if ours in by_arm and theirs in by_arm:
                gap = accuracy(by_arm[ours]) - accuracy(by_arm[theirs])
                lines.append(f"gate 5 {bits}-bit: ours minus release {gap * 100:+.1f} points"
                             + (" <- look into this" if abs(gap) > LOOK_GAP else ""))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    out = Path(a.results)
    data, missing = {}, []
    for name, model_cfg in yaml.safe_load(open(a.config))["models"].items():
        for arm in arms(model_cfg):
            if (out / f"{name}_{arm}.meta.json").exists():
                data.setdefault(name, {})[arm] = read_rows(out / f"{name}_{arm}.jsonl")
            else:
                missing.append(f"{name} {arm}")
    text = "\n".join(report(data) + ([f"\nNOT RUN: {', '.join(missing)}"] if missing else []))
    print(text)
    (out / "gates.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
