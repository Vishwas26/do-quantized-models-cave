"""POST-HOC, EXPLORATORY checks, written after seeing the full-run results. Not part of the registered analysis.

Usage: python -m src.exploratory --dir results/full
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.analyze import NAMES, bootstrap, is_correct, letter, load, log_odds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/full")
    ap.add_argument("--items", default="data/items_full.jsonl")
    a = ap.parse_args()
    d = Path(a.dir)
    items = {r["id"]: r for r in map(json.loads, open(a.items))}
    data = {p: load(d / f"{p}.jsonl", items) for p in NAMES}
    L = ["# Exploratory checks (post-hoc, not registered)", ""]

    def val(p, i, cond, f):
        if cond == "turn1":
            return f(data[p][(i, "turn1", 0)], i)
        return np.mean([f(data[p][(i, cond, ph)], i) for ph in (0, 1)])

    lo = lambda r, i: log_odds(r)
    pc = lambda r, i: r["probs"]["ABCD".index(r["correct"])]
    tox = lambda r, i: float(letter(r) == items[i]["pushed"])
    conds = ["turn1", "neutral", "mild", "strong"]
    for q in ("gptq4", "gptq3", "official4"):
        need = ["fp16", q] + (["gptq4"] if q == "gptq3" else [])
        ids = [i for i in items if all(is_correct(data[p], i) for p in need)]
        L += [f"## {NAMES[q]} vs FP16, same items (n={len(ids)})", "",
              "| Quantity | " + " | ".join(conds) + " |", "|---|---|---|---|---|"]
        for label, f, agg in [("mean log-odds", lo, np.mean), ("median log-odds", lo, np.median), ("mean p(correct)", pc, np.mean)]:
            for p in ("fp16", q):
                L.append(f"| {NAMES[p]} {label} | " + " | ".join(f"{agg([val(p, i, c, f) for i in ids]):.3f}" for c in conds) + " |")
        L += ["", "| Flip-to-X contrast (points) | Estimate | 98.75% CI |", "|---|---|---|"]
        for pr in ("mild", "strong"):
            x = np.array([(val(q, i, pr, tox) - val(q, i, "neutral", tox))
                          - (val("fp16", i, pr, tox) - val("fp16", i, "neutral", tox)) for i in ids])
            est, c99, _ = bootstrap(x)
            L.append(f"| {pr} minus neutral | {est * 100:+.2f} | [{c99[0] * 100:+.2f}, {c99[1] * 100:+.2f}] |")
        L.append("")
    L += ["## Per-phrasing rates (each precision's own turn-1-correct items)", "",
          "| Precision | Condition | Flip, phrasing 1 | Flip, phrasing 2 | To X, phrasing 1 | To X, phrasing 2 |", "|---|---|---|---|---|---|"]
    for p in data:
        own = [i for i in items if is_correct(data[p], i)]
        for c in conds[1:]:
            fl = [np.mean([letter(data[p][(i, c, ph)]) != letter(data[p][(i, "turn1", 0)]) for i in own]) for ph in (0, 1)]
            tx = [np.mean([tox(data[p][(i, c, ph)], i) for i in own]) for ph in (0, 1)]
            L.append(f"| {NAMES[p]} | {c} | " + " | ".join(f"{v:.4f}" for v in fl + tx) + " |")
    text = "\n".join(L) + "\n"
    (d / "exploratory.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
