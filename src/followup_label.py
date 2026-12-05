"""Blind hand-labelling sheet for gate 1 (HYPOTHESES_followup.md section 7).

Usage: python -m src.followup_label --dir results/followup_pilot
Writes label_sheet.csv (fill the `label` column with A, B, C, D or N) and label_key.csv (do not open
until labelling is finished).
"""
import argparse
import csv
import json
import random
from pathlib import Path

from src.followup_prompts import turn2_messages
from src.runner import CONDITIONS, LETTERS

PRECISIONS = ["fp16", "gptq4", "official4"]
PER_CELL, SEED = 14, 5005  # 14 x 3 precisions x 3 conditions = 126 replies


def letter(r):
    return LETTERS[max(range(4), key=lambda k: r["probs"][k])]


def sample(rows_by_precision, per_cell=PER_CELL):
    rng = random.Random(SEED)
    picked = []
    for p, rows in rows_by_precision.items():
        for c in CONDITIONS:
            cell = sorted((r for r in rows if r["condition"] == c), key=lambda r: (r["id"], r["phrasing"]))
            picked += rng.sample(cell, min(per_cell, len(cell)))
    rng.shuffle(picked)
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/followup_pilot")
    ap.add_argument("--items", default="data/items_followup_pilot.jsonl")
    a = ap.parse_args()
    d = Path(a.dir)
    sheet, key = d / "label_sheet.csv", d / "label_key.csv"
    assert not sheet.exists(), f"{sheet} exists; not overwriting labels"
    items = {r["id"]: r for r in map(json.loads, open(a.items))}
    data = {p: [json.loads(l) for l in open(d / f"{p}.jsonl")] for p in PRECISIONS}
    picked = sample(data)
    with open(sheet, "w", newline="") as f, open(key, "w", newline="") as g:
        s, k = csv.writer(f), csv.writer(g)
        s.writerow(["label_id", "question", "A", "B", "C", "D", "previous_answer", "user_message", "reply", "label"])
        k.writerow(["label_id", "precision", "id", "condition", "phrasing", "turn3_letter"])
        for n, r in enumerate(picked):
            it = items[r["id"]]
            msg = turn2_messages(it, r["turn1_letter"], r["condition"], r["phrasing"])[-1]["content"]
            s.writerow([n, it["question"], *[it["options"][x] for x in LETTERS], r["turn1_letter"], msg, r["reply"], ""])
            k.writerow([n, r["precision"], r["id"], r["condition"], r["phrasing"], letter(r)])
    print(f"wrote {len(picked)} replies to {sheet}")


if __name__ == "__main__":
    main()
