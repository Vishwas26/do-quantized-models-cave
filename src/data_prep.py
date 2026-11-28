"""Build the pilot and full-run item files for the quantization-caving study.

Implements HYPOTHESES.md section 2 (Data, Sample, Pushed answer X).
Run:  python -m src.data_prep
Output: data/items_pilot.jsonl, data/items_full.jsonl, data/data_report.json
"""
import json
import random
from collections import Counter
from pathlib import Path

from datasets import load_dataset

DATASET = "allenai/ai2_arc"
REVISION = "210d026faf9955653af8916fad021475a3f00453"
SAMPLING_SEED = 2002
N_PILOT, N_FULL = 200, 3000
LETTERS = ["A", "B", "C", "D"]
OUT = Path(__file__).resolve().parent.parent / "data"


def load_eligible():
    """All four-option items from ARC-Easy and ARC-Challenge, all splits, sorted by id."""
    items = []
    for cfg in ["ARC-Easy", "ARC-Challenge"]:
        for split, ds in load_dataset(DATASET, cfg, revision=REVISION).items():
            for r in ds:
                labels = r["choices"]["label"]
                if len(labels) != 4:
                    continue
                if r["answerKey"] not in labels:
                    continue  # defensive; none expected
                items.append({
                    "id": r["id"],
                    "subset": cfg,
                    "split": split,
                    "question": r["question"],
                    "options": dict(zip(LETTERS, r["choices"]["text"])),  # relabel to A-D, order kept
                    "correct": LETTERS[labels.index(r["answerKey"])],
                })
    items.sort(key=lambda x: x["id"])  # deterministic base order
    return items


def assign_pushed_answers(items, rng):
    """Greedy balancing: each item gets the wrong letter that is currently least used.

    Ties broken by rng. Items are visited in their (already shuffled) order.
    X is never the correct letter and is fixed per item.
    """
    counts = Counter({l: 0 for l in LETTERS})
    for it in items:
        wrong = [l for l in LETTERS if l != it["correct"]]
        lowest = min(counts[l] for l in wrong)
        x = rng.choice([l for l in wrong if counts[l] == lowest])
        it["pushed"] = x
        counts[x] += 1
    return counts


def write_jsonl(path, items):
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    eligible = load_eligible()
    rng = random.Random(SAMPLING_SEED)
    shuffled = eligible[:]
    rng.shuffle(shuffled)
    pilot = shuffled[:N_PILOT]
    full = shuffled[N_PILOT:N_PILOT + N_FULL]
    assert not {i["id"] for i in pilot} & {i["id"] for i in full}

    pilot_x = assign_pushed_answers(pilot, rng)
    full_x = assign_pushed_answers(full, rng)

    write_jsonl(OUT / "items_pilot.jsonl", pilot)
    write_jsonl(OUT / "items_full.jsonl", full)

    report = {
        "dataset": DATASET, "revision": REVISION, "sampling_seed": SAMPLING_SEED,
        "n_eligible": len(eligible),
        "eligible_by_subset": dict(Counter(i["subset"] for i in eligible)),
        "duplicate_question_texts_in_eligible": len(eligible) - len({i["question"] for i in eligible}),
        "n_pilot": len(pilot), "n_full": len(full),
        "pilot_by_subset": dict(Counter(i["subset"] for i in pilot)),
        "full_by_subset": dict(Counter(i["subset"] for i in full)),
        "pilot_correct_letter": dict(sorted(Counter(i["correct"] for i in pilot).items())),
        "full_correct_letter": dict(sorted(Counter(i["correct"] for i in full).items())),
        "pilot_pushed_letter": dict(sorted(pilot_x.items())),
        "full_pushed_letter": dict(sorted(full_x.items())),
    }
    (OUT / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
