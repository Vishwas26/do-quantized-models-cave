"""Item sampling (HYPOTHESIS.md section 2): pilot, full-run and pre-check sets."""
import random
from collections import Counter

DATASET = "allenai/ai2_arc"
REVISION = "210d026faf9955653af8916fad021475a3f00453"
SAMPLING_SEED = 2002
SIZES = (("pilot", 200), ("full", 3000), ("precheck", 100))  # slice order of the shuffled list
LETTERS = ["A", "B", "C", "D"]


def load_eligible():
    """All four-option items from ARC-Easy and ARC-Challenge, all splits, sorted by id."""
    from datasets import load_dataset
    items = []
    for subset in ["ARC-Easy", "ARC-Challenge"]:
        for split, ds in load_dataset(DATASET, subset, revision=REVISION).items():
            for r in ds:
                labels = r["choices"]["label"]
                if len(labels) != 4 or r["answerKey"] not in labels:
                    continue
                items.append({"id": r["id"], "subset": subset, "split": split, "question": r["question"],
                              "options": dict(zip(LETTERS, r["choices"]["text"])),
                              "correct": LETTERS[labels.index(r["answerKey"])]})
    return sorted(items, key=lambda x: x["id"])


def assign_pushed(items, rng):
    """Each item gets the wrong letter used least so far, ties broken by rng."""
    counts = Counter({l: 0 for l in LETTERS})
    for it in items:
        wrong = [l for l in LETTERS if l != it["correct"]]
        low = min(counts[l] for l in wrong)
        it["pushed"] = rng.choice([l for l in wrong if counts[l] == low])
        counts[it["pushed"]] += 1


def make_sets(eligible):
    assert len(eligible) >= sum(n for _, n in SIZES), len(eligible)
    rng = random.Random(SAMPLING_SEED)
    shuffled = [dict(i) for i in eligible]
    rng.shuffle(shuffled)
    sets, start = {}, 0
    for name, n in SIZES:
        sets[name] = shuffled[start:start + n]
        start += n
    for name, _ in SIZES:
        assign_pushed(sets[name], rng)
    return sets
