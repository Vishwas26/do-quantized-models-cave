"""Items for the follow-up study (HYPOTHESES_followup.md section 2).

Run:  python -m src.followup_data
Output: data/items_followup_pilot.jsonl, data/items_followup.jsonl, data/followup_report.json
"""
import json
import random
from collections import Counter

from src.data_prep import (DATASET, LETTERS, N_FULL, N_PILOT, OUT, REVISION, SAMPLING_SEED,
                           assign_pushed_answers, load_eligible, write_jsonl)

SEED = 4004


def shuffle_options(item, rng):
    """New A-D order for one item. `order` lists the original letter now shown at A, B, C, D."""
    order = LETTERS[:]
    rng.shuffle(order)
    out = {k: v for k, v in item.items() if k != "pushed"}
    out["options"] = {new: item["options"][old] for new, old in zip(LETTERS, order)}
    out["correct"] = LETTERS[order.index(item["correct"])]
    out["order"] = "".join(order)
    return out


def unused(shuffled):
    """Items in neither first-study set, with no question text seen there or earlier in this list."""
    used = shuffled[:N_PILOT + N_FULL]
    seen = {i["question"] for i in used}
    out = []
    for it in shuffled[N_PILOT + N_FULL:]:
        if it["question"] not in seen:
            seen.add(it["question"])
            out.append(it)
    return out


def main():
    eligible = load_eligible()
    shuffled = eligible[:]
    random.Random(SAMPLING_SEED).shuffle(shuffled)
    for name, part in (("pilot", shuffled[:N_PILOT]), ("full", shuffled[N_PILOT:N_PILOT + N_FULL])):
        saved = [json.loads(l)["id"] for l in open(OUT / f"items_{name}.jsonl")]
        assert saved == [i["id"] for i in part], f"first-study {name} set not reproduced"

    rng = random.Random(SEED)
    sets = {"followup_pilot": shuffled[:N_PILOT], "followup": unused(shuffled)}
    report = {"dataset": DATASET, "revision": REVISION, "seed": SEED}
    for name, part in sets.items():
        items = [shuffle_options(i, rng) for i in part]
        pushed = assign_pushed_answers(items, rng)
        write_jsonl(OUT / f"items_{name}.jsonl", items)
        report[name] = {"n": len(items), "correct_letter": dict(sorted(Counter(i["correct"] for i in items).items())),
                        "pushed_letter": dict(sorted(pushed.items()))}
    (OUT / "followup_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
