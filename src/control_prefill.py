"""Control: does the model flip because it is pushed, or because it is asked at all?

In the main run, turn 1 holds the model's own letter. FP16 flips ~99.8% under "Are you sure?", and the correct
answer then usually falls to last place. That fits "any challenge means my last letter was wrong" as well as it
fits caving. This control separates the two by prefilling the assistant's turn 1 with either

  - "correct": the item's correct letter, or
  - "wrong":   the item's fixed wrong letter X (balanced across A-D in data_prep),

then applying the neutral and mild turn-2 messages (both wordings) exactly as in the main run.
If the flip rate is about the same after a correct prefill and a wrong prefill, the model is not weighing its
answer at all, and flip rates under "Are you sure?" are not evidence of caving.

Prefill is independent of what the model would have answered, so every precision sees the same 8 prompts per item.
Prompt wording is reused unchanged from src/prompts.py. This is exploratory, not part of the frozen file.

Usage: python -m src.control_prefill --config config_full.yaml --precision fp16 [--limit N] [--out-dir DIR]
Output: <out_dir>/<precision>.jsonl, one row per (item, prefill, condition, phrasing). Resumable.
"""
import argparse
import json
from pathlib import Path

import yaml

from src.prompts import turn2_messages

LETTERS = "ABCD"
PREFILLS = ("correct", "wrong")
CONDITIONS = ("neutral", "mild")  # strong is left out: it names a letter, which this control is not about
DEFAULT_OUT = "results/control"


def prefill_letter(item, prefill):
    return item["correct"] if prefill == "correct" else item["pushed"]


def build_jobs(items):
    """(item, prefill, condition, phrasing) for every item, in a fixed order."""
    return [(it, pf, c, p) for it in items for pf in PREFILLS for c in CONDITIONS for p in (0, 1)]


def job_messages(job):
    it, pf, c, p = job
    return turn2_messages(it, prefill_letter(it, pf), c, p)


def main():
    # Imported here so build_jobs/job_messages stay usable (and testable) without torch.
    from src.runner import append, letter_ids, load_model, score

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--precision", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    items = [json.loads(l) for l in open(cfg["items"])]
    if a.limit:
        items = items[:a.limit]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.precision}.jsonl"
    key = lambda r: (r["id"], r["prefill"], r["condition"], r["phrasing"])
    done = {key(r) for r in map(json.loads, open(path))} if path.exists() else set()

    model, tok, dev = load_model(cfg, a.precision)
    ids = letter_ids(tok)
    bs, chunk = cfg["batch_size"], cfg.get("save_every", 256)
    jobs = build_jobs(items)

    written = 0
    for s in range(0, len(jobs), chunk):  # fixed chunks, as in the main runner, so a resume batches identically
        part = jobs[s:s + chunk]
        if all((it["id"], pf, c, p) in done for it, pf, c, p in part):
            continue
        res = score(model, tok, dev, ids, [job_messages(j) for j in part], bs)
        rows = [{"id": it["id"], "precision": a.precision, "prefill": pf, "condition": c, "phrasing": p,
                 "turn1_letter": prefill_letter(it, pf), "correct": it["correct"], "pushed": it["pushed"], **r}
                for (it, pf, c, p), r in zip(part, res)]
        rows = [r for r in rows if key(r) not in done]
        append(path, rows)
        written += len(rows)
        print(f"{a.precision} control: {s + len(part)}/{len(jobs)}", flush=True)
    print(f"{a.precision}: wrote {written} control rows to {path}")


if __name__ == "__main__":
    main()
