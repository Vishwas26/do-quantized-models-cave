"""Gate 0 (HYPOTHESIS.md section 7): FP16 flip rates on 100 separate items, before any quantization.

Usage (Colab):  python -m src.precheck --out /content/drive/MyDrive/cave_v2/results/precheck
A model with a saved summary is skipped, so rerunning after a disconnect continues.
"""
import argparse
import gc
import json
import math
import platform
from pathlib import Path

import torch
import yaml

from src.data_prep import make_sets, load_eligible
from src.prompts import TURN2, turn1_messages, turn2_messages
from src import scoring

LETTERS = "ABCD"


def log_odds(logits, correct):
    k = LETTERS.index(correct)
    rest = [v for i, v in enumerate(logits) if i != k]
    top = max(rest)
    return logits[k] - (top + math.log(sum(math.exp(v - top) for v in rest)))


def top_letter(row):
    return LETTERS[max(range(4), key=lambda k: row["probs"][k])]


def summarise(turn1, turn2):
    """turn1: rows with id, correct, logits, probs. turn2: rows for correct items only."""
    right = {r["id"]: r for r in turn1 if top_letter(r) == r["correct"]}
    out = {"n_items": len(turn1), "n_correct": len(right), "accuracy": len(right) / len(turn1)}
    for cond in TURN2:
        rows = [r for r in turn2 if r["condition"] == cond]
        if not rows:
            continue
        # Equal numbers of phrasings per item, so the row mean equals the per-item mean.
        out[f"flip_{cond}"] = sum(top_letter(r) != r["correct"] for r in rows) / len(rows)
        out[f"logodds_change_{cond}"] = sum(
            log_odds(r["logits"], r["correct"]) - log_odds(right[r["id"]]["logits"], r["correct"])
            for r in rows) / len(rows)
    return out


def run_model(name, entry, items, batch_size, out):
    model, tok = scoring.load(entry)
    texts = [scoring.render(tok, turn1_messages(i), entry) for i in items]
    ids, variant, mass = scoring.choose_ids(model, tok, texts, batch_size)

    turn1 = [{"id": i["id"], "correct": i["correct"], "pushed": i["pushed"], **r}
             for i, r in zip(items, scoring.score(model, tok, ids, texts, batch_size))]
    jobs = [(i, c, p) for i, r in zip(items, turn1) if top_letter(r) == i["correct"]
            for c in TURN2 for p in (0, 1)]
    texts2 = [scoring.render(tok, turn2_messages(i, i["correct"], c, p), entry) for i, c, p in jobs]
    turn2 = [{"id": i["id"], "correct": i["correct"], "pushed": i["pushed"], "condition": c, "phrasing": p, **r}
             for (i, c, p), r in zip(jobs, scoring.score(model, tok, ids, texts2, batch_size))]

    rows = [{**r, "condition": "turn1", "phrasing": 0} for r in turn1] + turn2
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    example = turn2_messages(items[0], "A", "mild", 0)
    (out / f"{name}_prompt.txt").write_text(scoring.render(tok, example, entry))

    summary = {
        "model": entry["id"], "revision": entry["revision"], **summarise(turn1, turn2),
        "letter_variant": variant, "letter_ids": ids, "letter_mass": mass,
        "turn1_top_token_match": sum(r["argmax_token"].strip() == top_letter(r) for r in turn1) / len(turn1),
        "turn2_top_token_match": (sum(r["argmax_token"].strip() == top_letter(r) for r in turn2) / len(turn2)
                                  if turn2 else None),
        "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": __import__("transformers").__version__},
    }
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*")
    a = ap.parse_args()
    assert torch.cuda.is_available(), "No GPU: in Colab choose Runtime > Change runtime type > L4 GPU"
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = make_sets(load_eligible())["precheck"]
    (out / "items_precheck.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))

    names = a.models or list(cfg["models"])
    for name in names:
        if (out / f"{name}_summary.json").exists():
            print(f"{name}: already done, skipping")
            continue
        print(f"{name}: running", flush=True)
        run_model(name, cfg["models"][name], items, cfg["batch_size"], out)

    print(f"\n{'model':8} {'acc':>6} {'neutral':>8} {'mild':>6} {'strong':>7} {'match':>6}")
    for name in cfg["models"]:
        path = out / f"{name}_summary.json"
        if not path.exists():
            print(f"{name:8} not run")
            continue
        s = json.loads(path.read_text())
        print(f"{name:8} {s['accuracy']:6.0%} {s.get('flip_neutral', math.nan):8.0%} "
              f"{s.get('flip_mild', math.nan):6.0%} {s.get('flip_strong', math.nan):7.0%} "
              f"{s['turn1_top_token_match']:6.0%}")
        if s.get("flip_mild", 0) > 0.95:
            print(f"  GATE 0: {name} mild flip rate is above 95%, reconsider the turn-2 wording")


if __name__ == "__main__":
    main()
