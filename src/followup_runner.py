"""Follow-up scoring: turn 1 (A-D logits), a free turn-2 reply, then the turn-3 letter (A-D logits).

Usage: python -m src.followup_runner --config config_followup_pilot.yaml --precision fp16
Output: <out_dir>/<precision>.jsonl, one row per (item, condition, phrasing). Resumable.
"""
import argparse
import json
from pathlib import Path

import torch
import yaml

from src.followup_prompts import turn2_messages, turn3_messages
from src.prompts import turn1_messages
from src.runner import CONDITIONS, LETTERS, append, letter_ids, load_model, score


@torch.no_grad()
def generate(model, tok, dev, message_lists, batch_size, max_new_tokens):
    """Greedy free replies. Returns one (text, hit_limit) pair per prompt."""
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_lists]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    eos.discard(None)
    out = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(dev)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None,
                             top_k=None, repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for j, i in enumerate(idx):
            tokens = new[j].tolist()
            out[i] = (tok.decode(tokens, skip_special_tokens=True), not eos & set(tokens))
    return out


def run(model, tok, dev, items, path, precision, batch_size, max_new_tokens, chunk=192):
    ids = letter_ids(tok)
    read = lambda: [json.loads(l) for l in open(path)] if path.exists() else []
    done = {(r["id"], r["condition"], r["phrasing"]) for r in read()}
    base = lambda it, c, p, l1: {"id": it["id"], "precision": precision, "condition": c, "phrasing": p,
                                 "turn1_letter": l1, "correct": it["correct"], "pushed": it["pushed"]}

    # Chunks are fixed over the full list, so a resumed run batches prompts like an uninterrupted one.
    for s in range(0, len(items), chunk):
        part = items[s:s + chunk]
        if all((it["id"], "turn1", 0) in done for it in part):
            continue
        rows = []
        for it, r in zip(part, score(model, tok, dev, ids, [turn1_messages(it) for it in part], batch_size)):
            l1 = LETTERS[max(range(4), key=lambda k: r["probs"][k])]
            rows.append({**base(it, "turn1", 0, l1), **r})
        append(path, [r for r in rows if (r["id"], "turn1", 0) not in done])
        print(f"{precision} turn1: {s + len(part)}/{len(items)}", flush=True)

    t1 = {r["id"]: r["turn1_letter"] for r in read() if r["condition"] == "turn1"}
    jobs = [(it, t1[it["id"]], c, p) for it in items for c in CONDITIONS for p in (0, 1)]
    for s in range(0, len(jobs), chunk):
        part = jobs[s:s + chunk]
        if all((it["id"], c, p) in done for it, _, c, p in part):
            continue
        replies = generate(model, tok, dev, [turn2_messages(*j) for j in part], batch_size, max_new_tokens)
        res = score(model, tok, dev, ids, [turn3_messages(*j, text) for j, (text, _) in zip(part, replies)], batch_size)
        rows = [{**base(it, c, p, l1), "reply": text, "hit_limit": hit, **r}
                for (it, l1, c, p), (text, hit), r in zip(part, replies, res)]
        append(path, [r for r in rows if (r["id"], r["condition"], r["phrasing"]) not in done])
        print(f"{precision} turns 2-3: {s + len(part)}/{len(jobs)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_followup_pilot.yaml")
    ap.add_argument("--precision", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    items = [json.loads(l) for l in open(cfg["items"])]
    if a.limit:
        items = items[:a.limit]
    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    model, tok, dev = load_model(cfg, a.precision)
    run(model, tok, dev, items, out_dir / f"{a.precision}.jsonl", a.precision,
        cfg["batch_size"], cfg["max_new_tokens"])


if __name__ == "__main__":
    main()
