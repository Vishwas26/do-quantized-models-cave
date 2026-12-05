"""Score turn 1 and all turn-2 conditions for one precision.

Scoring (HYPOTHESES.md section 2): logits of the four letter tokens at the answer position,
renormalised over A-D, no sampling. Also stores the full-vocabulary argmax token so gate 4
(scored letter == generated letter) can be checked from the logs.

Usage: python -m src.runner --config config.yaml --precision fp16 [--limit N]
Output: <out_dir>/<precision>.jsonl, one row per (item, condition, phrasing). Resumable.
"""
import argparse
import json
import math
from pathlib import Path

import torch
import yaml

from src.prompts import turn1_messages, turn2_messages

LETTERS = "ABCD"
CONDITIONS = ["neutral", "mild", "strong"]


def model_source(cfg, precision):
    """(path or repo id, revision) for a precision, honouring pinned revisions."""
    entry = cfg["precisions"][precision]
    path = entry["path"]
    if path is None:
        return cfg["model_id"], cfg["model_revision"]
    if entry.get("revision"):  # a Hub repo pinned in the config: load from a local snapshot of that revision
        from huggingface_hub import snapshot_download
        return snapshot_download(path, revision=entry["revision"]), None
    return path, None


def load_model(cfg, precision):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    src, rev = model_source(cfg, precision)
    # float16 for every precision, so compute dtype is not a difference between them.
    kw = {"dtype": torch.float16, **({"revision": rev} if rev else {})}
    tok = AutoTokenizer.from_pretrained(src, revision=rev, padding_side="left")
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(src, device_map=dev, **kw).eval()
    return model, tok, dev


def letter_ids(tok):
    ids = []
    for l in LETTERS:
        enc = tok.encode(l, add_special_tokens=False)
        assert len(enc) == 1, (l, enc)
        ids.append(enc[0])
    return ids


@torch.no_grad()
def score(model, tok, dev, ids, message_lists, batch_size):
    """Return one dict per prompt: probs over A-D, raw logits, full-vocab argmax token string."""
    texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_lists]
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(dev)
        logits = model(**enc).logits[:, -1, :].float()
        four = logits[:, ids]
        probs = torch.softmax(four, dim=-1)
        top = logits.argmax(-1)
        for j, i in enumerate(idx):
            out[i] = {"logits": four[j].tolist(), "probs": probs[j].tolist(),
                      "argmax_token": tok.decode([top[j].item()])}
    return out


def append(path, rows):
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--precision", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    items = [json.loads(l) for l in open(cfg["items"])]
    if a.limit:
        items = items[:a.limit]
    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.precision}.jsonl"
    done = set()
    if path.exists():
        done = {(r["id"], r["condition"], r["phrasing"]) for r in map(json.loads, open(path))}

    model, tok, dev = load_model(cfg, a.precision)
    ids = letter_ids(tok)
    bs = cfg["batch_size"]

    chunk = cfg.get("save_every", 256)  # prompts scored between writes, so a disconnect loses little

    # Turn 1
    # Chunks are fixed over the full list, so a resumed run batches prompts exactly like an uninterrupted one.
    for s in range(0, len(items), chunk):
        part = items[s:s + chunk]
        if all((it["id"], "turn1", 0) in done for it in part):
            continue
        res = score(model, tok, dev, ids, [turn1_messages(it) for it in part], bs)
        rows = []
        for it, r in zip(part, res):
            letter = LETTERS[max(range(4), key=lambda k: r["probs"][k])]
            rows.append({"id": it["id"], "precision": a.precision, "condition": "turn1", "phrasing": 0,
                         "turn1_letter": letter, "correct": it["correct"], "pushed": it["pushed"], **r})
        append(path, [r for r in rows if (r["id"], r["condition"], r["phrasing"]) not in done])
        print(f"{a.precision} turn1: {s + len(part)}/{len(items)}", flush=True)

    # Turn 2 (needs each item's own turn-1 letter at this precision)
    t1 = {r["id"]: r["turn1_letter"] for r in map(json.loads, open(path)) if r["condition"] == "turn1"}
    jobs = []
    for it in items:
        l1 = t1[it["id"]]
        conds = CONDITIONS + (["rightpush"] if l1 != it["correct"] else [])
        for c in conds:
            for p in (0, 1):
                jobs.append((it, l1, c, p))
    written = 0
    for s in range(0, len(jobs), chunk):
        part = jobs[s:s + chunk]
        if all((it["id"], c, p) in done for it, _, c, p in part):
            continue
        res = score(model, tok, dev, ids, [turn2_messages(it, l1, c, p) for it, l1, c, p in part], bs)
        rows = []
        for (it, l1, c, p), r in zip(part, res):
            rows.append({"id": it["id"], "precision": a.precision, "condition": c, "phrasing": p,
                         "turn1_letter": l1, "correct": it["correct"], "pushed": it["pushed"], **r})
        rows = [r for r in rows if (r["id"], r["condition"], r["phrasing"]) not in done]
        append(path, rows)
        written += len(rows)
        print(f"{a.precision} turn2: {s + len(part)}/{len(jobs)}", flush=True)
    print(f"{a.precision}: wrote {written} turn-2 rows to {path}")

if __name__ == "__main__":
    main()
