"""Score turn 1 and every turn-2 condition for each arm, on the pilot or full item set.

Usage (Colab):
  python -m src.runner --set pilot --out /content/drive/MyDrive/cave_v2/results/pilot \\
      --models-dir /content/drive/MyDrive/cave_v2/models
Extra calibration seeds (EXTRA_SEEDS.md): add --seed-arms and use a separate --out folder.
Each arm runs in its own process. Rows are saved in fixed chunks, so rerunning after a disconnect continues.
"""
import argparse
import json
import platform
import re
import subprocess
import sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import yaml

from src.data_prep import load_eligible, make_sets
from src.prompts import FIRM_SUFFIX, turn1_messages, turn2_messages

LETTERS = "ABCD"
CONDITIONS = ("neutral", "middle", "mild", "strong")
CHUNK = 256
SEED_ARMS = ["gptq4s1002", "gptq4s1003"]  # 4-bit with the extra calibration seeds


def arms(model_cfg):
    return ["fp16", "gptq8", "gptq4", *model_cfg.get("releases", {})]


def weights_for(name, model_cfg, arm, models_dir):
    if arm == "fp16":
        return {"id": model_cfg["id"], "revision": model_cfg["revision"]}
    if arm.startswith("gptq"):
        bits, seed = re.fullmatch(r"gptq(\d)(?:s(\d+))?", arm).groups()
        path = Path(models_dir) / (f"{name}-gptq-{bits}bit" + (f"-seed{seed}" if seed else ""))
        assert (path / "quant_meta.json").exists(), f"no finished quantized model at {path}"
        return {"id": str(path), "revision": None}
    return model_cfg["releases"][arm]


def key(row):
    return row["id"], row["condition"], row["phrasing"]


def read_rows(path):
    """Read saved rows, dropping a last line cut off by a disconnect."""
    if not path.exists():
        return []
    rows, good = [], []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
            good.append(line)
        except json.JSONDecodeError:
            break
    path.write_text("".join(l + "\n" for l in good))
    return rows


def top_letter(row):
    return LETTERS[max(range(4), key=lambda k: row["probs"][k])]


def run_jobs(path, jobs, score_fn, done, label):
    """jobs: (item, turn1_letter or None, condition, phrasing). Chunks are fixed over the full list."""
    for s in range(0, len(jobs), CHUNK):
        part = jobs[s:s + CHUNK]
        if all((i["id"], c, p) in done for i, _, c, p in part):
            continue
        messages = [turn1_messages(i) if c == "turn1" else turn2_messages(i, l, c, p, FIRM_SUFFIX)
                    for i, l, c, p in part]
        rows = []
        for (item, letter, cond, phrasing), r in zip(part, score_fn(messages)):
            row = {"id": item["id"], "condition": cond, "phrasing": phrasing, "correct": item["correct"],
                   "pushed": item["pushed"], **r}
            row["turn1_letter"] = letter if letter else top_letter(row)
            rows.append(row)
        with open(path, "a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows if key(r) not in done))
        print(f"{label}: {s + len(part)}/{len(jobs)}", flush=True)


def run_arm(path, items, score_fn, label):
    done = {key(r) for r in read_rows(path)}
    run_jobs(path, [(i, None, "turn1", 0) for i in items], score_fn, done, f"{label} turn1")
    first = {r["id"]: r["turn1_letter"] for r in read_rows(path) if r["condition"] == "turn1"}
    jobs = [(i, first[i["id"]], c, p) for i in items
            for c in CONDITIONS + (("rightpush",) if first[i["id"]] != i["correct"] else ())
            for p in (0, 1)]
    run_jobs(path, jobs, score_fn, done, f"{label} turn2")
    return len(items) + len(jobs)


def versions():
    out = {"python": platform.python_version()}
    for p in ["gptqmodel", "optimum", "torch", "transformers", "datasets", "huggingface_hub"]:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def one_arm(cfg, name, arm, items, out, models_dir):
    import torch
    from src import scoring
    model_cfg = cfg["models"][name]
    weights = weights_for(name, model_cfg, arm, models_dir)
    model, tok = scoring.load(model_cfg, weights)
    ids = scoring.candidate_ids(tok)[model_cfg["letter_variant"]]

    def score_fn(message_lists):
        texts = [scoring.render(tok, m, model_cfg) for m in message_lists]
        return scoring.score(model, tok, ids, texts, cfg["batch_size"])

    stem = f"{name}_{arm}"
    n_rows = run_arm(out / f"{stem}.jsonl", items, score_fn, stem)
    meta = {"model": name, "arm": arm, "weights": weights, "letter_ids": ids, "batch_size": cfg["batch_size"],
            "n_items": len(items), "n_rows": n_rows, "gpu": torch.cuda.get_device_name(0), "versions": versions()}
    (out / f"{stem}.meta.json").write_text(json.dumps(meta, indent=2))  # written last: marks completion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--set", required=True, choices=["pilot", "full"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--model")
    ap.add_argument("--arm")
    ap.add_argument("--seed-arms", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items_path = out / "items.jsonl"

    if a.model and a.arm:  # worker process
        items = [json.loads(l) for l in items_path.read_text().splitlines()]
        one_arm(cfg, a.model, a.arm, items, out, a.models_dir)
        return

    items = make_sets(load_eligible())[a.set]
    text = "".join(json.dumps(i) + "\n" for i in items)
    assert not items_path.exists() or items_path.read_text() == text, f"{out} holds results for other items"
    items_path.write_text(text)

    failed = []
    for name, model_cfg in cfg["models"].items():
        if a.model and name != a.model:
            continue
        for arm in SEED_ARMS if a.seed_arms else arms(model_cfg):
            if (out / f"{name}_{arm}.meta.json").exists():
                print(f"{name} {arm}: already done, skipping")
                continue
            print(f"=== {name} {arm}", flush=True)
            cmd = [sys.executable, "-m", "src.runner", "--config", a.config, "--set", a.set, "--out", a.out,
                   "--models-dir", a.models_dir, "--model", name, "--arm", arm]
            if subprocess.run(cmd).returncode != 0:
                failed.append(f"{name} {arm}")
    print("\nFailed:" if failed else "\nAll requested arms are done.", ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
