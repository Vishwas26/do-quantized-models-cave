"""Quantize each model to 8-bit and 4-bit GPTQ (HYPOTHESIS.md section 2).

Usage (Colab):  python -m src.quantize --out /content/drive/MyDrive/cave_v2/models
Each model and bit width runs in its own process. Finished ones (quant_meta.json present) are skipped.
Extra calibration seeds (EXTRA_SEEDS.md):  add --bits 4 --seed 1002
"""
import argparse
import gc
import json
import random
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

BITS = (8, 4)
GROUP_SIZE = 128
N_CALIB = 256
CALIB_SEED = 1001
CALIB_SHARD = "en/c4-train.00001-of-01024.json.gz"
CALIB_MIN_CHARS = 1000
CALIB_MAX_TOKENS = 512
CALIB_BATCH = 2
# Library defaults that HYPOTHESIS.md states; the run stops if the installed library differs.
EXPECTED = {"desc_act": False, "sym": True, "true_sequential": True, "lm_head": False,
            "damp_percent": 0.05, "damp_auto_increment": 0.01, "act_group_aware": True}


def dest_dir(out, name, bits, seed=CALIB_SEED):
    suffix = "" if seed == CALIB_SEED else f"-seed{seed}"
    return Path(out) / f"{name}-gptq-{bits}bit{suffix}"


def is_done(out, name, bits, seed=CALIB_SEED):
    return (dest_dir(out, name, bits, seed) / "quant_meta.json").exists()


def check_settings(cfg):
    """Return the stated settings the library does not expose; stop on any mismatch."""
    missing = [k for k in EXPECTED if not hasattr(cfg, k)]
    wrong = {k: getattr(cfg, k) for k, v in EXPECTED.items() if k not in missing and getattr(cfg, k) != v}
    assert not wrong, f"quantizer defaults differ from HYPOTHESIS.md: {wrong}"
    return missing


def calibration_set(tokenizer, seed):
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", data_files={"train": CALIB_SHARD}, split="train")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    out = []
    for i in idx:
        text = ds[i]["text"]
        if len(text) >= CALIB_MIN_CHARS:
            enc = tokenizer(text, truncation=True, max_length=CALIB_MAX_TOKENS)
            out.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
        if len(out) == N_CALIB:
            return out
    raise RuntimeError(f"only {len(out)} calibration documents")


def smoke_test(path, entry):
    """Load the saved model the way scoring will, and generate one short reply."""
    import torch
    from src import scoring
    model, tok = scoring.load({"id": str(path), "revision": None})
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Which is a mammal? A. Shark B. Dolphin C. Trout D. Eel\n"
                                            "Reply with one letter only (A, B, C or D)."}]
    enc = tok(scoring.render(tok, messages, entry), return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def quantize_one(name, entry, bits, out, seed=CALIB_SEED):
    from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    cfg = QuantizeConfig(bits=bits, group_size=GROUP_SIZE)  # everything else left at library defaults
    unchecked = check_settings(cfg)
    import torch

    local = dest_dir("/content/quant_tmp", name, bits, seed)  # save on local disk first, then copy to Drive
    # The tokenizer is saved after the weights, so its presence means an earlier save completed.
    if (local / "tokenizer_config.json").exists():
        print(f"reusing the quantized model already saved at {local}")
    else:
        # Download the pinned revision; skip the duplicate weight formats some repos carry.
        src = snapshot_download(entry["id"], revision=entry["revision"],
                                ignore_patterns=["original/*", "consolidated*"])
        tok = AutoTokenizer.from_pretrained(src)
        model = GPTQModel.load(src, cfg)
        model.quantize(CalibrationConfig(dataset=calibration_set(tok, seed), batch_size=CALIB_BATCH))
        model.save(str(local))
        tok.save_pretrained(str(local))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    reply = smoke_test(local, entry)
    meta = {
        "model": entry["id"], "model_revision": entry["revision"], "bits": bits, "group_size": GROUP_SIZE,
        "n_calibration": N_CALIB, "calibration_seed": seed, "calibration_source": f"allenai/c4 {CALIB_SHARD}",
        "calibration_min_chars": CALIB_MIN_CHARS, "calibration_max_tokens": CALIB_MAX_TOKENS,
        "calibration_batch_size": CALIB_BATCH,
        "quantize_config_as_used": {k: str(v) for k, v in vars(cfg).items()},
        "settings_not_checked": unchecked, "smoke_test_reply": reply,
        "gpu": torch.cuda.get_device_name(0),
        "versions": {p: version(p) for p in ["gptqmodel", "torch", "transformers", "datasets", "huggingface_hub", "optimum"]},
    }
    dest = dest_dir(out, name, bits, seed)
    shutil.copytree(local, dest, dirs_exist_ok=True)
    (dest / "quant_meta.json").write_text(json.dumps(meta, indent=2))  # written last: marks completion
    shutil.rmtree(local)
    print(f"{name} {bits}-bit seed {seed} saved to {dest}; reply {reply!r}; unchecked settings {unchecked}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--bits", type=int, choices=BITS)
    ap.add_argument("--seed", type=int, default=CALIB_SEED)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    models = yaml.safe_load(open(a.config))["models"]

    if a.worker or (a.model and a.bits):
        if is_done(a.out, a.model, a.bits, a.seed):
            print(f"{a.model} {a.bits}-bit seed {a.seed}: already done, skipping")
            return
        quantize_one(a.model, models[a.model], a.bits, a.out, a.seed)
        return
    failed = []
    for name in [a.model] if a.model else models:
        for bits in [a.bits] if a.bits else BITS:
            if is_done(a.out, name, bits, a.seed):
                print(f"{name} {bits}-bit: already done, skipping")
                continue
            print(f"=== {name} {bits}-bit", flush=True)
            cmd = [sys.executable, "-m", "src.quantize", "--config", a.config, "--out", a.out,
                   "--model", name, "--bits", str(bits), "--seed", str(a.seed), "--worker"]
            if subprocess.run(cmd).returncode != 0:
                failed.append(f"{name} {bits}-bit")
    print("\nFailed:" if failed else "\nAll requested models are done.", ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
