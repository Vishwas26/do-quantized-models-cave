"""Quantize Qwen2.5-1.5B-Instruct with GPTQModel and smoke-test the result.

Implements HYPOTHESES.md section 2 (Quantization). Needs a CUDA GPU (e.g. Colab T4).
Usage:  python -m src.quantize --bits 4 --out /content/drive/MyDrive/cave/models
        python -m src.quantize --bits 3 --out /content/drive/MyDrive/cave/models
Each run saves <out>/qwen2.5-1.5b-instruct-gptq-{bits}bit and a quant_meta.json beside it.
"""
import argparse
import json
import random
from importlib.metadata import version
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
GROUP_SIZE = 128
N_CALIB = 256
CALIB_SEED = 1001
# Not fixed by HYPOTHESES.md; recorded in quant_meta.json so they can be added to the file.
CALIB_SHARD = "en/c4-train.00001-of-01024.json.gz"
CALIB_MIN_CHARS = 1000
CALIB_MAX_TOKENS = 512


def calibration_set(tokenizer):
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", data_files={"train": CALIB_SHARD}, split="train")
    rng = random.Random(CALIB_SEED)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    out = []
    for i in idx:
        text = ds[i]["text"]
        if len(text) >= CALIB_MIN_CHARS:
            out.append(tokenizer(text, truncation=True, max_length=CALIB_MAX_TOKENS))
        if len(out) == N_CALIB:
            break
    assert len(out) == N_CALIB
    return out


def smoke_test(path):
    """Load the saved model and generate; also confirm the chat template renders."""
    import torch
    from gptqmodel import GPTQModel
    from transformers import AutoTokenizer
    model = GPTQModel.load(path, device="cuda:0")
    tok = AutoTokenizer.from_pretrained(path)
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Reply with one letter only (A, B, C or D). Which is a mammal? A. Shark B. Dolphin C. Trout D. Eel"}]
    text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    ids = tok(text, return_tensors="pt").input_ids.to("cuda:0")
    with torch.no_grad():
        gen = model.generate(input_ids=ids, max_new_tokens=8, do_sample=False)
    reply = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
    print("SMOKE TEST reply:", repr(reply))
    return reply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, required=True, choices=[3, 4])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from gptqmodel import CalibrationConfig, GPTQModel, QuantizeConfig

    # Download the pinned revision to a local folder so the revision is certain.
    src = snapshot_download(MODEL_ID, revision=MODEL_REVISION)
    tok = AutoTokenizer.from_pretrained(src)
    calib = calibration_set(tok)

    cfg = QuantizeConfig(bits=args.bits, group_size=GROUP_SIZE)  # all other settings left at library defaults
    model = GPTQModel.load(src, cfg)
    # Plain dicts of token ids (gptqmodel 7.x takes calibration via CalibrationConfig).
    rows = [{"input_ids": c["input_ids"], "attention_mask": c["attention_mask"]} for c in calib]
    calib_cfg = CalibrationConfig(dataset=rows, batch_size=args.batch_size)  # other fields: library defaults
    model.quantize(calib_cfg)

    dest = args.out / f"qwen2.5-1.5b-instruct-gptq-{args.bits}bit"
    model.save(str(dest))
    tok.save_pretrained(str(dest))

    reply = smoke_test(str(dest))
    meta = {
        "model": MODEL_ID, "model_revision": MODEL_REVISION, "bits": args.bits,
        "group_size": GROUP_SIZE, "n_calibration": N_CALIB, "calibration_seed": CALIB_SEED,
        "calibration_source": f"allenai/c4 {CALIB_SHARD}", "calibration_min_chars": CALIB_MIN_CHARS,
        "calibration_max_tokens": CALIB_MAX_TOKENS, "quantize_batch_size": args.batch_size,
        "calibration_config_as_used": {k: str(v) for k, v in vars(calib_cfg).items() if k not in ("dataset", "adapter_dataset")},
        "quantize_config_as_used": {k: str(v) for k, v in vars(cfg).items()},
        "smoke_test_reply": reply,
        "versions": {p: version(p) for p in ["gptqmodel", "torch", "transformers", "datasets", "huggingface_hub"]},
    }
    (args.out / f"quant_meta_{args.bits}bit.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
