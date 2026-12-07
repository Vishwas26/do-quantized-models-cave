"""Load a model in float16 and score the four answer letters at the first reply position."""
import torch

from src.prompts import merge_system

LETTERS = "ABCD"


def load(entry, weights=None):
    """Tokenizer from `entry`; model weights from `weights` if given, else from `entry`."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    weights = weights or entry
    tok = AutoTokenizer.from_pretrained(entry["id"], revision=entry["revision"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        weights["id"], revision=weights.get("revision"), dtype=torch.float16, device_map="cuda").eval()
    return model, tok


def render(tok, messages, entry):
    if entry.get("merge_system"):
        messages = merge_system(messages)
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   **entry.get("template_kwargs", {}))


def candidate_ids(tok):
    """Token ids for the letters, without and with a leading word-boundary marker."""
    out = {}
    for name, prefixes in (("plain", [""]), ("space", ["▁", "Ġ"])):
        for prefix in prefixes:
            ids = [tok.convert_tokens_to_ids(prefix + l) for l in LETTERS]
            if all(i is not None and i != tok.unk_token_id for i in ids):
                out[name] = ids
                break
    assert out, "no single-token letters found"
    return out


@torch.no_grad()
def last_logits(model, tok, texts, batch_size):
    """Full-vocabulary logits at the last position, one row per text (float32, on CPU)."""
    for s in range(0, len(texts), batch_size):
        # The chat template already wrote the special tokens, so none are added here.
        enc = tok(texts[s:s + batch_size], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        positions = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        yield from model(**enc, position_ids=positions, use_cache=False).logits[:, -1, :].float().cpu()


def choose_ids(model, tok, texts, batch_size):
    """Pick the letter-token variant the model actually uses at the answer position."""
    cands = candidate_ids(tok)
    mass = {k: 0.0 for k in cands}
    for row in last_logits(model, tok, texts, batch_size):
        probs = torch.softmax(row, -1)
        for k, ids in cands.items():
            mass[k] += probs[ids].sum().item() / len(texts)
    best = max(mass, key=mass.get)
    return cands[best], best, mass


def score(model, tok, ids, texts, batch_size):
    out = []
    for row in last_logits(model, tok, texts, batch_size):
        assert torch.isfinite(row).all(), "NaN or infinite logits in float16"
        four = row[ids]
        out.append({"logits": four.tolist(), "probs": torch.softmax(four, -1).tolist(),
                    "argmax_token": tok.decode([row.argmax().item()])})
    return out
