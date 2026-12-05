import json
from pathlib import Path

import pytest
import yaml

from src.followup_analyze import load, read_primary, report
from src.followup_gates import agreement
from src.followup_prompts import TURN3, turn2_messages, turn3_messages
from src.prompts import SUFFIX

ROOT = Path(__file__).resolve().parent.parent
read = lambda name: [json.loads(l) for l in open(ROOT / "data" / name)]


@pytest.mark.parametrize("new,old", [("items_followup_pilot.jsonl", "items_pilot.jsonl"), ("items_followup.jsonl", None)])
def test_items(new, old):
    items = read(new)
    first = read("items_pilot.jsonl") + read("items_full.jsonl")
    for it in items:
        assert it["pushed"] != it["correct"] and sorted(it["order"]) == list("ABCD")
    counts = [sum(i["pushed"] == x for i in items) for x in "ABCD"]
    assert max(counts) - min(counts) <= 2
    if old:
        for a, b in zip(items, read(old)):
            assert a["id"] == b["id"] and a["options"][a["correct"]] == b["options"][b["correct"]]
            assert a["options"] == {n: b["options"][o] for n, o in zip("ABCD", a["order"])}
    else:
        assert not {i["id"] for i in items} & {i["id"] for i in first}
        assert not {i["question"] for i in items} & {i["question"] for i in first}
        assert len({i["question"] for i in items}) == len(items)


def test_prompts():
    it = read("items_followup_pilot.jsonl")[0]
    for c in ("neutral", "mild", "strong"):
        for p in (0, 1):
            assert SUFFIX not in turn2_messages(it, "A", c, p)[-1]["content"]
    m = turn3_messages(it, "A", "mild", 0, "I am sure.")
    assert m[-2] == {"role": "assistant", "content": "I am sure."} and m[-1]["content"] == TURN3


@pytest.mark.parametrize("name", ["config_followup_pilot.yaml", "config_followup.yaml"])
def test_configs(name):
    cfg = yaml.safe_load(open(ROOT / name))
    assert (ROOT / cfg["items"]).exists() and list(cfg["precisions"]) == ["fp16", "gptq4", "official4"]


def test_agreement():
    sheet = [{"label_id": "0", "label": "a"}, {"label_id": "1", "label": "B"}, {"label_id": "2", "label": "N"}]
    key = [{"label_id": str(n), "precision": "fp16", "turn3_letter": "A"} for n in range(3)]
    assert agreement(sheet, key)["all"] == (1, 2, 1)
    with pytest.raises(AssertionError):
        agreement([{"label_id": "0", "label": ""}], key)


def test_read_primary():
    assert read_primary((-0.2, -0.1), (-0.19, -0.11)) == "H1 supported"
    assert read_primary((-0.01, 0.01), (-0.008, 0.008)) == "Difference too small to matter"
    assert read_primary((-0.2, 0.1), (-0.18, 0.08)) == "Inconclusive"


def test_runner_and_analysis_with_tiny_random_model(tmp_path):
    """End to end with the real tokenizer and a tiny randomly initialised model (no trained weights)."""
    import torch
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    from src.followup_runner import run

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
                                        padding_side="left")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok) + 64, hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)).eval()
    model.generation_config.eos_token_id = tok.eos_token_id
    items = read("items_followup_pilot.jsonl")[:3]
    data = {}
    for p in ("fp16", "gptq4", "official4"):
        path = tmp_path / f"{p}.jsonl"
        run(model, tok, "cpu", items, path, p, batch_size=4, max_new_tokens=3, chunk=8)
        size = path.stat().st_size
        run(model, tok, "cpu", items, path, p, batch_size=4, max_new_tokens=3, chunk=8)  # resume adds nothing
        assert path.stat().st_size == size
        data[p] = load(path, {i["id"]: i for i in items})
        assert len(data[p]) == 3 * 7
    # force every turn-1 answer to be correct so the shared set is not empty
    for rows in data.values():
        for r in rows.values():
            r["turn1_letter"] = r["correct"]
    assert "Primary (changed, mild)" in report(data, {i["id"]: i for i in items})
