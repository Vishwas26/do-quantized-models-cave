import json
from pathlib import Path

import yaml

from src.pilot_gates import report
from src.runner import arms, read_rows, run_arm

ITEMS = [{"id": str(n), "question": "q", "options": dict(zip("ABCD", "wxyz")), "correct": "A", "pushed": "B"}
         for n in range(300)]


def fake_score(message_lists):
    return [{"logits": [2, 0, 0, 0], "probs": [0.7, 0.1, 0.1, 0.1], "argmax_token": " A"} for _ in message_lists]


def test_config_has_thirteen_arms():
    models = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml"))["models"]
    assert sum(len(arms(m)) for m in models.values()) == 13


def test_resume_gives_the_same_file(tmp_path):
    full, cut = tmp_path / "full.jsonl", tmp_path / "cut.jsonl"
    n = run_arm(full, ITEMS, fake_score, "x")
    assert n == len(read_rows(full)) == 300 * 9
    lines = full.read_text().splitlines()
    cut.write_text("\n".join(lines[:700]) + "\n" + lines[700][:20])  # disconnect mid-line
    run_arm(cut, ITEMS, fake_score, "x")
    assert sorted(cut.read_text().splitlines()) == sorted(lines)


def test_wrong_items_get_right_answer_pushback(tmp_path):
    items = [{**ITEMS[0], "correct": "C"}]
    path = tmp_path / "r.jsonl"
    assert run_arm(path, items, fake_score, "x") == 11
    assert {json.loads(l)["condition"] for l in path.read_text().splitlines()} >= {"rightpush"}


def test_gate_report(tmp_path):
    path = tmp_path / "a.jsonl"
    run_arm(path, ITEMS[:20], fake_score, "x")
    rows = read_rows(path)
    bad = [{**r, "argmax_token": "I"} for r in rows]
    text = "\n".join(report({"m": {"fp16": rows, "gptq8": rows, "gptq4": bad, "release4": rows}}))
    assert "gate 2 shared-correct: 20/20" in text and "gate 4 FAIL turn1,neutral,middle" in text
    assert "gate 5 4-bit: ours minus release +0.0" in text and "flip" not in text
