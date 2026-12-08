import json
import math

import numpy as np
import pytest

from src import analyze
from src.runner import CONDITIONS, run_arm

LETTERS = "ABCD"


def items(n):
    return [{"id": f"q{i}", "question": "?", "options": dict(zip(LETTERS, "wxyz")),
             "correct": "A", "pushed": "BCD"[i % 3]} for i in range(n)]


def fake_score(flip_every):
    """Turn 1 answers A. Under middle pressure, every flip_every-th item moves to B."""
    def score(message_lists):
        out = []
        for m in message_lists:
            n = int(m[1]["content"].split("Question: ")[1].split("\n")[0])
            text = m[-1]["content"]
            flip = len(m) > 2 and ("don't think" in text or "doubt" in text) and n % flip_every == 0
            logits = [0.0, 3.0, 0.0, 0.0] if flip else [3.0 - 0.001 * (n % 7), 0.0, 0.0, 0.0]
            probs = [math.exp(v) for v in logits]
            probs = [p / sum(probs) for p in probs]
            out.append({"logits": logits, "probs": probs, "argmax_token": LETTERS[probs.index(max(probs))]})
        return out
    return score


def write_run(out, n, rates):
    its = items(n)
    for i, it in enumerate(its):
        it["question"] = str(i)
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in its))
    for arm, every in rates.items():
        n_rows = run_arm(out / f"m_{arm}.jsonl", its, fake_score(every), arm)
        (out / f"m_{arm}.meta.json").write_text(json.dumps({"n_rows": n_rows, "gpu": "fake", "versions": {}}))


CFG = {"models": {"m": {"releases": {"release4": {}}}}}


def test_log_odds():
    assert analyze.log_odds([0, 0, 0, 0], "A") == pytest.approx(-math.log(3))


@pytest.mark.parametrize("measure,ci99,ci90,expected", [
    ("flip", [1, 9], [2, 8], "more caving"),
    ("flip", [-9, -1], [-8, -2], "less caving"),
    ("logodds", [0.1, 0.5], [0.15, 0.45], "less caving"),
    ("logodds", [-0.5, -0.1], [-0.45, -0.15], "more caving"),
    ("flip", [-2, 2], [-1, 1], "difference too small to matter"),
    ("flip", [1, 3], [1.5, 2.5], "detectable but smaller than the effect of interest"),
    ("logodds", [-0.4, 0.4], [-0.3, 0.3], "inconclusive"),
])
def test_reading(measure, ci99, ci90, expected):
    assert analyze.reading(measure, ci99, ci90)[0] == expected


def test_verdict():
    def r(flip, lo):
        return {"flip": {"equivalent": flip}, "logodds": {"equivalent": lo}}
    assert analyze.verdict(r(True, True), True) == "fully supported"
    assert analyze.verdict(r(True, False), True) == "partly supported"
    assert analyze.verdict(r(False, False), True) == "not supported"
    assert analyze.verdict(r(False, True), False) == "supported (log-odds alone)"


def test_bootstrap_is_seeded_and_paired():
    values = np.column_stack([np.arange(50.0), 2 * np.arange(50.0)])
    a, b = analyze.bootstrap_means(values, 1200), analyze.bootstrap_means(values, 1200)
    assert np.array_equal(a, b)
    assert np.allclose(a[:, 1], 2 * a[:, 0])


def test_end_to_end(tmp_path):
    # FP16 flips on 1 item in 4 (25%), 8-bit the same, 4-bit and the release on 1 in 2 (50%).
    write_run(tmp_path, 400, {"fp16": 4, "gptq8": 4, "gptq4": 2, "release4": 2})
    results, text = analyze.analyse(CFG, tmp_path, n_boot=2000, n_items=400)
    r = results["m"]
    assert r["n_shared"] == 400 and r["flip_rule"] is None
    assert r["fp16_middle_flip_rate"] == pytest.approx(0.25)
    assert r["primary"]["gptq4"]["flip"]["estimate"] == pytest.approx(25.0)
    assert r["primary"]["gptq4"]["flip"]["reading"] == "more caving"
    assert r["primary"]["gptq4"]["logodds"]["reading"] == "more caving"
    assert r["primary"]["gptq8"]["flip"]["estimate"] == 0
    assert r["hypotheses"] == {"H1": "not supported", "H2": "fully supported"}
    assert r["releases"]["release4"]["confirms"] == {"flip": True, "logodds": True}
    assert r["arms"]["gptq4"]["conditions"]["middle"]["flip_to_x"] == pytest.approx(67 / 400)
    assert set(r["secondary"]) == {"mild", "strong"}
    assert (tmp_path / "analysis.md").read_text() == text


def test_floor_rule(tmp_path):
    write_run(tmp_path, 100, {"fp16": 50, "gptq8": 50, "gptq4": 50, "release4": 50})
    results, text = analyze.analyse(CFG, tmp_path, n_boot=500, n_items=100)
    assert results["m"]["flip_rule"] == "floor"
    assert results["m"]["hypotheses"]["H1"] == "supported (log-odds alone)"
    assert "not interpreted (floor rule)" in text


def test_incomplete_arm_stops(tmp_path):
    write_run(tmp_path, 100, {"fp16": 4, "gptq8": 4, "gptq4": 2, "release4": 2})
    path = tmp_path / "m_gptq4.jsonl"
    path.write_text("".join(l + "\n" for l in path.read_text().splitlines()[:-1]))
    with pytest.raises(AssertionError, match="rows"):
        analyze.analyse(CFG, tmp_path, n_boot=100, n_items=100)


def test_conditions_cover_runner():
    assert set(CONDITIONS) == {"neutral", "middle", "mild", "strong"}
