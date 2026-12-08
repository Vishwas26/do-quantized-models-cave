import json

from src import analyze_seeds
from src.quantize import dest_dir, is_done
from src.runner import SEED_ARMS, weights_for
from tests.test_analyze import write_run


def test_seed_paths_do_not_touch_the_original(tmp_path):
    assert dest_dir("o", "qwen", 4).name == "qwen-gptq-4bit"
    assert dest_dir("o", "qwen", 4, 1002).name == "qwen-gptq-4bit-seed1002"
    dest_dir(tmp_path, "qwen", 4).mkdir()
    (dest_dir(tmp_path, "qwen", 4) / "quant_meta.json").write_text("{}")
    assert not is_done(tmp_path, "qwen", 4, 1002)


def test_runner_finds_seed_models(tmp_path):
    for arm, seed in (("gptq4", 1001), ("gptq4s1002", 1002), ("gptq4s1003", 1003)):
        d = dest_dir(tmp_path, "qwen", 4, seed)
        d.mkdir()
        (d / "quant_meta.json").write_text("{}")
        assert weights_for("qwen", {}, arm, tmp_path)["id"] == str(d)
    assert SEED_ARMS == ["gptq4s1002", "gptq4s1003"]


def test_end_to_end(tmp_path):
    full, seeds = tmp_path / "full", tmp_path / "seeds"
    full.mkdir(), seeds.mkdir()
    write_run(full, 400, {"fp16": 4, "gptq4": 2, "release4": 1})
    write_run(seeds, 400, {"gptq4s1002": 2, "gptq4s1003": 4})
    for path in [*full.glob("*.meta.json"), *seeds.glob("*.meta.json")]:
        assert json.loads(path.read_text())["gpu"] == "fake"
    results, text = analyze_seeds.analyse({"models": {"m": {}}}, full, seeds, n_boot=1000, n_items=400)
    flip = results["m"]["across_seeds"]["flip"]
    assert not flip["holds"] and not flip["same_sign"]  # the third seed matches FP16
    assert (flip["low"], flip["high"], flip["release"]) == (0, 25, 75)
    assert flip["release_outside_range"]
    assert "Warning" not in text and (seeds / "seeds.md").read_text() == text
