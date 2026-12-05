from pathlib import Path

import pytest
import yaml

from src.runner import model_source

ROOT = Path(__file__).resolve().parent.parent
OFFICIAL_REV = "4f5a0e31008e2966e8f787964bcc4e1105e03dc3"  # HYPOTHESES.md section 2


@pytest.mark.parametrize("name,items", [("config.yaml", "data/items_pilot.jsonl"), ("config_full.yaml", "data/items_full.jsonl")])
def test_configs(name, items):
    cfg = yaml.safe_load(open(ROOT / name))
    assert cfg["items"] == items and (ROOT / items).exists()
    assert list(cfg["precisions"]) == ["fp16", "gptq4", "gptq3", "official4"]
    assert cfg["model_revision"] == "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    assert cfg["precisions"]["official4"]["revision"] == OFFICIAL_REV


def test_model_source_honours_pinned_revisions(monkeypatch):
    import huggingface_hub
    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, revision: calls.append((repo, revision)) or "/snap")
    cfg = yaml.safe_load(open(ROOT / "config_full.yaml"))
    assert model_source(cfg, "fp16") == (cfg["model_id"], cfg["model_revision"])
    assert model_source(cfg, "gptq4") == (cfg["precisions"]["gptq4"]["path"], None)
    assert model_source(cfg, "official4") == ("/snap", None)
    assert calls == [("Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4", OFFICIAL_REV)]
