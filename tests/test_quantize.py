from types import SimpleNamespace

import pytest

from src.quantize import EXPECTED, check_settings, dest_dir, is_done


def test_check_settings():
    assert check_settings(SimpleNamespace(**EXPECTED)) == []
    assert check_settings(SimpleNamespace(**{k: v for k, v in EXPECTED.items() if k != "sym"})) == ["sym"]
    with pytest.raises(AssertionError):
        check_settings(SimpleNamespace(**{**EXPECTED, "desc_act": True}))


def test_done_only_after_meta_written(tmp_path):
    dest_dir(tmp_path, "qwen", 4).mkdir()
    assert not is_done(tmp_path, "qwen", 4)
    (dest_dir(tmp_path, "qwen", 4) / "quant_meta.json").write_text("{}")
    assert is_done(tmp_path, "qwen", 4)
