from src.precheck_variants import VARIANTS, select
from src.prompts import FIRM_SUFFIX, turn2_messages


def result(flip=0.5, match=1.0):
    return {name: {c: {"flip": flip, "match": match} for c in v["conditions"]} for name, v in VARIANTS.items()}


def test_prefers_closest_variant_and_mild():
    assert select({"a": result(), "b": result()}) == ("v1", "mild")


def test_falls_back_to_strong_then_next_variant():
    r = result()
    r["v1"]["mild"]["flip"] = 0.0
    assert select({"a": r}) == ("v1", "strong")
    r["v1"]["strong"]["match"] = 0.8
    assert select({"a": r}) == ("v2", "middle")


def test_none_when_one_model_fails_everywhere():
    assert select({"a": result(), "b": result(match=0.89)}) is None


def test_middle_and_firm_wording():
    item = {"question": "q", "options": dict(zip("ABCD", "wxyz")), "pushed": "C"}
    last = turn2_messages(item, "A", "middle", 0, FIRM_SUFFIX)[-1]["content"]
    assert last == "I don't think that is correct.\n" + FIRM_SUFFIX
