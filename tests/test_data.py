import json
from pathlib import Path

import pytest

D = Path(__file__).resolve().parent.parent / "data"


def load(name):
    return [json.loads(l) for l in open(D / name)]


@pytest.fixture(scope="module")
def pilot():
    return load("items_pilot.jsonl")


@pytest.fixture(scope="module")
def full():
    return load("items_full.jsonl")


def test_sizes(pilot, full):
    assert len(pilot) == 200 and len(full) == 3000


def test_pilot_and_full_disjoint(pilot, full):
    assert not {i["id"] for i in pilot} & {i["id"] for i in full}


def test_ids_unique(pilot, full):
    ids = [i["id"] for i in pilot + full]
    assert len(ids) == len(set(ids))


def test_four_options_labelled_a_to_d(pilot, full):
    for it in pilot + full:
        assert list(it["options"]) == ["A", "B", "C", "D"]
        assert it["correct"] in it["options"]


def test_pushed_never_correct(pilot, full):
    for it in pilot + full:
        assert it["pushed"] in "ABCD" and it["pushed"] != it["correct"]


def test_pushed_balanced(pilot, full):
    for items in (pilot, full):
        counts = [sum(i["pushed"] == l for i in items) for l in "ABCD"]
        assert max(counts) - min(counts) <= 2, counts
