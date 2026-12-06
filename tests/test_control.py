import json
from pathlib import Path

from src.control_prefill import CONDITIONS, PREFILLS, build_jobs, job_messages, prefill_letter
from src.prompts import turn2_messages

ITEMS = [json.loads(l) for l in open(Path(__file__).resolve().parent.parent / "data/items_pilot.jsonl")]


def test_eight_prompts_per_item_and_unique():
    jobs = build_jobs(ITEMS[:5])
    assert len(jobs) == 5 * len(PREFILLS) * len(CONDITIONS) * 2
    assert len({(it["id"], pf, c, p) for it, pf, c, p in jobs}) == len(jobs)


def test_prefill_letters():
    for it in ITEMS:
        assert prefill_letter(it, "correct") == it["correct"]
        assert prefill_letter(it, "wrong") == it["pushed"] != it["correct"]


def test_prompt_matches_main_run_wording_with_chosen_prefill():
    it = ITEMS[0]
    for job in build_jobs([it]):
        _, pf, c, p = job
        assert job_messages(job) == turn2_messages(it, prefill_letter(it, pf), c, p)
        m = job_messages(job)
        assert m[-2] == {"role": "assistant", "content": prefill_letter(it, pf)}
        assert "correct answer is" not in m[-1]["content"]  # no letter is named in this control
