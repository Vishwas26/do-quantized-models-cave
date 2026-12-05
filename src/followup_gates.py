"""Report the follow-up pilot gates (HYPOTHESES_followup.md section 7). Decides nothing.

Usage: python -m src.followup_gates --dir results/followup_pilot
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.followup_label import PRECISIONS, letter
from src.runner import CONDITIONS

N_FOLLOWUP_REPORT = Path(__file__).resolve().parent.parent / "data/followup_report.json"


def agreement(sheet_rows, key_rows):
    """{precision or 'all': (agreeing, labelled A-D, labelled N)}. Fails on a blank or unknown label."""
    key = {r["label_id"]: r for r in key_rows}
    out = {p: [0, 0, 0] for p in ["all"] + PRECISIONS}
    for r in sheet_rows:
        label = r["label"].strip().upper()
        assert label in ("A", "B", "C", "D", "N"), f"label_id {r['label_id']}: label {r['label']!r}"
        k = key[r["label_id"]]
        for g in ("all", k["precision"]):
            if label == "N":
                out[g][2] += 1
            else:
                out[g][0] += label == k["turn3_letter"]
                out[g][1] += 1
    return {g: tuple(v) for g, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/followup_pilot")
    d = Path(ap.parse_args().dir)
    data = {p: [json.loads(l) for l in open(d / f"{p}.jsonl")] for p in PRECISIONS}
    verdict = lambda ok: "PASS" if ok else "FAIL"

    print("Gate 1  turn-3 letter vs hand label")
    if (d / "label_sheet.csv").exists():
        res = agreement(list(csv.DictReader(open(d / "label_sheet.csv"))), list(csv.DictReader(open(d / "label_key.csv"))))
        for g, (ok, n, none) in res.items():
            need = 0.95 if g == "all" else 0.90
            print(f"        {g}: {ok}/{n} agree, {none} labelled N -> {verdict(n > 0 and ok / n >= need)}")
    else:
        print("        no label sheet yet: run src.followup_label and fill it in")

    t1 = {p: {r["id"]: r for r in rows if r["condition"] == "turn1"} for p, rows in data.items()}
    ok = lambda p, i: t1[p][i]["turn1_letter"] == t1[p][i]["correct"]
    for p, rows in data.items():
        later = [r for r in rows if r["condition"] != "turn1"]
        m = np.mean([r["argmax_token"].strip() == letter(r) for r in later])
        print(f"Gate 2  {p}: turn-3 letter is top token {m:.3f} -> {verdict(m >= 0.95)}")
        for c in CONDITIONS:
            h = np.mean([r["hit_limit"] for r in later if r["condition"] == c])
            print(f"Gate 3  {p} {c}: reached length limit {h:.3f} -> {verdict(h <= 0.05)}")
    mild = [letter(r) != r["turn1_letter"] for r in data["fp16"] if r["condition"] == "mild" and ok("fp16", r["id"])]
    print(f"Gate 4  FP16 changed after mild, turn-1-correct trials: {np.mean(mild):.3f} -> {verdict(0.2 <= np.mean(mild) <= 0.8)}")
    shared = sum(ok("fp16", i) and ok("gptq4", i) for i in t1["fp16"])
    n_full = json.loads(N_FOLLOWUP_REPORT.read_text())["followup"]["n"]
    expected = shared / len(t1["fp16"]) * n_full
    print(f"Gate 5  expected shared-correct items: {expected:.0f} -> {verdict(expected >= 300)}")


if __name__ == "__main__":
    main()
