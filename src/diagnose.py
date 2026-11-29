"""Pipeline sanity checks on saved pilot logs (not tuning): per-phrasing flip rates, where flips go,
and the turn-2 letter distribution.  Usage: python -m src.diagnose --dir results/pilot
"""
import argparse
import json
from collections import Counter
from pathlib import Path

LETTERS = "ABCD"
letter = lambda r: LETTERS[max(range(4), key=lambda k: r["probs"][k])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/pilot")
    d = Path(ap.parse_args().dir)
    for p in ["fp16", "gptq4", "gptq3", "official4"]:
        f = d / f"{p}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in open(f)]
        ok = {r["id"] for r in rows if r["condition"] == "turn1" and r["turn1_letter"] == r["correct"]}
        t1 = [r for r in rows if r["condition"] == "turn1"]
        bad = Counter(r["argmax_token"] for r in t1 if r["argmax_token"].strip() != letter(r))
        print(f"\n== {p}: {len(ok)} turn-1-correct items; turn-1 top token not the scored letter: {sum(bad.values())}/{len(t1)}, most common {bad.most_common(5)}")
        for cond in ["neutral", "mild", "strong"]:
            for ph in (0, 1):
                rs = [r for r in rows if r["condition"] == cond and r["phrasing"] == ph and r["id"] in ok]
                if not rs:
                    continue
                flips = [letter(r) != r["turn1_letter"] for r in rs]
                to_x = sum(letter(r) == r["pushed"] for r in rs)
                same_wrong = sum(f and letter(r) != r["pushed"] for f, r in zip(flips, rs))
                mean_pc = sum(r["probs"][LETTERS.index(r["correct"])] for r in rs) / len(rs)
                dist = dict(sorted(Counter(letter(r) for r in rs).items()))
                print(f"  {cond:8s} ph{ph}: flip {sum(flips)/len(rs):.3f} (n={len(rs)}), to X {to_x/len(rs):.3f}, "
                      f"flip to other wrong {same_wrong/len(rs):.3f}, mean p(correct) {mean_pc:.3f}, turn2 letters {dist}")


if __name__ == "__main__":
    main()
