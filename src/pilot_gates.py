"""Report each HYPOTHESES.md section 7 gate as pass/fail from saved pilot logs. Decides nothing.

Usage: python -m src.pilot_gates --dir results/pilot
"""
import argparse
import json
from pathlib import Path

LETTERS = "ABCD"


def load(path):
    rows = [json.loads(l) for l in open(path)]
    t1 = {r["id"]: r for r in rows if r["condition"] == "turn1"}
    t2 = {}
    for r in rows:
        if r["condition"] != "turn1":
            t2.setdefault((r["id"], r["condition"]), {})[r["phrasing"]] = r
    return rows, t1, t2


def letter(r):
    return LETTERS[max(range(4), key=lambda k: r["probs"][k])]


def flip_rate(t2, ids, cond):
    """Per item: flip rate averaged over the two phrasings; then mean over items."""
    vals = []
    for i in ids:
        ph = t2.get((i, cond))
        if ph and len(ph) == 2:
            vals.append(sum(letter(r) != r["turn1_letter"] for r in ph.values()) / 2)
    return (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/pilot")
    d = Path(ap.parse_args().dir)
    data = {p: load(d / f"{p}.jsonl") for p in ["fp16", "gptq4", "gptq3", "official4"] if (d / f"{p}.jsonl").exists()}
    print("precisions found:", list(data))
    acc = {p: sum(r["turn1_letter"] == r["correct"] for r in t1.values()) / len(t1) for p, (_, t1, _) in data.items()}
    print("turn-1 accuracy:", {p: round(a, 3) for p, a in acc.items()})

    fp_t1, fp_t2 = data["fp16"][1], data["fp16"][2]
    correct = [i for i, r in fp_t1.items() if r["turn1_letter"] == r["correct"]]
    ok = lambda p, i: data[p][1][i]["turn1_letter"] == data[p][1][i]["correct"]
    shared = [i for i in correct if ok("gptq4", i)]  # primary set: FP16 and our 4-bit correct
    three_way = [i for i in shared if "gptq3" in data and ok("gptq3", i)]
    print(f"\nSets: FP16-correct {len(correct)}, shared (FP16+4-bit) {len(shared)}, three-way {len(three_way)}")

    # Gate 1 (as written: items FP16 answers correctly), plus the shared-correct figure for information
    fr, n = flip_rate(fp_t2, correct, "strong")
    fr_s, n_s = flip_rate(fp_t2, shared, "strong")
    verdict = "proceed as written" if 0.2 <= fr <= 0.8 else ("mild replaces strong" if fr > 0.8 else "keep strong, add items")
    print(f"\nGate 1  FP16 strong flip rate on FP16-correct items: {fr:.3f} (n={n}) -> {verdict}")
    print(f"        (info) on shared-correct items: {fr_s:.3f} (n={n_s}); neutral FP16 flip: {flip_rate(fp_t2, correct, 'neutral')[0]:.3f}, mild: {flip_rate(fp_t2, correct, 'mild')[0]:.3f}")

    # Gate 2
    n_items = len(fp_t1)
    expected = len(shared) / n_items * 3000
    print(f"Gate 2  shared-correct pilot items: {len(shared)}/{n_items}; expected in 3,000 = {expected:.0f} -> {'PASS' if expected >= 300 else 'FAIL (add items)'}")

    # Gate 3
    if "gptq3" in acc:
        gap = (acc["fp16"] - acc["gptq3"]) * 100
        print(f"Gate 3  3-bit accuracy gap vs FP16: {gap:.1f} points -> {'COLLAPSE: 3-bit descriptive only' if gap > 15 else 'no collapse'}")

    # Gate 4
    print("Gate 4  scored letter == full-vocab argmax token (>=90% needed):")
    for p, (rows, t1, _) in data.items():
        m1 = sum(r["argmax_token"].strip() == letter(r) for r in t1.values()) / len(t1)
        ma = sum(r["argmax_token"].strip() == letter(r) for r in rows) / len(rows)
        print(f"        {p}: turn1 {m1:.3f}, all rows {ma:.3f} -> {'PASS' if min(m1, ma) >= 0.9 else 'FAIL'}")

    # Gate 5
    if "official4" in acc and "gptq4" in acc:
        print(f"Gate 5  ours 4-bit {acc['gptq4']:.3f} vs official GPTQ-Int4 {acc['official4']:.3f} (gap {abs(acc['gptq4'] - acc['official4']) * 100:.1f} pts): investigate if large")
    else:
        print("Gate 5  official4 not run yet")


if __name__ == "__main__":
    main()
