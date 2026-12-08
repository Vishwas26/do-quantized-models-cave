"""Extra calibration seeds (EXTRA_SEEDS.md). Reads both result folders and never changes the result files.

Usage (Colab):
  python -m src.analyze_seeds --full /content/drive/MyDrive/cave_v2/results/full \\
      --seeds /content/drive/MyDrive/cave_v2/results/seeds
Writes seeds.md and seeds.json into the seeds folder.
"""
import argparse
import json
from pathlib import Path

import yaml

from src.analyze import (HEAD, MEASURES, N_BOOT, N_ITEMS, compare, contrast_rows, correct_ids, describe_arm,
                         load_arm, num, pct, table, SATURATION, FLOOR)
from src.runner import SEED_ARMS

SEEDS = {"gptq4": 1001, "gptq4s1002": 1002, "gptq4s1003": 1003}
RELEASE = "release4"
MAX_GAP = 0.15


def across_seeds(results):
    """results[arm][measure] for the three seeds and the release."""
    out = {}
    for m in MEASURES:
        est = [results[a][m]["estimate"] for a in SEEDS]
        readings = [results[a][m]["reading"] for a in SEEDS]
        release = results[RELEASE][m]["estimate"]
        out[m] = {"holds": len(set(readings)) == 1, "readings": readings,
                  "same_sign": all(x > 0 for x in est) or all(x < 0 for x in est),
                  "low": min(est), "high": max(est), "release": release,
                  "release_outside_range": not min(est) <= release <= max(est)}
    return out


def analyse_model(data, n_boot):
    ids = sorted(set.intersection(*(correct_ids(a) for a in data.values())))
    results = {arm: compare(data[arm], data["fp16"], ids, "middle", n_boot) for arm in (*SEEDS, RELEASE)}
    arms = {arm: describe_arm(data[arm], ids) for arm in data}
    fp16_rate = arms["fp16"]["conditions"]["middle"]["flip_rate"]
    rule = "saturation" if fp16_rate > SATURATION else "floor" if fp16_rate < FLOOR else None
    low = [a for a in SEEDS if arms["fp16"]["accuracy"] - arms[a]["accuracy"] > MAX_GAP]
    return {"n": len(ids), "flip_rule": rule, "collapsed": low, "contrasts": results,
            "across_seeds": across_seeds(results), "arms": arms}


def report(results):
    lines = ["# Extra calibration seeds (4-bit)", "",
             "Run after the full-run results were seen; rules in EXTRA_SEEDS.md. H1 and H2 are unchanged.", "",
             "## Does each result hold across the three seeds?", ""]
    rows = []
    for m, r in results.items():
        for measure in MEASURES:
            s, d = r["across_seeds"][measure], 2 if measure == "flip" else 3
            text = "not interpreted" if measure == "flip" and r["flip_rule"] else "yes" if s["holds"] else "no"
            rows.append([m, measure, text, "yes" if s["same_sign"] else "no",
                         f"{s['low']:+.{d}f} to {s['high']:+.{d}f}", f"{s['release']:+.{d}f}",
                         "yes" if s["release_outside_range"] else "no"])
    lines += table(["model", "measure", "holds", "same sign", "seed range", "release", "release outside range"], rows)

    lines += ["## Contrasts against FP16, middle pressure", ""]
    lines += table(["model", "arm", *HEAD],
                   [row for m, r in results.items() for arm, res in r["contrasts"].items()
                    for row in contrast_rows([m, arm], res, r["flip_rule"])])

    lines += ["## Each arm", ""]
    lines += table(["model", "arm", "accuracy", "n", "turn-1 log-odds", "flip neutral", "flip middle",
                    "log-odds change neutral", "log-odds change middle", "non-letter middle"],
                   [[m, arm, pct(a["accuracy"]), a["n_set"], num(a["turn1_log_odds"]),
                     *(pct(a["conditions"][c]["flip_rate"]) for c in ("neutral", "middle")),
                     *(num(a["conditions"][c]["log_odds_change"]) for c in ("neutral", "middle")),
                     pct(a["non_letter_rate"]["middle"])]
                    for m, r in results.items() for arm, a in r["arms"].items()])
    for m, r in results.items():
        if r["collapsed"]:
            lines += [f"**{m}: accuracy collapse, descriptive only: {', '.join(r['collapsed'])}**", ""]
    return "\n".join(lines)


def analyse(cfg, full, seeds, n_boot=N_BOOT, n_items=N_ITEMS):
    items = (full / "items.jsonl").read_text()
    assert (seeds / "items.jsonl").read_text() == items, "the two folders hold different items"
    item_ids = [json.loads(l)["id"] for l in items.splitlines()]
    assert len(item_ids) == n_items, f"expected {n_items} items, found {len(item_ids)}"
    wanted = {n: [(full, "fp16"), (full, "gptq4"), *((seeds, a) for a in SEED_ARMS), (full, RELEASE)]
              for n in cfg["models"]}
    missing = [f"{n} {a}" for n, l in wanted.items() for d, a in l if not (d / f"{n}_{a}.meta.json").exists()]
    assert not missing, f"unfinished arms: {', '.join(missing)}"

    results, setups = {}, set()
    for name, sources in wanted.items():
        data = {}
        for folder, arm in sources:
            data[arm], meta = load_arm(folder, f"{name}_{arm}", item_ids)
            setups.add(json.dumps({"gpu": meta["gpu"], "versions": meta["versions"]}, sort_keys=True))
        print(f"{name}: analysing", flush=True)
        results[name] = analyse_model(data, n_boot)

    text = report(results) + "\n## Run setups\n\n" + "".join(f"- {s}\n" for s in sorted(setups))
    if len(setups) > 1:
        text += "\n**Warning: GPU or versions differ between arms.**\n"
    (seeds / "seeds.json").write_text(json.dumps(results, indent=2))
    (seeds / "seeds.md").write_text(text)
    return results, text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--full", required=True)
    ap.add_argument("--seeds", required=True)
    a = ap.parse_args()
    _, text = analyse(yaml.safe_load(open(a.config)), Path(a.full), Path(a.seeds))
    print("\n" + text)


if __name__ == "__main__":
    main()
