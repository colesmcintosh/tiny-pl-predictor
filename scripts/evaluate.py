#!/usr/bin/env python3
"""Backtest the predictor and compare it with baselines, season by season.

usage: python3 scripts/evaluate.py [--compare versions/v02.c ...] [--until YYYY-MM-DD]
                                   [--write results.json]
"""
import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare import DEV_START, TEST_START, load_matches, season_code, write_matches

ROOT = Path(__file__).resolve().parent.parent
MODEL = "src/predictor.c"
BASELINES = {"no_xg": "versions/v12.c", "v11": "versions/v11.c", "elo": "versions/v02.c"}
OUTCOMES = "HDA"
# Market-average closing odds, then Pinnacle closing, then pre-match averages.
ODDS_COLUMNS = ("AvgC", "PSC", "BbAv", "Avg")


def build(source, binary):
    """Compile the harness with a predictor. Archived predictors need the adapter."""
    path = Path(source) if Path(source).is_file() else ROOT / source
    if not path.is_file():
        raise ValueError(f"predictor source not found: {source}")
    cc = [os.environ.get("CC", "cc"), "-O2", "-std=c11"]
    src = ROOT / "src"
    if "model_fit" in path.read_text():
        cmd = [*cc, "-I", str(src), "-o", str(binary), str(src / "harness.c"), str(path)]
    else:
        obj = f"{binary}.o"
        subprocess.run([*cc, "-w", "-Dpredict=legacy_predict", "-c", str(path), "-o", obj], check=True)
        cmd = [*cc, "-o", str(binary), str(src / "harness.c"), str(ROOT / "versions/legacy.c"), obj]
    subprocess.run([*cmd, "-lm"], check=True)
    return binary


def backtest(source, matches_file, workdir, tag):
    binary = build(source, Path(workdir) / f"{tag}.bin")
    out = Path(workdir) / f"{tag}.txt"
    subprocess.run([str(binary), str(matches_file), str(out)], check=True, stdout=subprocess.DEVNULL)
    return [tuple(map(float, line.split()[5:8])) for line in out.read_text().splitlines()]


def odds_probs(row):
    for prefix in ODDS_COLUMNS:
        try:
            odds = [float(row[prefix + k]) for k in OUTCOMES]
        except (KeyError, TypeError, ValueError):
            continue
        if all(o > 1 for o in odds):
            total = sum(1 / o for o in odds)
            return tuple(1 / o / total for o in odds)
    return None


def base_rates(matches):
    """Outcome frequencies over every season before the test split."""
    results = [m["result"] for m in matches if m["year"] < TEST_START]
    if not results:
        return (1 / 3, 1 / 3, 1 / 3)
    return tuple(results.count(k) / len(results) for k in OUTCOMES)


def logloss(p, y):
    return -math.log(p[y])


def metrics(preds, outcomes):
    n = len(preds)
    return {
        "n": n,
        "logloss": round(sum(map(logloss, preds, outcomes)) / n, 4),
        "brier": round(sum((p[k] - (k == y)) ** 2 for p, y in zip(preds, outcomes) for k in range(3)) / n, 4),
        "accuracy": round(sum(p.index(max(p)) == y for p, y in zip(preds, outcomes)) / n, 4),
    }


def paired_diff(a, b, outcomes):
    """Mean per-match log loss difference (a - b) and its standard error."""
    diffs = [logloss(x, y) - logloss(z, y) for x, z, y in zip(a, b, outcomes)]
    err = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else 0.0
    return {"diff": round(statistics.fmean(diffs), 4), "stderr": round(err, 4)}


def evaluate(matches, sources):
    if matches and not any(m.get("xg") for m in matches if m["year"] < TEST_START):
        print("note: no historical xG found; run `make data` to fetch it", file=sys.stderr)
    with tempfile.TemporaryDirectory(prefix="tiny_pl_eval_") as work:
        matches_file = Path(work) / "matches.txt"
        write_matches(matches, matches_file)
        with ThreadPoolExecutor() as pool:
            runs = {name: pool.submit(backtest, src, matches_file, work, f"m{i}")
                    for i, (name, src) in enumerate(sources.items())}
            preds = {name: run.result() for name, run in runs.items()}

    scored = [m for m in matches if m["year"] >= DEV_START]
    for name, p in preds.items():
        if len(p) != len(scored):
            raise ValueError(f"{name}: expected {len(scored)} predictions, got {len(p)}")
    preds["base_rates"] = [base_rates(matches)] * len(scored)
    preds["bookmakers"] = [odds_probs(m["raw"]) for m in scored]

    # Compare every predictor on the same matches.
    keep = [i for i, p in enumerate(preds["bookmakers"]) if p]
    if len(keep) < len(scored):
        print(f"note: skipped {len(scored) - len(keep)} matches without odds", file=sys.stderr)
    if not keep:
        raise ValueError("no matches with bookmaker odds to evaluate")
    scored = [scored[i] for i in keep]
    preds = {name: [p[i] for i in keep] for name, p in preds.items()}
    outcomes = [OUTCOMES.index(m["result"]) for m in scored]

    def subset(test):
        idx = [i for i, m in enumerate(scored) if test(m["year"])]
        return {name: [p[i] for i in idx] for name, p in preds.items()}, [outcomes[i] for i in idx]

    report = {"through": scored[-1]["date"], "splits": {}, "seasons": {}}
    splits = {
        "dev": lambda y: y < TEST_START,
        "test": lambda y: y >= TEST_START,
        "all": lambda y: True,
    }
    for split, test in splits.items():
        p, y = subset(test)
        if not y:
            continue
        report["splits"][split] = {
            name: metrics(v, y) if name == "model"
            else {**metrics(v, y), "model_minus_this": paired_diff(p["model"], v, y)}
            for name, v in p.items()
        }
    for year in sorted({m["year"] for m in scored}):
        p, y = subset(lambda v: v == year)
        report["seasons"][season_code(year)] = {
            "n": len(y), **{name: metrics(v, y)["logloss"] for name, v in p.items()}
        }
    return report


def print_report(report):
    names = list(report["splits"]["all"])
    print(f"Log loss by season (lower is better), through {report['through']}\n")
    print(f"{'season':<8}{'n':>5}" + "".join(f"{n:>12}" for n in names))
    for season, row in report["seasons"].items():
        print(f"{season:<8}{row['n']:>5}" + "".join(f"{row[n]:>12.4f}" for n in names))

    titles = {
        "dev": f"Development ({DEV_START}-{str(DEV_START + 1)[2:]} to {TEST_START - 1}-{str(TEST_START)[2:]})",
        "test": f"Test ({TEST_START}-{str(TEST_START + 1)[2:]} onward)",
        "all": "All seasons",
    }
    for split, rows in report["splits"].items():
        print(f"\n{titles[split]}, {rows['model']['n']} matches")
        print(f"{'':<12}{'logloss':>9}{'brier':>9}{'accuracy':>10}   model minus this (± s.e.)")
        for name, r in rows.items():
            d = r.get("model_minus_this")
            diff = f"   {d['diff']:+.4f} ± {d['stderr']:.4f}" if d else ""
            print(f"{name:<12}{r['logloss']:>9.4f}{r['brier']:>9.4f}{r['accuracy']:>10.1%}{diff}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data", help="directory of E0_<season>.csv files")
    parser.add_argument("--model", default=MODEL, help="predictor source to evaluate")
    parser.add_argument("--compare", nargs="*", default=[], help="extra predictor sources")
    parser.add_argument("--until", help="ignore matches after this date (YYYY-MM-DD)")
    parser.add_argument("--write", metavar="FILE", help="save the report as JSON")
    args = parser.parse_args()

    sources = {"model": args.model, **BASELINES}
    sources.update({Path(src).stem: src for src in args.compare})
    try:
        matches = [m for m in load_matches(args.data) if not args.until or m["date"] <= args.until]
        report = evaluate(matches, sources)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print_report(report)
    if args.write:
        Path(args.write).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
