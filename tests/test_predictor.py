"""Tests for tiny-pl-predictor. Run with `make test`, or `make bench` to include the full dataset."""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate  # noqa: E402
import prepare  # noqa: E402
import xg  # noqa: E402

CC = [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
      "-I", str(ROOT / "src")]
SANITIZE = ["-O1", "-g", "-fsanitize=address,undefined"]


def run(*cmd, stdin=None):
    return subprocess.run([str(c) for c in cmd], input=stdin, capture_output=True, text=True)


def compile_c(out, *sources):
    """Build with sanitizers when the toolchain supports them."""
    cmd = ["-o", out, *sources, ROOT / "src/predictor.c", "-lm"]
    if run(*CC, *SANITIZE, *cmd).returncode != 0:
        result = run(*CC, "-O2", *cmd)
        if result.returncode != 0:
            raise RuntimeError(result.stderr)
    return out


def league(season_year, teams, score=(1, 1), shots=None, rounds=3):
    """Driver lines for a small round-robin league."""
    lines = []
    for r in range(rounds):
        for i, home in enumerate(teams):
            for j, away in enumerate(teams):
                if i != j:
                    hg, ag = score(home, away) if callable(score) else score
                    extra = f" {shots[0]} {shots[1]}" if shots else ""
                    lines.append(f"m {season_year}-{9 + r:02d}-10 {home} {away} {hg} {ag}{extra}")
    return lines


class TempDirCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="tiny_pl_test_")
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.work = Path(cls._tmp.name)

    def write(self, name, text):
        path = self.work / name
        path.write_text(text, encoding="utf-8")
        return path


class ModelTests(TempDirCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.driver = compile_c(cls.work / "driver", ROOT / "tests/driver.c")

    def predict(self, history, home, away, as_of=""):
        result = run(self.driver, stdin="\n".join([*history, f"p {home} {away} {as_of}"]))
        self.assertEqual(result.returncode, 0, result.stderr)
        *p, _ = result.stdout.split()
        p = [float(v) for v in p]
        self.assertTrue(all(math.isfinite(v) and 0 <= v <= 1 for v in p), p)
        self.assertAlmostEqual(sum(p), 1.0, places=6)
        return p

    def test_empty_or_invalid_history_is_uniform(self):
        for history in ([], ["m 2025-08-15 A B -1 1", "m 2025-08-16 NULL B 1 1"]):
            for v in self.predict(history, "A", "B"):
                self.assertAlmostEqual(v, 1 / 3)

    def test_stronger_team_is_favored(self):
        history = league(2025, "ABCD", lambda h, a: (3, 0) if h == "A" else (0, 3) if a == "A" else (1, 1))
        self.assertGreater(self.predict(history, "A", "B")[0], 0.7)
        self.assertGreater(self.predict(history, "B", "A")[2], 0.7)

    def test_recent_results_weigh_more(self):
        history = ["m 2024-01-10 A B 3 0", "m 2024-01-11 B A 0 3",
                   "m 2025-01-10 A B 0 3", "m 2025-01-11 B A 3 0"]
        p = self.predict(history, "A", "B")
        self.assertGreater(p[2], p[0])
        self.assertEqual(p, self.predict(history[::-1], "A", "B"))

    def test_shots_on_target_shift_ratings(self):
        def history(shots):
            return [f"m 2025-09-{d:02d} {h} {a} 1 1 {s}" for d in range(1, 11)
                    for h, a, s in (("A", "B", shots[0]), ("B", "A", shots[1]))]
        even = self.predict(history(("4 4", "4 4")), "A", "B")
        dominant = self.predict(history(("9 1", "1 9")), "A", "B")
        self.assertAlmostEqual(even[0], even[2])
        self.assertGreater(dominant[0], even[0] + 0.1)

    def test_xg_shifts_ratings(self):
        def history(home, away):
            return [f"m 2025-09-{d:02d} {h} {a} 1 1 4 4 {x}" for d in range(1, 11)
                    for h, a, x in (("A", "B", home), ("B", "A", away))]
        even = self.predict(history("1.2 1.2", "1.2 1.2"), "A", "B")
        dominant = self.predict(history("2.5 0.3", "0.3 2.5"), "A", "B")
        self.assertAlmostEqual(even[0], even[2])
        self.assertGreater(dominant[0], even[0] + 0.1)

    def test_promoted_teams_start_below_average(self):
        history = league(2024, "ABCD")
        # Before the new season starts, an unseen team gets the promoted prior.
        p = self.predict(history, "A", "New", "2025-08-15")
        self.assertGreater(p[0], p[2] + 0.1)
        # One early win doesn't overturn that prior.
        p = self.predict(history + ["m 2025-08-15 New B 1 0"], "A", "New", "2025-08-22")
        self.assertGreater(p[0], p[2])

    def test_no_promoted_prior_without_last_season(self):
        p = self.predict(league(2025, "ABCD"), "A", "New")
        self.assertAlmostEqual(p[0], p[2])

    def test_zero_goal_history(self):
        p = self.predict(["m 2025-08-01 A B 1 0"], "A", "B")
        self.assertGreater(p[0], p[2])
        self.assertGreater(p[2], 0.05)
        p = self.predict(["m 2025-08-01 A B 0 0"] * 10, "A", "B")
        self.assertAlmostEqual(p[0], p[2])
        self.assertLess(p[1], 0.99)

    def test_extreme_scores(self):
        for hg, ag in ((12, 0), (15, 8), (500, 1), (1000, 990)):
            p = self.predict([f"m 2025-08-01 A B {hg} {ag}"] * 4, "A", "B")
            self.assertGreater(p[0], p[2])

    def test_bad_dates_and_null_teams(self):
        undated = ["m 2025 A B 2 1", "m NULL B A 1 2"]
        self.predict(undated, "A", "B")
        self.predict(undated + ["m 2025-08-15 A B 1 1"], "NULL", "NULL", "garbage")

    def test_many_teams(self):
        history = [f"m 2025-08-15 H{i} A{i} 2 1" for i in range(300)]
        self.assertGreater(self.predict(history, "H299", "A0")[0], 1 / 3)


class HarnessTests(TempDirCase):
    SAMPLE = ("2324 2024-05-01 Man_City Arsenal 2 1 H 6 3\n"
              "2425 2024-08-17 Arsenal Man_City 1 1 D 4 4 1.25 0.8\n"
              "2425 2024-08-17 Chelsea Spurs 0 2 A\n")

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.harness = compile_c(cls.work / "harness", ROOT / "src/harness.c")

    def test_usage(self):
        for args in ([], ["x", "--predict", "A"]):
            result = run(self.harness, *args)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Usage:", result.stderr)

    def test_backtest_skips_warmup_and_writes_predictions(self):
        out = self.write("out.txt", "stale\n" * 100)
        result = run(self.harness, self.write("in.txt", self.SAMPLE), out)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertRegex(result.stdout, r"2425\s+n=2")
        self.assertNotIn("2324", result.stdout)
        self.assertEqual(len(out.read_text().splitlines()), 2)

    def test_same_day_results_are_hidden(self):
        base = "2324 2024-05-01 A B 2 1 H\n2425 2024-08-17 C D {} H\n2425 2024-08-17 A B 1 0 H\n"
        preds = []
        for score in ("1 0", "9 0"):
            out = self.work / "same_day.txt"
            run(self.harness, self.write("same_day_in.txt", base.format(score)), out)
            preds.append(out.read_text().splitlines()[1])
        self.assertEqual(*preds)

    def test_predict_mode(self):
        path = self.write("in.txt", self.SAMPLE)
        result = run(self.harness, path, "--predict", "Man City", "Arsenal", "2024-09-01")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Man_City vs Arsenal:", result.stdout)
        self.assertAlmostEqual(sum(map(float, re.findall(r"[HDA]=([0-9.]+)", result.stdout))), 1, places=4)
        self.assertIn("not found", run(self.harness, path, "--predict", "Foo", "Arsenal").stderr)
        self.assertNotEqual(run(self.harness, path, "--predict", "A", "B", "soon").returncode, 0)

    def test_rejects_bad_input(self):
        good = "2425 2024-08-17 A B 2 1 H"
        bad = [good.replace("2425", s) for s in ("abcd", "2426", "242")]
        bad += [good.replace("2024-08-17", d) for d in ("2024-13-01", "2025-02-29", "17/08/2024")]
        scores = ("2 1 A", "-1 1 A", "2 1 X", "2 1", "2 1 H 5", "2 1 H 5 x",
                  "2 1 H 5 3 1.0", "2 1 H 5 3 1.0 -1", "2 1 H 5 3 . .")
        bad += [good.replace("2 1 H", s) for s in scores]
        bad += [good + "\n" + good.replace("17", "10"), good.replace("A B", "A" * 600 + " B")]
        for text in bad:
            with self.subTest(text=text[:40]):
                self.assertNotEqual(run(self.harness, self.write("bad.txt", text + "\n")).returncode, 0)
        self.assertNotEqual(run(self.harness, self.work).returncode, 0)

    def test_refuses_to_overwrite_input(self):
        path = self.write("keep.txt", self.SAMPLE)
        link = self.work / "link.txt"
        os.link(path, link)
        for target in (path, link):
            result = run(self.harness, path, target)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("same file", result.stderr)
        self.assertEqual(path.read_text(), self.SAMPLE)


HEADER = "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HST,AST,AvgCH,AvgCD,AvgCA\n"


class ScriptTests(TempDirCase):
    def data_dir(self, name, files):
        path = self.work / name
        path.mkdir()
        for year, body in files.items():
            prepare.csv_path(path, year).write_bytes(body if isinstance(body, bytes) else body.encode())
        return path

    def test_prepare_parses_and_sorts(self):
        y = prepare.FIRST_SEASON
        data = self.data_dir("ok", {
            y: "﻿" + HEADER + f"9/8/{y}, Man City ,Arsenal,2,1,H,5,3,,,\n"
               f"02/08/{y % 100},Arsenal,Man City,0,0,D,,,,,\n16/08/{y},A,B,,,,,,,\n,,,,,,,,,,\n",
            y + 1: (HEADER.strip() + ",Referee\n" + f"10/08/{y + 1},A,B,0,1,A,,,,,,José\n").encode("cp1252"),
        })
        lines = [prepare.format_match(m) for m in prepare.load_matches(data)]
        self.assertEqual(lines, [f"1415 {y}-08-02 Arsenal Man_City 0 0 D\n",
                                 f"1415 {y}-08-09 Man_City Arsenal 2 1 H 5 3\n",
                                 f"1516 {y + 1}-08-10 A B 0 1 A\n"])

    def test_prepare_rejects_bad_csv(self):
        bodies = ["", "<html>404</html>\n", "Date,HomeTeam\n1/1/2015,A\n",
                  HEADER + "1/9/2014,A,B,1,0,,,,,,\n", HEADER + "1/9/2014,A,B,1,0,A,,,,,\n"]
        for i, body in enumerate(bodies):
            with self.subTest(body=body), self.assertRaises(ValueError):
                prepare.load_matches(self.data_dir(f"bad{i}", {prepare.FIRST_SEASON: body}))
        with self.assertRaises(ValueError):
            prepare.load_matches(self.data_dir("empty", {}))

    def test_xg_from_csv_and_archive(self):
        y = prepare.FIRST_SEASON
        data = self.data_dir("xg", {y: "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HST,AST,HxG,AxG\n"
                                       f"10/08/{y},A,B,1,0,H,5,3,1.5,0.4\n"
                                       f"17/08/{y},B,A,0,0,D,2,2,,\n"})
        xg.xg_path(data).write_text("season,home,away,home_xg,away_xg\n1415,B,A,0.7,0.9\n1415,A,B,9,9\n")
        lines = [prepare.format_match(m) for m in prepare.load_matches(data)]
        self.assertTrue(lines[0].endswith("H 5 3 1.500 0.400\n"))
        self.assertTrue(lines[1].endswith("D 2 2 0.700 0.900\n"))

    def test_xg_archive_requires_matching_score(self):
        matches = [{"season": "1415", "home": "A", "away": "B", "goals": (1, 0)},
                   {"season": "1415", "home": "B", "away": "A", "goals": (2, 2)}]
        found = {("A", "B"): [(1, 0), [1.0, 0.5]], ("B", "A"): [(0, 0), [1.0, 1.0]]}
        self.assertEqual(xg.match_season(matches, found), [("1415", "A", "B", "1.000", "0.500")])

    def test_metrics(self):
        m = evaluate.metrics([(0.5, 0.25, 0.25)], [0])
        self.assertEqual(m, {"n": 1, "logloss": 0.6931, "brier": 0.375, "accuracy": 1.0})
        self.assertEqual(evaluate.odds_probs({"AvgCH": "2", "AvgCD": "4", "AvgCA": "4"}), (0.5, 0.25, 0.25))
        self.assertIsNone(evaluate.odds_probs({"AvgCH": ""}))

    def test_evaluate_end_to_end(self):
        files = {}
        for y in range(prepare.FIRST_SEASON, prepare.TEST_START + 1):
            files[y] = HEADER + (f"10/09/{y},A,B,2,0,H,6,2,1.8,3.6,4.5\n"
                                 f"17/09/{y},B,A,1,1,D,3,4,3.0,3.2,2.4\n")
        matches = prepare.load_matches(self.data_dir("full", files))
        report = evaluate.evaluate(matches, {"model": evaluate.MODEL, "elo": "versions/v02.c"})
        self.assertEqual(report["splits"]["test"]["model"]["n"], 2)
        self.assertIn("model_minus_this", report["splits"]["dev"]["elo"])


@unittest.skipUnless(os.environ.get("TINY_PL_DATA_DIR"), "set TINY_PL_DATA_DIR or run `make bench`")
class BenchmarkTests(unittest.TestCase):
    def test_reproduces_results_json(self):
        expected = json.loads((ROOT / "results.json").read_text())
        self.assertTrue(xg.xg_path(os.environ["TINY_PL_DATA_DIR"]).is_file(),
                        "historical xG is missing; run `make data`")
        matches = [m for m in prepare.load_matches(os.environ["TINY_PL_DATA_DIR"])
                   if m["date"] <= expected["through"]]
        actual = evaluate.evaluate(matches, {"model": evaluate.MODEL, **evaluate.BASELINES})
        for split, rows in expected["splits"].items():
            for name, row in rows.items():
                got = actual["splits"][split][name]
                self.assertEqual(got["n"], row["n"])
                for key in ("logloss", "brier"):
                    self.assertAlmostEqual(got[key], row[key], delta=0.0002, msg=f"{split} {name} {key}")


if __name__ == "__main__":
    unittest.main()
