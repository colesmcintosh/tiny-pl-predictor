#!/usr/bin/env python3
"""Standalone regression test suite for tiny-pl-predictor.

Runs all builds and tests inside fresh temporary directories and never modifies
or deletes pre-existing files outside its own temporary directories.
Set TINY_PL_DATA_DIR=<dir-with-E0_*.csv> to also verify full-dataset benchmarks.
"""
import csv
import datetime
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CC = os.environ.get("CC", "gcc")

DIRECT_DRIVER_C = r"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *date; const char *home; const char *away; int hg, ag; } Match;
void predict(const Match *h, int n, const char *home, const char *away, double *p);

static void emit(const char *tag, const double *p) {
    printf("%s %.17g %.17g %.17g\n", tag, p[0], p[1], p[2]);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *mode = argv[1];
    double p[3] = {-1, -1, -1};

    if (!strcmp(mode, "empty")) {
        Match m[1] = {{"2025-08-15", "A", "B", 1, 1}};
        predict(m, 0, "A", "B", p); emit("n0", p);
        predict(m, -5, "A", "B", p); emit("nneg", p);
        predict(NULL, 5, "A", "B", p); emit("null_h", p);
        Match bad[2] = {
            {"2025-08-15", "A", "B", -1, 1},
            {"2025-08-16", NULL, "B", 1, 1},
        };
        predict(bad, 2, "A", "B", p); emit("all_invalid", p);
        return 0;
    }

    if (!strcmp(mode, "zero_goals")) {
        Match m10[1] = {{"2025-08-01", "Team_A", "Team_B", 1, 0}};
        predict(m10, 1, "Team_A", "Team_B", p); emit("1-0_AB", p);
        predict(m10, 1, "Team_B", "Team_A", p); emit("1-0_BA", p);

        Match m01[1] = {{"2025-08-01", "Team_A", "Team_B", 0, 1}};
        predict(m01, 1, "Team_A", "Team_B", p); emit("0-1_AB", p);

        Match m00[1] = {{"2025-08-01", "Team_A", "Team_B", 0, 0}};
        predict(m00, 1, "Team_A", "Team_B", p); emit("0-0_1", p);

        Match m00_10[10];
        for (int i = 0; i < 10; i++) m00_10[i] = (Match){"2025-08-01", "Team_A", "Team_B", 0, 0};
        predict(m00_10, 10, "Team_A", "Team_B", p); emit("0-0_10", p);
        return 0;
    }

    if (!strcmp(mode, "extreme_rates")) {
        Match ext[20];
        for (int i = 0; i < 10; i++) {
            ext[2*i]   = (Match){"2025-05-01", "Giant", "Minnow", 12, 0};
            ext[2*i+1] = (Match){"2025-05-02", "Avg1",  "Avg2",    1, 1};
        }
        predict(ext, 20, "Giant", "Minnow", p); emit("mismatch_12_0", p);
        predict(ext, 20, "Minnow", "Giant", p); emit("mismatch_rev", p);

        Match ext_bal[20];
        for (int i = 0; i < 5; i++) {
            ext_bal[4*i]   = (Match){"2025-05-01", "Giant", "Minnow", 12, 0};
            ext_bal[4*i+1] = (Match){"2025-05-02", "Minnow", "Giant", 0, 12};
            ext_bal[4*i+2] = (Match){"2025-05-03", "Avg1",  "Avg2",   1, 1};
            ext_bal[4*i+3] = (Match){"2025-05-04", "Avg2",  "Avg1",   1, 1};
        }
        predict(ext_bal, 20, "Giant", "Minnow", p); emit("mismatch_bal_home", p);
        predict(ext_bal, 20, "Minnow", "Giant", p); emit("mismatch_bal_away", p);

        Match hi[4] = {
            {"2025-08-01", "A", "B", 15, 8},
            {"2025-08-02", "A", "B", 15, 8},
            {"2025-08-03", "A", "B", 15, 8},
            {"2025-08-04", "A", "B", 15, 8},
        };
        predict(hi, 4, "A", "B", p); emit("high_15_8", p);

        Match huge1[2] = {
            {"2025-08-01", "A", "B", 500, 1},
            {"2025-08-02", "B", "A", 1, 500},
        };
        predict(huge1, 2, "A", "B", p); emit("huge_500_1", p);

        Match huge2[2] = {
            {"2025-08-01", "A", "B", 1000, 990},
            {"2025-08-02", "A", "B", 1000, 990},
        };
        predict(huge2, 2, "A", "B", p); emit("huge_1000_990", p);
        return 0;
    }

    if (!strcmp(mode, "dates_and_nulls")) {
        Match uns[2] = {
            {"2099-01-01", "A", "B", 2, 1},
            {"2025-08-15", "B", "A", 1, 1},
        };
        predict(uns, 2, "A", "B", p); emit("unsorted", p);

        Match sd[3] = {
            {"2025", "A", "B", 2, 1},
            {"", "B", "A", 1, 2},
            {NULL, "A", "B", 1, 1},
        };
        predict(sd, 3, "A", "B", p); emit("short_null_dates", p);
        predict(sd, 3, NULL, NULL, p); emit("null_targets", p);
        return 0;
    }

    if (!strcmp(mode, "match_limit")) {
        const int N = 10050;
        Match *arr = malloc((size_t)N * sizeof(*arr));
        if (!arr) return 3;
        for (int i = 0; i < N; i++) {
            arr[i] = (Match){"2025-08-15", "A", "B", (i < 51) ? 9 : 1, (i < 51) ? 0 : 2};
        }
        predict(arr, 9999, "A", "B", p); emit("n9999", p);
        predict(arr, 10000, "A", "B", p); emit("n10000", p);
        predict(arr, N, "A", "B", p); emit("n10050", p);
        predict(arr + (N - 9999), 9999, "A", "B", p); emit("tail9999", p);

        /* Pre-filter truncation: valid rows only in 0..5, invalid in 6..10004 */
        const int M = 10005;
        for (int i = 0; i < M; i++) {
            arr[i] = (Match){"2025-08-15", "A", "B", (i < 6) ? 3 : -1, (i < 6) ? 1 : -1};
        }
        predict(arr, M, "A", "B", p); emit("prefilter_trunc", p);
        free(arr);
        return 0;
    }

    if (!strcmp(mode, "team_limit")) {
        static char names[270][16];
        for (int i = 0; i < 270; i++) sprintf(names[i], "T%03d", i);

        Match m256[128];
        for (int i = 0; i < 128; i++) {
            m256[i] = (Match){"2025-08-15", names[2*i], names[2*i+1], 2, 1};
        }
        predict(m256, 128, "T000", "T255", p); emit("t256_exact", p);

        /* 270 teams: oldest excluded match carries a far-future date 2099-01-01 to verify
           td is computed only across kept matches (id[i] >= 0). */
        Match m270[135];
        for (int i = 0; i < 135; i++) {
            const char *dt = (i == 0) ? "2099-01-01" : "2025-08-15";
            int hg = (i < 7) ? 9 : (i == 134) ? 6 : 1;
            int ag = (i < 7) ? 0 : (i == 134) ? 0 : 1;
            m270[i] = (Match){dt, names[2*i], names[2*i+1], hg, ag};
        }
        predict(m270, 135, "T268", "T269", p); emit("t270_newest", p);
        predict(m270, 135, "T000", "T001", p); emit("t270_dropped_oldest", p);
        predict(m270, 135, "Unseen1", "Unseen2", p); emit("t270_unseen", p);

        /* Atomic 256-team slot check: when T == 255, an older 2-new-team match is skipped
           without consuming slot 255, leaving slot 255 available for FinalTeam vs Shared. */
        Match mslot[130];
        mslot[0] = (Match){"2025-08-15", "FinalTeam", "Shared", 6, 0};
        mslot[1] = (Match){"2025-08-15", "OrphanA", "OrphanB", 1, 1};
        mslot[2] = (Match){"2025-08-15", "Shared", "Shared", 1, 1};
        for (int i = 0; i < 127; i++) {
            mslot[3 + i] = (Match){"2025-08-15", names[2*i], names[2*i+1], 1, 1};
        }
        predict(mslot, 130, "FinalTeam", "Shared", p); emit("t255_slot_kept", p);
        return 0;
    }

    return 2;
}
"""

CLIP_STUB_C = r"""
typedef struct { const char *date, *home, *away; int hg, ag; } Match;
void predict(const Match *h, int n, const char *home, const char *away, double *p) {
    (void)h; (void)n; (void)home; (void)away;
    /* p[2]=0 clips to 1e-6 -> sum=1.000001.
       Without post-clip renormalization: p[0]=0.9999955 prints as "1.00000".
       With post-clip renormalization: p[0]=0.9999945000055 prints as "0.99999". */
    p[0] = 0.9999955; p[1] = 0.0000045; p[2] = 0.0;
}
"""


def run_cmd(cmd, cwd, env=None):
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def compile_c(out_path, sources, cwd, asan=False):
    flags = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if asan else ["-O2"]
    cmd = [
        CC,
        *flags,
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Wpedantic",
        "-Werror",
        "-o",
        str(out_path),
        *(str(s) for s in sources),
        "-lm",
    ]
    return run_cmd(cmd, cwd=cwd)


def parse_direct_output(stdout):
    out = {}
    for line in stdout.strip().splitlines():
        parts = line.split()
        out[parts[0]] = tuple(float(x) for x in parts[1:4])
    return out


def score_prob_rows(prob_outcome_pairs):
    n = len(prob_outcome_pairs)
    ll = br = acc = 0.0
    for p, y in prob_outcome_pairs:
        ll -= math.log(p[y])
        br += sum((p[k] - (1 if k == y else 0)) ** 2 for k in range(3))
        acc += p.index(max(p)) == y
    return n, ll / n, br / n, acc / n


class TinyPLPredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir_obj = tempfile.TemporaryDirectory(prefix="tiny_pl_test_")
        cls.work = Path(cls._tmpdir_obj.name)

        cls.harness_strict = cls.work / "harness_strict"
        res = compile_c(cls.harness_strict, [REPO / "harness.c", REPO / "predictor.c"], cls.work)
        if res.returncode != 0:
            raise RuntimeError(f"Strict compile failed:\n{res.stderr}")

        cls.direct_src = cls.work / "direct_driver.c"
        cls.direct_src.write_text(DIRECT_DRIVER_C, encoding="utf-8")

        cls.harness_bin = cls.harness_strict
        cls.direct_bin = cls.work / "direct_driver"
        cls.asan_enabled = False

        # Prefer ASan/UBSan builds when supported by the toolchain.
        asan_harness = cls.work / "harness_asan"
        asan_direct = cls.work / "direct_asan"
        r1 = compile_c(asan_harness, [REPO / "harness.c", REPO / "predictor.c"], cls.work, asan=True)
        r2 = compile_c(asan_direct, [cls.direct_src, REPO / "predictor.c"], cls.work, asan=True)
        if r1.returncode == 0 and r2.returncode == 0:
            cls.harness_bin = asan_harness
            cls.direct_bin = asan_direct
            cls.asan_enabled = True
        else:
            r3 = compile_c(cls.direct_bin, [cls.direct_src, REPO / "predictor.c"], cls.work)
            if r3.returncode != 0:
                raise RuntimeError(f"Direct driver compile failed:\n{r3.stderr}")

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir_obj.cleanup()

    def assertValidProbs(self, p, label=""):
        self.assertEqual(len(p), 3, label)
        for v in p:
            self.assertTrue(math.isfinite(v), f"{label}: non-finite {p}")
            self.assertGreaterEqual(v, 0.0, f"{label}: negative {p}")
            self.assertLessEqual(v, 1.0, f"{label}: >1 {p}")
        self.assertAlmostEqual(sum(p), 1.0, places=6, msg=f"{label}: sum != 1 ({p})")

    def run_direct(self, mode):
        res = run_cmd([str(self.direct_bin), mode], cwd=self.work)
        self.assertEqual(res.returncode, 0, f"mode={mode} failed:\n{res.stderr}")
        return parse_direct_output(res.stdout)

    # --- Permissions & score.sh ---

    def test_score_sh_executable_and_runs_from_temp_dir(self):
        score_sh = REPO / "score.sh"
        self.assertTrue(os.access(score_sh, os.X_OK), "score.sh must be executable")
        with tempfile.TemporaryDirectory(prefix="tiny_pl_score_") as td:
            tpath = Path(td)
            matches = tpath / "sample.txt"
            matches.write_text(
                "1415 2015-05-01 Arsenal Chelsea 2 1 H\n"
                "1516 2015-08-08 Arsenal Chelsea 1 1 D\n"
                "2425 2024-08-17 Chelsea Arsenal 0 2 A\n",
                encoding="utf-8",
            )
            res = run_cmd([str(score_sh), str(REPO / "predictor.c"), str(matches)], cwd=tpath)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("train n=1", res.stdout)
            self.assertIn("val n=1", res.stdout)
            self.assertIn(f"bytes={(REPO / 'predictor.c').stat().st_size}", res.stdout)

            res_v01 = run_cmd([str(score_sh), str(REPO / "versions/v01.c"), str(matches)], cwd=tpath)
            self.assertEqual(res_v01.returncode, 0, res_v01.stderr)
            self.assertIn("bytes=1090", res_v01.stdout)

            res_bad = run_cmd([str(score_sh), str(REPO / "predictor.c"), str(tpath / "missing.txt")], cwd=tpath)
            self.assertNotEqual(res_bad.returncode, 0)

    # --- Direct predictor.c edge cases & boundaries ---

    def test_empty_and_invalid_histories(self):
        out = self.run_direct("empty")
        for key in ("n0", "nneg", "null_h", "all_invalid"):
            self.assertValidProbs(out[key], key)
            for v in out[key]:
                self.assertAlmostEqual(v, 1.0 / 3.0, places=6, msg=key)

    def test_zero_goal_histories_are_finite_and_sensible(self):
        out = self.run_direct("zero_goals")
        for k, p in out.items():
            self.assertValidProbs(p, k)
        p_ab = out["1-0_AB"]
        self.assertGreater(p_ab[0], p_ab[2])
        self.assertGreater(p_ab[2], 0.05)
        p_ba = out["1-0_BA"]
        self.assertGreater(p_ba[2], p_ba[0])
        self.assertAlmostEqual(p_ab[0], p_ba[2], places=6)
        p00 = out["0-0_1"]
        self.assertAlmostEqual(p00[0], p00[2], places=6)
        self.assertGreater(p00[1], p00[0])
        self.assertLess(p00[1], 0.85)
        p00_10 = out["0-0_10"]
        self.assertAlmostEqual(p00_10[0], p00_10[2], places=6)
        self.assertGreater(p00_10[1], p00[1])
        self.assertLess(p00_10[1], 0.99)

    def test_extreme_scoring_rates_and_skellam_branch(self):
        out = self.run_direct("extreme_rates")
        for k, p in out.items():
            self.assertValidProbs(p, k)
        self.assertGreater(out["mismatch_12_0"][0], 0.999)
        self.assertGreater(out["mismatch_rev"][2], out["mismatch_rev"][0])
        self.assertGreater(out["mismatch_rev"][2], 0.45)
        self.assertGreater(out["mismatch_bal_home"][0], 0.999)
        self.assertGreater(out["mismatch_bal_away"][2], 0.999)
        self.assertGreater(out["high_15_8"][0], 0.85)
        self.assertGreater(out["huge_500_1"][0], 0.999)
        self.assertGreater(out["huge_1000_990"][0], out["huge_1000_990"][2])
        self.assertGreater(out["huge_1000_990"][2], 0.25)
        self.assertLess(out["huge_1000_990"][1], 0.05)

    def test_unsorted_and_malformed_dates_direct_api(self):
        out = self.run_direct("dates_and_nulls")
        for k, p in out.items():
            self.assertValidProbs(p, k)

    def test_9999_match_limit_and_prefilter_truncation(self):
        out = self.run_direct("match_limit")
        for k, p in out.items():
            self.assertValidProbs(p, k)
        for k in range(3):
            self.assertAlmostEqual(out["n10050"][k], out["tail9999"][k], places=12)
        self.assertGreater(out["n10050"][2], out["n10050"][0])
        for v in out["prefilter_trunc"]:
            self.assertAlmostEqual(v, 1.0 / 3.0, places=6)

    def test_256_team_limit_and_capped_td_alignment(self):
        out = self.run_direct("team_limit")
        for k, p in out.items():
            self.assertValidProbs(p, k)
        # Excluded oldest match's 2099-01-01 date must not poison td for kept matches
        self.assertGreater(out["t270_newest"][0], 0.70)
        for k in range(3):
            self.assertAlmostEqual(out["t270_dropped_oldest"][k], out["t270_unseen"][k], places=12)
        # Slot 255 preserved for FinalTeam vs Shared instead of being burned by skipped OrphanA/B
        self.assertGreater(out["t255_slot_kept"][0], 0.70)

    # --- harness.c CLI, validation, aliasing, read error, renormalization ---

    def test_harness_cli_and_predict_mode(self):
        res = run_cmd([str(self.harness_bin)], cwd=self.work)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Usage:", res.stderr)

        with tempfile.TemporaryDirectory(prefix="tiny_pl_cli_") as td:
            tpath = Path(td)
            f = tpath / "two_teams.txt"
            f.write_text(
                "1415 2025-08-01 Man_City Arsenal 2 1 H\n"
                "1415 2025-08-08 Arsenal Man_City 1 1 D\n"
                "1415 2025-08-15 Man_City Arsenal 0 2 A\n"
                "1516 2025-08-22 Man_City Arsenal 1 0 H\n",
                encoding="utf-8",
            )
            r_pred = run_cmd([str(self.harness_bin), str(f), "--predict", "Man City", "Arsenal"], cwd=tpath)
            self.assertEqual(r_pred.returncode, 0, r_pred.stderr)
            self.assertIn("Man_City vs Arsenal:", r_pred.stdout)
            nums = [float(x) for x in re.findall(r"[HDA]=([0-9.]+)", r_pred.stdout)]
            self.assertEqual(len(nums), 3)
            self.assertAlmostEqual(sum(nums), 1.0, places=4)

            r_unseen = run_cmd([str(self.harness_bin), str(f), "--predict", "Foo_FC", "Bar_FC"], cwd=tpath)
            self.assertEqual(r_unseen.returncode, 0, r_unseen.stderr)
            self.assertIn("not found in active history window", r_unseen.stderr)
            nums_u = [float(x) for x in re.findall(r"[HDA]=([0-9.]+)", r_unseen.stdout)]
            self.assertAlmostEqual(sum(nums_u), 1.0, places=4)

            r_bad = run_cmd([str(self.harness_bin), str(f), "--predict", "Arsenal"], cwd=tpath)
            self.assertNotEqual(r_bad.returncode, 0)

            # Team appearing only before the trailing 9,999 entries triggers active-window warning
            long_f = tpath / "long_history.txt"
            with long_f.open("w", encoding="utf-8") as fh:
                fh.write("1415 2015-05-01 Early_FC Arsenal 3 0 H\n")
                for _ in range(10004):
                    fh.write("1516 2015-08-08 Arsenal Chelsea 2 1 H\n")
            r_old = run_cmd([str(self.harness_strict), str(long_f), "--predict", "Early_FC", "Arsenal"], cwd=tpath)
            self.assertEqual(r_old.returncode, 0, r_old.stderr)
            self.assertIn("'Early_FC' not found in active history window", r_old.stderr)

    def test_harness_preds_out_aliasing_guards(self):
        with tempfile.TemporaryDirectory(prefix="tiny_pl_alias_") as td:
            tpath = Path(td)
            inp = tpath / "matches.txt"
            original = (
                "1415 2015-05-01 Arsenal Chelsea 2 1 H\n"
                "1516 2015-08-08 Arsenal Chelsea 1 1 D\n"
            )
            inp.write_text(original, encoding="utf-8")

            sym = tpath / "sym_matches.txt"
            sym.symlink_to(inp)
            sym2 = tpath / "sym2_matches.txt"
            sym2.symlink_to(inp)
            hard = tpath / "hard_matches.txt"
            os.link(inp, hard)

            cases = [
                (str(inp), str(inp)),
                (str(inp), "./matches.txt"),
                (str(inp), str(sym)),
                (str(inp), str(hard)),
                (str(sym), str(inp)),
                (str(sym), str(sym2)),
            ]
            for in_arg, out_arg in cases:
                res = run_cmd([str(self.harness_bin), in_arg, out_arg], cwd=tpath)
                self.assertNotEqual(res.returncode, 0, f"alias not blocked: {in_arg} -> {out_arg}")
                self.assertIn("same file", res.stderr)
                self.assertEqual(inp.read_text(encoding="utf-8"), original, "input file was modified!")

            out_file = tpath / "out.txt"
            out_file.write_text("stale content " * 50 + "\n", encoding="utf-8")
            res_ok = run_cmd([str(self.harness_bin), str(inp), str(out_file)], cwd=tpath)
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            out_lines = out_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(out_lines), 1)
            self.assertNotIn("stale content", out_lines[0])

            if Path("/dev/null").exists():
                res_null = run_cmd([str(self.harness_bin), str(inp), "/dev/null"], cwd=tpath)
                self.assertEqual(res_null.returncode, 0, res_null.stderr)

            res_nw = run_cmd([str(self.harness_bin), str(inp), str(tpath / "no_dir" / "p.txt")], cwd=tpath)
            self.assertNotEqual(res_nw.returncode, 0)

    def test_harness_read_error_on_directory(self):
        with tempfile.TemporaryDirectory(prefix="tiny_pl_dir_") as td:
            res = run_cmd([str(self.harness_bin), td], cwd=self.work)
            self.assertNotEqual(res.returncode, 0, "passing a directory must fail with read error")

    def test_harness_validation_season_date_order_and_score(self):
        invalid_cases = [
            ("bad_season_alpha", "abcd 2025-08-01 A B 1 0 H\n"),
            ("bad_season_nonconsec", "1517 2025-08-01 A B 1 0 H\n"),
            ("bad_season_short", "15 2025-08-01 A B 1 0 H\n"),
            ("bad_date_month13", "2526 2025-13-01 A B 1 0 H\n"),
            ("bad_date_nonleap", "2526 2025-02-29 A B 1 0 H\n"),
            ("bad_date_slash", "2526 2025/08/01 A B 1 0 H\n"),
            ("bad_date_short", "2526 2025-8-1 A B 1 0 H\n"),
            ("bad_order", "1415 2025-08-15 A B 1 0 H\n1516 2025-08-10 A B 1 0 H\n"),
            ("bad_ftr_mismatch", "1516 2025-08-10 A B 2 1 A\n"),
            ("bad_ftr_char", "1516 2025-08-10 A B 2 1 X\n"),
            ("bad_neg_goals", "1516 2025-08-10 A B -1 0 A\n"),
            ("bad_extra_col", "1516 2025-08-10 A B 2 1 H extra\n"),
            ("bad_missing_col", "1516 2025-08-10 A B 2 1\n"),
            ("bad_long_line", "1516 2025-08-10 " + "A" * 600 + " B 2 1 H\n"),
        ]
        with tempfile.TemporaryDirectory(prefix="tiny_pl_val_") as td:
            tpath = Path(td)
            for name, content in invalid_cases:
                p = tpath / f"{name}.txt"
                p.write_text(content, encoding="utf-8")
                res = run_cmd([str(self.harness_bin), str(p)], cwd=tpath)
                self.assertNotEqual(res.returncode, 0, f"{name} should be rejected")

            ok = tpath / "valid_edges.txt"
            ok.write_text(
                "9900 2000-02-29 A B 1 1 D\n"
                "2324 2024-02-29 A B 2 0 H\n"
                "2425 2024-08-17 A B 1 0 H\n"
                "2425 2024-08-17 B A 0 2 A\n",
                encoding="utf-8",
            )
            env = dict(os.environ, CAL="1")
            res_ok = run_cmd([str(self.harness_bin), str(ok)], cwd=tpath, env=env)
            self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
            self.assertIn("val n=2", res_ok.stdout)
            self.assertIn("mean pred", res_ok.stdout)

    def test_harness_renormalizes_after_clipping_and_handles_over_6000_rows(self):
        with tempfile.TemporaryDirectory(prefix="tiny_pl_renorm_") as td:
            tpath = Path(td)

            # Direct renormalization check via stub predictor crossing %.5f midpoint
            stub_src = tpath / "clip_stub.c"
            stub_src.write_text(CLIP_STUB_C, encoding="utf-8")
            stub_bin = tpath / "harness_clip_stub"
            c_res = compile_c(stub_bin, [REPO / "harness.c", stub_src], tpath, asan=self.asan_enabled)
            self.assertEqual(c_res.returncode, 0, c_res.stderr)

            one_match = tpath / "one.txt"
            one_match.write_text(
                "1415 2025-05-01 A B 1 1 D\n"
                "1516 2025-08-08 A B 2 0 H\n",
                encoding="utf-8",
            )
            stub_preds = tpath / "stub_preds.txt"
            r_stub = run_cmd([str(stub_bin), str(one_match), str(stub_preds)], cwd=tpath)
            self.assertEqual(r_stub.returncode, 0, r_stub.stderr)
            stub_row = stub_preds.read_text(encoding="utf-8").strip().split()
            self.assertEqual(stub_row[5], "0.99999", f"expected renormalized 0.99999, got {stub_row}")

            # End-to-end extreme mismatch on real predictor.c
            mm = tpath / "mismatch.txt"
            lines = []
            for day in range(1, 11):
                lines.append(f"1415 2025-05-{day:02d} Giant Minnow 12 0 H\n")
                lines.append(f"1415 2025-05-{day:02d} Avg1 Avg2 1 1 D\n")
            lines.append("1516 2025-08-08 Giant Minnow 5 0 H\n")
            mm.write_text("".join(lines), encoding="utf-8")
            preds = tpath / "preds.txt"
            res = run_cmd([str(self.harness_bin), str(mm), str(preds)], cwd=tpath)
            self.assertEqual(res.returncode, 0, res.stderr)
            row = preds.read_text(encoding="utf-8").strip().split()
            self.assertGreater(float(row[5]), 0.999)

            # Dynamic loading above previous 6,000-row cap
            big = tpath / "over6000.txt"
            with big.open("w", encoding="utf-8") as f:
                f.write("1415 2015-05-01 A B 1 1 D\n")
                for _ in range(6050):
                    f.write("1516 2015-08-08 A B 2 1 H\n")
            res_big = run_cmd([str(self.harness_strict), str(big)], cwd=tpath)
            self.assertEqual(res_big.returncode, 0, res_big.stderr)
            self.assertIn("train n=6050", res_big.stdout)

    # --- prepare.py tests ---

    def test_prepare_py_valid_and_malformed_inputs(self):
        with tempfile.TemporaryDirectory(prefix="tiny_pl_prep_") as td:
            tpath = Path(td)
            data_dir = tpath / "csvs"
            data_dir.mkdir()

            for i in range(13):
                yr = 14 + i
                season = f"{yr:02d}{yr+1:02d}"
                p = data_dir / f"E0_{season}.csv"
                if i == 0:
                    p.write_text(
                        "\ufeffDate,HomeTeam,AwayTeam,FTHG,FTAG,FTR,Referee\n"
                        f"1/8/20{yr:02d}, Man City , Arsenal , 2 , 1 , H , Ref\n"
                        f"09/08/{yr:02d},Arsenal,Man City,,, ,Ref\n"
                        ",,,,,,\n",
                        encoding="utf-8",
                    )
                elif i == 1:
                    raw = (
                        "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR,Referee\n"
                        f"10/08/20{yr:02d},Arsenal,Man City,1,1,D,Jos\xe9\n"
                    ).encode("cp1252")
                    p.write_bytes(raw)
                else:
                    p.write_text(
                        "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"
                        f"10/08/20{yr:02d},Arsenal,Man City,2,0,H\n",
                        encoding="utf-8",
                    )

            out_dir = tpath / "run_ok"
            out_dir.mkdir()
            res = run_cmd([sys.executable, str(REPO / "prepare.py"), str(data_dir)], cwd=out_dir)
            self.assertEqual(res.returncode, 0, res.stderr)
            dev_lines = (out_dir / "dev.txt").read_text(encoding="utf-8").splitlines()
            all_lines = (out_dir / "all.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(dev_lines), 11)
            self.assertEqual(len(all_lines), 13)
            self.assertEqual(dev_lines[0], "1415 2014-08-01 Man_City Arsenal 2 1 H")

            r_h = run_cmd([str(self.harness_bin), str(out_dir / "all.txt")], cwd=out_dir)
            self.assertEqual(r_h.returncode, 0, r_h.stderr)
            self.assertIn("train n=9", r_h.stdout)
            self.assertIn("val n=1", r_h.stdout)
            self.assertIn("test n=2", r_h.stdout)

            for bad_label, bad_csv in [
                ("empty_file", ""),
                ("html_error", "<html><body>404 Not Found</body></html>\n"),
                ("missing_ftr_header", "Date,HomeTeam,AwayTeam,FTHG,FTAG\n10/08/2026,A,B,2,1\n"),
                ("missing_home_header", "Date,AwayTeam,FTHG,FTAG,FTR\n10/08/2026,B,2,1,H\n"),
                ("partial_missing_ftr", "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n10/08/2026,A,B,2,1,\n"),
                ("ftr_disagrees", "Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n10/08/2026,A,B,2,1,A\n"),
            ]:
                bad_dir = tpath / f"bad_{bad_label}"
                bad_dir.mkdir()
                for f in data_dir.iterdir():
                    (bad_dir / f.name).write_bytes(f.read_bytes())
                (bad_dir / "E0_2627.csv").write_text(bad_csv, encoding="utf-8")
                run_d = tpath / f"run_{bad_label}"
                run_d.mkdir()
                r_bad = run_cmd([sys.executable, str(REPO / "prepare.py"), str(bad_dir)], cwd=run_d)
                self.assertNotEqual(r_bad.returncode, 0, f"prepare.py should reject {bad_label}")

    # --- Optional full-dataset benchmark reproduction ---

    def test_optional_full_dataset_benchmarks(self):
        data_env = os.environ.get("TINY_PL_DATA_DIR")
        if not data_env:
            self.skipTest("Set TINY_PL_DATA_DIR to run full-dataset benchmark checks")
        data_dir = Path(data_env)
        expected = json.loads((REPO / "results.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory(prefix="tiny_pl_bench_") as td:
            tpath = Path(td)
            res = run_cmd([sys.executable, str(REPO / "prepare.py"), str(data_dir)], cwd=tpath)
            self.assertEqual(res.returncode, 0, res.stderr)

            all_lines = (tpath / "all.txt").read_text(encoding="utf-8").splitlines()
            dec27 = tpath / "all_dec27.txt"
            dec27.write_text(
                "\n".join(l for l in all_lines if l.split()[1] <= "2026-12-27") + "\n",
                encoding="utf-8",
            )
            preds = tpath / "preds.txt"
            r_h = run_cmd([str(self.harness_strict), str(dec27), str(preds)], cwd=tpath)
            self.assertEqual(r_h.returncode, 0, r_h.stderr)

            rows = [line.split() for line in preds.read_text(encoding="utf-8").splitlines()]
            splits = {
                "val_2425": [r for r in rows if r[0] == "2425"],
                "test_2526": [r for r in rows if r[0] == "2526"],
                "test_2627": [r for r in rows if r[0] == "2627"],
                "test_all": [r for r in rows if r[0] >= "2526"],
            }
            for name, subset in splits.items():
                pairs = [([float(r[5]), float(r[6]), float(r[7])], {"H": 0, "D": 1, "A": 2}[r[4]]) for r in subset]
                n, ll, br, acc = score_prob_rows(pairs)
                self.assertEqual(n, expected[name]["n"], name)
                self.assertAlmostEqual(ll, expected[name]["logloss"], places=4, msg=name)
                self.assertAlmostEqual(br, expected[name]["brier"], places=4, msg=name)
                self.assertAlmostEqual(acc, expected[name]["accuracy"], places=4, msg=name)

            # Verify closing odds (val_2425 and 550-match test) and 1415..2324 base rates
            by_season = {}
            for i in range(13):
                s = f"{14+i:02d}{15+i:02d}"
                s_rows = []
                with (data_dir / f"E0_{s}.csv").open(encoding="utf-8-sig") as f:
                    for r in csv.DictReader(f):
                        if not r.get("HomeTeam") or not r.get("FTHG") or not r.get("FTAG"):
                            continue
                        dt = r["Date"].strip()
                        fmt = "%d/%m/%Y" if len(dt.split("/")[-1]) == 4 else "%d/%m/%y"
                        iso = datetime.datetime.strptime(dt, fmt).date().isoformat()
                        if s == "2627" and iso > "2026-12-27":
                            continue
                        s_rows.append((r, {"H": 0, "D": 1, "A": 2}[r["FTR"].strip()]))
                by_season[s] = s_rows

            def closing_pairs(seasons):
                out = []
                for s in seasons:
                    for r, y in by_season[s]:
                        inv = [1.0 / float(r[c]) for c in ("AvgCH", "AvgCD", "AvgCA")]
                        tot = sum(inv)
                        out.append(([v / tot for v in inv], y))
                return out

            vn, vll, _, _ = score_prob_rows(closing_pairs(["2425"]))
            self.assertEqual(vn, 380)
            self.assertAlmostEqual(vll, 0.9667, places=4)

            tn, tll, tbr, tacc = score_prob_rows(closing_pairs(["2526", "2627"]))
            self.assertEqual(tn, 550)
            self.assertAlmostEqual(tll, 1.0177, places=4)
            self.assertAlmostEqual(tbr, 0.6114, places=4)
            self.assertAlmostEqual(tacc, 0.4909, places=4)

            cnt = [0, 0, 0]
            for i in range(10):
                for _, y in by_season[f"{14+i:02d}{15+i:02d}"]:
                    cnt[y] += 1
            base_p = [c / sum(cnt) for c in cnt]
            test_ys = [y for s in ("2526", "2627") for _, y in by_season[s]]
            bn, bll, bbr, bacc = score_prob_rows([(base_p, y) for y in test_ys])
            self.assertEqual(bn, 550)
            self.assertAlmostEqual(bll, 1.0860, places=4)
            self.assertAlmostEqual(bbr, 0.6571, places=4)
            self.assertAlmostEqual(bacc, 0.4255, places=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
