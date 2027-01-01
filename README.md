# tiny-pl-predictor

A 2,176-byte C program that predicts Premier League matches from past scores alone—no betting odds, player stats, or xG. It estimates each team's attack and defense with a time-decayed (150-day half-life), one-pass opponent-adjusted Poisson model, then applies a Dixon-Coles low-score correction (`rho = -0.13`) for draws.

`predict(h, n, home, away, p)` in [`predictor.c`](predictor.c) takes earlier matches in chronological order and writes normalized home win, draw, and away win probabilities. Earlier iterations (including the unguarded 1,430-byte `v09.c` that established the final model) are in [`versions/`](versions/LOG.md).

## Build and run

Needs `gcc` (or `cc`) and Python 3. Download the Premier League (E0) CSVs from [football-data.co.uk](https://www.football-data.co.uk/englandm.php) for each season from 2014-15 through 2026-27 (`https://www.football-data.co.uk/mmz4281/<season>/E0.csv`, where `<season>` is `1415`, `1516`, etc.). The data isn't included here.

```sh
mkdir -p data
for s in 1415 1516 1617 1718 1819 1920 2021 2122 2223 2324 2425 2526 2627; do
  curl -fsSL "https://www.football-data.co.uk/mmz4281/$s/E0.csv" -o "data/E0_$s.csv"
done
python3 prepare.py

gcc -O2 -Wall -o harness harness.c predictor.c -lm
./harness dev.txt          # train (2015-16..2023-24) and validation (2024-25)
./harness all.txt          # also scores all available 2025-26 and 2026-27 matches
CAL=1 ./harness dev.txt    # include validation calibration bins
```

Because `E0_2627.csv` grows as the 2026-27 season progresses, filter `all.txt` by date to reproduce the exact 550-match test snapshot reported below:

```sh
awk '$2 <= "2026-12-27"' all.txt > all_dec27.txt
./harness all_dec27.txt
```

### Predict a single matchup

```sh
./harness all.txt --predict Arsenal Liverpool
./harness all.txt --predict "Man City" Chelsea
```

Team names in the prepared files use underscores for spaces (`Man_City`, `Nott'm_Forest`); `--predict` accepts either spaces or underscores. Teams not seen in history fall back to league-average attack and defense (with a note on `stderr`).

### Score other versions and run tests

- `./score.sh versions/v01.c dev.txt` compiles and scores any predictor file and reports its size in bytes.
- `python3 tests/test_predictor.py` runs the standalone regression test suite in fresh temporary directories (no network or CSV download required).

### Input format and limits

The prepared match files contain one whitespace-separated match per line:

```text
season YYYY-MM-DD home away home_goals away_goals result
```

where `result` is `H`, `D`, or `A`. `2014-15` is used as warm-up history only; training covers `2015-16` through `2023-24` (3,420 matches), and validation is `2024-25` (380 matches).

`predictor.c` uses fixed-size arrays rather than unbounded history: each `predict()` call truncates `h` to **at most the trailing 9,999 supplied entries** (before filtering out invalid entries such as negative scores or `NULL` pointers) and tracks **at most 256 distinct teams** (scanned backwards from the end of that 9,999-entry window; matches involving teams beyond the 256-team cap are skipped). `harness.c` validates consecutive `YYZZ` seasons, valid calendar `YYYY-MM-DD` dates, non-decreasing date order, score/`result` consistency, and refuses to overwrite the input file if `preds_out` aliases it (including via symlinks or hardlinks). Empty histories fall back to uniform probabilities, zero-goal histories fall back to a 1-goal league scale prior, Dixon-Coles `rho` is clamped to `-1 / max(x_h, x_a)` at extreme expected-goal rates, and high expected-goal matchups expand the Poisson grid (switching to a continuity-corrected normal/Skellam approximation above 100 expected goals).

## Results and benchmarks

Evaluated on 550 held-out matches from 2025-26 (380 matches) and 2026-27 through Dec 27, 2026 (170 matches). Lower is better for log loss and Brier score; higher is better for accuracy. Bookmaker odds are only used as a benchmark.

| Predictor | Log loss | Brier | Accuracy |
|---|---:|---:|---:|
| Bookmaker avg closing odds | 1.0177 | 0.6114 | 49.1% |
| Tiny C program | 1.0298 | 0.6174 | 46.9% |
| Elo | 1.0488 | 0.6336 | 48.0% |
| Jev 1.16 decision model (OpenRouter) | 1.0595 | 0.6405 | 45.8% |
| Base rates | 1.0860 | 0.6571 | 42.5% |

Using only past scores, the C model closes roughly **82% of the log-loss gap** (and **87% of the Brier gap**) between constant base rates and market-average closing odds. More per-split detail (`val_2425`, `test_2526`, `test_2627`, `test_all`) is in [`results.json`](results.json).

### How the benchmarks work

- **Metrics**:
  - **Log loss** (multi-class cross-entropy): $-\frac{1}{N}\sum_{i=1}^N \ln p_{i,y_i}$, with probabilities clipped at $10^{-6}$ in `harness.c`. Uniform 3-way guessing (`1/3, 1/3, 1/3`) scores $\ln 3 \approx 1.0986$.
  - **Brier score** (multi-class): $\frac{1}{N}\sum_{i=1}^N \sum_{k \in \{H,D,A\}} (p_{i,k} - \mathbf{1}[y_i = k])^2$, ranging from $0$ to $2$. Uniform 3-way guessing scores $2/3 \approx 0.6667$.
  - **Accuracy**: share of matches where the highest-probability outcome (`H`, `D`, or `A`) matches the actual result.
- **Evaluation protocol**: Model design and hyperparameters were tuned strictly on `dev.txt` (train `1516..2324`, validation `2425`); the 550-match test split (`2526` + `2627` through Dec 27, 2026) was evaluated once after freezing the model. For each match `i`, `harness.c` passes all earlier rows in file order (`hist[0..i-1]`), which are sorted by date (and CSV order within the same matchday).
- **Baselines**:
  - **Bookmaker avg closing odds**: Directly reproducible from the downloaded `football-data.co.uk` CSVs using the market-average closing decimal odds (`AvgCH`, `AvgCD`, `AvgCA`), converted to implied probabilities $1/\text{odds}$ and normalized across `H`/`D`/`A` to remove the overround (vig). This reflects market consensus incorporating injuries, lineups, transfers, and live news that a scores-only model does not observe.
  - **Base rates**: Constant historical `H`/`D`/`A` frequencies from the development window (~44.6% / 23.4% / 32.0%), which always pick a home win for accuracy.
  - **Elo** and **Jev 1.16 decision model (OpenRouter)**: External reference baselines evaluated on the same 550 held-out matches (not implemented in this repo; for in-repo Elo baselines, [`versions/v01.c`](versions/v01.c) and [`versions/v02.c`](versions/v02.c) score `1.0381` and `1.0415` log loss on the same 550 matches).
- **Why validation looks easier than test**: Validation (`2024-25`, log loss `0.9732`) had more predictable favorites than `2025-26` / `2026-27` (where even closing bookmaker odds sit at `1.0177`), which is why comparing against closing odds on the same test window is more informative than comparing raw log loss across seasons.
