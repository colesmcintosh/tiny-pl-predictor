# tiny-pl-predictor

A 2,208-byte C program that predicts Premier League matches from past scores alone (no betting odds). It estimates each team's attack and defense with a time-decayed (150-day half-life), one-pass opponent-adjusted Poisson model, then applies a Dixon-Coles low-score correction (`rho = -0.13`) to `0-0`, `1-0`, `0-1`, and `1-1` outcomes.

`predict(h, n, home, away, p)` in [`predictor.c`](predictor.c) takes earlier matches in chronological order and writes normalized home win, draw, and away win probabilities. Earlier iterations (including the 1,430-byte `v09.c` that established the model) are in [`versions/`](versions/LOG.md).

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

Because `E0_2627.csv` grows as the 2026-27 season progresses, filter `all.txt` by date to reproduce the exact 550-match test snapshot below:

```sh
awk '$2 <= "2026-12-27"' all.txt > all_dec27.txt
./harness all_dec27.txt
```

### Predict a single matchup

```sh
./harness all.txt --predict Arsenal Liverpool
./harness all.txt --predict "Man City" Chelsea
```

Prepared files use underscores for spaces (`Man_City`, `Nott'm_Forest`); `--predict` accepts either spaces or underscores. Teams absent from the active history window fall back to league-average attack and defense (with a note on `stderr`).

### Score other versions and run tests

- `./score.sh versions/v01.c dev.txt` compiles and scores any predictor file and prints its size in bytes.
- `python3 tests/test_predictor.py` runs the standalone regression test suite in fresh temporary directories (no network or CSV download required).

### Input format and limits

Prepared files have one whitespace-separated match per line (`result` is `H`, `D`, or `A`, and `season` is consecutive `YYZZ`):

```text
season YYYY-MM-DD home away home_goals away_goals result
```

- **Splits**: `2014-15` is warm-up history only; training covers `2015-16` through `2023-24` (3,420 matches), and validation is `2024-25` (380 matches).
- **Fixed predictor limits**: `predictor.c` does not use unbounded history. Each `predict()` call truncates `h` to **at most the trailing 9,999 supplied entries** (before filtering invalid entries such as negative scores or `NULL` pointers) and tracks **at most 256 distinct teams** scanned backwards from that tail (skipping matches that would exceed 256 teams).
- **Fallbacks**: Empty/all-invalid histories return uniform `[1/3, 1/3, 1/3]`; zero-goal histories fall back to a 1-goal league scale prior; extreme expected-goal rates clamp Dixon-Coles `rho` to `-1 / max(x_h, x_a)` and expand the Poisson grid (using a continuity-corrected normal/Skellam approximation above 100 expected goals).
- **Harness validation**: `harness.c` enforces valid `YYZZ` seasons, calendar `YYYY-MM-DD` dates, non-decreasing date order, score/`result` agreement, and refuses to overwrite the input file if `preds_out` aliases it.

## Results and benchmarks

Evaluated on 550 held-out matches from 2025-26 (380 matches) and 2026-27 through Dec 27, 2026 (170 matches). Lower is better for log loss and Brier score; higher is better for accuracy. Bookmaker odds are only used as a benchmark.

| Predictor | Log loss | Brier | Accuracy |
|---|---:|---:|---:|
| Bookmaker avg closing odds | 1.0177 | 0.6114 | 49.1% |
| Tiny C program | 1.0298 | 0.6174 | 46.9% |
| Elo | 1.0488 | 0.6336 | 48.0% |
| Jev 1.16 decision model (OpenRouter) | 1.0595 | 0.6405 | 45.8% |
| Base rates | 1.0860 | 0.6571 | 42.5% |

Per-split scores (`val_2425`, `test_2526`, `test_2627`, `test_all`) are in [`results.json`](results.json).

### Benchmark details

- **Metrics**: Multi-class log loss ($-\frac{1}{N}\sum \ln p_{i,y_i}$, clipped at $10^{-6}$ and renormalized in `harness.c`), multi-class Brier score ($\frac{1}{N}\sum \sum_k (p_{i,k} - \mathbf{1}[y_i = k])^2 \in [0, 2]$), and argmax accuracy. Uniform 3-way guessing scores `1.0986` log loss and `0.6667` Brier.
- **Evaluation protocol**: Model and hyperparameters were chosen on `dev.txt` (`1516..2324` train, `2425` validation); the 550-match test split was scored once after freezing the model. For each match `i`, `harness.c` passes `hist[0..i-1]` in date-sorted file order (preserving CSV order within the same day).
- **Baselines**:
  - **Bookmaker avg closing odds**: Reproducible from the downloaded CSVs using market-average closing decimal odds (`AvgCH`, `AvgCD`, `AvgCA`), converted via $1/\text{odds}$ and normalized across `H`/`D`/`A` to remove the overround.
  - **Base rates**: Constant historical `H`/`D`/`A` frequencies from `2014-15` through `2023-24` (`44.9% / 23.3% / 31.7%`, scoring `1.0860` log loss, `0.6571` Brier, `42.5%` accuracy on the 550 test matches).
  - **Elo** and **Jev 1.16 decision model (OpenRouter)**: External reference baselines evaluated on the same 550-match split (not implemented in this repo; for in-repo Elo models, [`versions/v01.c`](versions/v01.c) and [`versions/v02.c`](versions/v02.c) score `1.0381` and `1.0415` log loss on the same 550 matches).
- **Validation vs. test**: Observed log loss was lower on validation (`2024-25`, `n=380`: C model `0.9732`, closing odds `0.9667`) than on the test split (`n=550`: C model `1.0298`, closing odds `1.0177`), so comparing against closing odds on the same window is more informative than comparing raw scores across seasons.
