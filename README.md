# tiny-pl-predictor

A small C program that predicts Premier League matches from past scores and shots on target. It uses no betting odds. For each match it gives the probability of a home win, a draw, and an away win.

## Quick start

You need a C compiler, `make`, and Python 3.8 or later.

```sh
make data       # download results from football-data.co.uk into data/
make            # build build/harness
make eval       # compare the model with baselines, season by season
make test       # run the test suite (no data needed)
```

Run `make data` again whenever you want the latest results.

### Predict a match

```sh
build/harness data/matches.txt --predict Arsenal Liverpool
build/harness data/matches.txt --predict "Man City" Chelsea 2027-01-10
```

The optional date tells the model which season the match belongs to. Pass it when predicting the opening round of a new season. Without it, the model assumes the season of the latest match in the file.

## How it works

The model lives in [`src/predictor.c`](src/predictor.c), with every setting named at the top of the file.

1. **Measure output.** Each team's output in a match is an even blend of goals scored and shots on target, with each shot on target counted as 0.32 goals. Matches without shot data use goals alone.
2. **Weight by recency.** A match's weight halves every 200 days.
3. **Rate attack and defense.** Each team gets two ratings, where 1.0 is league average. Attack measures output created. Defense measures output conceded, adjusted for the strength of the opponents' attacks, so lower is better.
4. **Apply a prior.** Established teams are pulled slightly toward average. Newly promoted teams, meaning those that didn't play in the previous season, start 20% below average in attack and 25% worse in defense, with a prior worth 10 matches.
5. **Estimate expected goals.** Multiply the league average for home or away teams by one team's attack and the other's defense. The gap between the two teams is then widened by a factor of 1.15 to offset the smoothing from the shot blend.
6. **Turn goals into outcomes.** A Poisson model gives the probability of every scoreline. A Dixon-Coles correction (`rho = -0.13`) makes 0-0 and 1-1 more likely, and the scorelines are summed into home win, draw, and away win.

The C interface in [`src/predictor.h`](src/predictor.h) separates fitting from prediction, so one fit can serve many matches:

```c
Model *model = model_fit(history, n, "2027-01-10");
double probs[3];
model_predict(model, "Man_City", "Chelsea", probs);
model_free(model);
```

## Results

Each match is predicted using only matches played on earlier days. Lower is better for log loss and Brier score.

**Test set:** 550 matches from August 2025 through December 27, 2026.

| Predictor | Log loss | Brier | Accuracy |
|---|---:|---:|---:|
| Bookmaker closing odds | 1.0177 | 0.6114 | 49.1% |
| **This model** | **1.0212** | **0.6137** | **48.0%** |
| Previous model (`v11`) | 1.0299 | 0.6176 | 47.3% |
| Elo (`v02`) | 1.0415 | 0.6286 | 47.8% |
| Base rates | 1.0858 | 0.6570 | 42.5% |

**Development set:** 3,800 matches from 2015-16 through 2024-25.

| Predictor | Log loss | Brier | Accuracy |
|---|---:|---:|---:|
| Bookmaker closing odds | 0.9506 | 0.5623 | 55.5% |
| **This model** | **0.9635** | **0.5712** | **54.5%** |
| Elo (`v02`) | 0.9716 | 0.5764 | 53.9% |
| Previous model (`v11`) | 0.9738 | 0.5778 | 54.0% |
| Base rates | 1.0647 | 0.6440 | 44.5% |

Compared with the previous model, log loss improves by 0.0103 ± 0.0021 on the development set and 0.0087 ± 0.0076 on the test set (± one standard error). That closes about 45% of the gap to the bookmakers on the development set. The test set alone is too small to confirm the gain, but the model beats its predecessor in 11 of the 12 seasons.

Per-season numbers are in [`results.json`](results.json). Regenerate it with `make snapshot`, or check that it still reproduces with `make bench`.

### Evaluation details

- **Protocol:** Settings were chosen on the development set. The test set was checked afterward, and it informed one decision: keeping the Dixon-Coles correction at its old strength, because weakening it hurt on recent seasons. Treat the test numbers as slightly optimistic.
- **Metrics:** Multi-class log loss and Brier score (range 0 to 2). Uniform guessing scores 1.0986 and 0.6667.
- **Bookmakers:** Decimal odds converted to probabilities and normalized to remove the margin. Market-average closing odds are used from 2019-20 onward, and Pinnacle closing odds before that.
- **Base rates:** Fixed home, draw, and away frequencies from 2014-15 through 2024-25.
- **Previous model:** Its scores differ slightly from earlier reports (1.0299 against 1.0298 on the test set) because same-day results are no longer used.

## Project layout

```text
src/predictor.h        C interface
src/predictor.c        the model
src/harness.c          command-line backtester and predictor
scripts/prepare.py     downloads and converts data; defines the season splits
scripts/evaluate.py    compares the model with baselines
tests/                 unit and benchmark tests
versions/              archived predictors and their development log
```

To try a variant, copy `src/predictor.c`, edit it, and compare:

```sh
python3 scripts/evaluate.py --compare my_variant.c versions/v05.c
```

Archived predictors use the original scores-only interface and run through [`versions/legacy.c`](versions/legacy.c).

### Input format

`data/matches.txt` has one match per line in date order, with underscores in place of spaces in team names. The last two fields, shots on target, are optional.

```text
season date home away home_goals away_goals result [home_shots away_shots]
2627 2026-12-30 Aston_Villa Liverpool 2 5 A 7 10
```

`build/harness data/matches.txt [predictions.txt]` prints scores for each season after the first and can save every prediction.
