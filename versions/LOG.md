# C predictor versions (development used `dev.txt` only: train 2015-16..2023-24 scored, validation 2024-25)

| version | bytes | train logloss | val logloss | val brier | val acc | change |
|---|---|---|---|---|---|---|
| v01 | 1090 | 0.9711 | 1.0003 | 0.5991 | 0.5211 | plain Elo K=15, HA=60, draw = 0.28*sqrt(1-abs(2e-1)) |
| v02 | 1240 | 0.9697 | 0.9880 | 0.5907 | 0.5342 | Elo retuned: K=20, HA=40 |
| v03 | 2425 | 0.9692 | 0.9807 | 0.5857 | 0.5263 | time-decayed Poisson attack/defence from goals, half-life 180 days, prior 3 games |
| v04 | 2445 | 0.9722 | 0.9785 | 0.5846 | 0.5263 | + Dixon-Coles low-score correction rho=-0.15 (raises draw probability) |
| v05 | 3046 | 0.9732 | 0.9736 | 0.5814 | 0.5263 | opponent-adjusted attack/defence (iterative Dixon-Coles fit), HL 150d, prior 1, rho -0.13 |
| v06 | 3045 | 0.9736 | 0.9732 | 0.5814 | 0.5289 | one opponent-adjustment pass instead of 30 |
| v07 | 1564 | 0.9736 | 0.9732 | 0.5814 | 0.5289 | compacted, same model |
| v08 | 1475 | 0.9736 | 0.9732 | 0.5814 | 0.5289 | compacted further, same model |
| v09 | 1430 | 0.9736 | 0.9732 | 0.5814 | 0.5289 | approximate day count, same score; frozen model |
| v10 | 1423 | 0.9736 | 0.9732 | 0.5814 | 0.5289 | golfed a bit more, same score; not chosen (less readable) |

Ideas tried that did not beat v06 on validation: recent-form points adjustment, blending short and long half-lives,
blending Elo with the goal model, penalising returning/promoted teams, home-advantage scaling, extra draw boost,
temperature/shrinkage toward base rates, match-index decay instead of day decay, promoted-team prior > 1.

Test (550 matches, 2025-26 + 2026-27 to 2026-12-27) was evaluated once after freezing `v09`.
The root [`predictor.c`](../predictor.c) (2,176 bytes) keeps the `v09` model and adds input/numerical safeguards
(empty or zero-goal histories, Dixon-Coles `rho` clamping and dynamic Poisson/Skellam tail at extreme rates,
unsorted/short dates, and team/match capacity bounds) without changing the reported Premier League scores.
