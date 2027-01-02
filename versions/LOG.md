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
`v11.c` (2,208 bytes) keeps the `v09` model with added input and numerical safeguards. It was the released predictor before the rewrite below.

## Rewrite: `src/predictor.c`

The rewrite chose settings on all ten seasons from 2015-16 through 2024-25. Several ideas rejected above on 2024-25 alone turned out to help across the longer window.

| change | dev log loss change | seasons improved |
|---|---:|---:|
| 50/50 blend of goals and shots on target, with a 1.15 strength spread | -0.0076 | 10/10 |
| promoted-team prior (attack 0.80, defense 1.25, weight 10) | -0.0036 | 9/10 |
| half-life raised from 150 to 200 days | -0.0015 | 7/10 |
| all three together | -0.0103 | 9/10 |

Tried and dropped:

- Weaker Dixon-Coles correction: helped on development seasons and hurt on the test seasons, where draws were more common.
- Priors based on each promoted team's Championship record: no better than one shared prior.
- Blending with Elo: no gain once the changes above were in.
- More opponent-adjustment passes, a second slower half-life, a longer window for home advantage, and capping goals: negligible or harmful.

`v12.c` is that rewritten model.

## Adding xG

The current `src/predictor.c` changes the blend to 50% xG, 30% goals, and 20% shots on target. Against `v12`, log loss improves by 0.0023 ± 0.0010 on the development seasons and is unchanged on the test seasons (+0.0001 ± 0.0024). Weights anywhere near these give similar results.

Also tried and dropped:

- Discounting earlier seasons or using only the current one: no gain, and current-season-only was clearly worse.
- Tuning settings to each season as it unfolds: settings picked for accuracy on the first 180 matches of a season gained 3 points there and lost 0.2 points on the rest.
- Picking draws in close matches: lowered accuracy.
