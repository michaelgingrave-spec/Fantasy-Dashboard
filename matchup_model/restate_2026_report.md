# Production-pipeline exam: model versions on the 2026 graded lines

6508 graded lines, weeks 1-13, run through `dfs.props.edges_from_raw` under each version: v1 (original); v2 (WR/TE recalibration); v3 (fitted team volume, full injury boost); v4 (injury redistribution scaled); v5 (current: median correction). Every constant of v1-v3 was fixed from 2023-25 box scores; nothing there was fitted on 2026. v4's injury scales (`INJ_REDIST`) were fitted on 2022-26 box scores, of which 2026 is a small share (`injury_absorption_report.md` lists the fit with each season left out, 2026 included), so v4's lift on these lines is not a clean out-of-sample test. v5's median factors (`median_cal.py`) are learned for each week from the graded lines of the weeks before it, so they never see the week they are applied to, but the rule was chosen after looking at weeks 1-8: week 9 onward is the clean test. ROI is at a flat -110 (prices are not stored per line).

**Harness check** -- v1 (original) reproduces what the screen stored when the lines were pulled: our proj within 0.15 on 45% of rows, same lean 80%, same tier 58%, role_ratio within .02 58% (the rest is injury / data drift since the pull).

## Win rate of the leans

| lines | bets | win | ROI at -110 | OVER share | OVER win | UNDER win |
|---|--:|--:|--:|--:|--:|--:|
| all markets, v1 (original) | 6449 | 49.3% | -5.8% | 76% | 47.9% | 53.9% |
| all markets, v2 (WR/TE recalibration) | 6449 | 51.3% | -2.0% | 64% | 49.0% | 55.4% |
| all markets, v3 (fitted team volume, full injury boost) | 6449 | 51.3% | -2.0% | 64% | 49.1% | 55.5% |
| all markets, v4 (injury redistribution scaled) | 6449 | 51.7% | -1.2% | 65% | 49.4% | 56.2% |
| all markets, v5 (current: median correction) | 6449 | 54.1% | +3.3% | 39% | 52.0% | 55.4% |
| receiving (rec yds + receptions), v1 (original) | 4642 | 49.2% | -6.1% | 80% | 47.8% | 54.9% |
| receiving (rec yds + receptions), v2 (WR/TE recalibration) | 4642 | 51.9% | -0.8% | 64% | 49.4% | 56.5% |
| receiving (rec yds + receptions), v3 (fitted team volume, full injury boost) | 4642 | 51.7% | -1.3% | 65% | 49.2% | 56.3% |
| receiving (rec yds + receptions), v4 (injury redistribution scaled) | 4642 | 52.1% | -0.5% | 66% | 49.5% | 57.2% |
| receiving (rec yds + receptions), v5 (current: median correction) | 4642 | 54.3% | +3.6% | 36% | 52.1% | 55.5% |
| rec yds, v1 (original) | 2347 | 49.9% | -4.7% | 83% | 48.8% | 55.4% |
| rec yds, v2 (WR/TE recalibration) | 2347 | 51.0% | -2.6% | 72% | 49.3% | 55.3% |
| rec yds, v3 (fitted team volume, full injury boost) | 2347 | 50.5% | -3.6% | 76% | 49.1% | 55.1% |
| rec yds, v4 (injury redistribution scaled) | 2347 | 50.7% | -3.1% | 78% | 49.2% | 56.0% |
| rec yds, v5 (current: median correction) | 2347 | 53.1% | +1.4% | 43% | 51.3% | 54.4% |
| receptions, v1 (original) | 2295 | 48.4% | -7.6% | 78% | 46.7% | 54.5% |
| receptions, v2 (WR/TE recalibration) | 2295 | 52.9% | +1.0% | 56% | 49.4% | 57.4% |
| receptions, v3 (fitted team volume, full injury boost) | 2295 | 52.9% | +1.1% | 53% | 49.4% | 56.9% |
| receptions, v4 (injury redistribution scaled) | 2295 | 53.6% | +2.2% | 55% | 50.0% | 57.8% |
| receptions, v5 (current: median correction) | 2295 | 55.5% | +5.9% | 29% | 53.3% | 56.4% |
| rush yds, v1 (original) | 1069 | 46.5% | -11.2% | 68% | 44.2% | 51.3% |
| rush yds, v2 (WR/TE recalibration) | 1069 | 46.5% | -11.2% | 68% | 44.2% | 51.3% |
| rush yds, v3 (fitted team volume, full injury boost) | 1069 | 47.1% | -10.0% | 67% | 44.6% | 52.3% |
| rush yds, v4 (injury redistribution scaled) | 1069 | 47.7% | -8.9% | 68% | 45.1% | 53.2% |
| rush yds, v5 (current: median correction) | 1069 | 52.5% | +0.2% | 40% | 47.7% | 55.7% |
| pass yds, v1 (original) | 367 | 49.9% | -4.8% | 63% | 53.9% | 43.0% |
| pass yds, v2 (WR/TE recalibration) | 367 | 49.9% | -4.8% | 63% | 53.9% | 43.0% |
| pass yds, v3 (fitted team volume, full injury boost) | 367 | 50.7% | -3.2% | 63% | 54.5% | 44.1% |
| pass yds, v4 (injury redistribution scaled) | 367 | 50.7% | -3.2% | 63% | 54.5% | 44.1% |
| pass yds, v5 (current: median correction) | 367 | 52.6% | +0.4% | 61% | 56.2% | 46.9% |
| pass TD, v1 (original) | 367 | 59.1% | +12.9% | 54% | 56.0% | 62.9% |
| pass TD, v2 (WR/TE recalibration) | 367 | 59.1% | +12.9% | 54% | 56.0% | 62.9% |
| pass TD, v3 (fitted team volume, full injury boost) | 367 | 59.4% | +13.4% | 53% | 56.5% | 62.6% |
| pass TD, v4 (injury redistribution scaled) | 367 | 59.4% | +13.4% | 53% | 56.5% | 62.6% |
| pass TD, v5 (current: median correction) | 367 | 58.6% | +11.8% | 43% | 57.1% | 59.7% |

## Paired difference (v5 (current: median correction) minus each earlier version), same lines, player-clustered 95% CI

- vs v1 (original), all markets: **+4.79 pts** (CI +3.17 to +6.51, n=6449)
- vs v1 (original), receiving markets: **+5.08 pts** (CI +2.86 to +7.18, n=4642)
- vs v1 (original), rush yds: **+5.99 pts** (CI +2.63 to +9.06, n=1069)
- vs v2 (WR/TE recalibration), all markets: **+2.81 pts** (CI +1.39 to +4.27, n=6449)
- vs v2 (WR/TE recalibration), receiving markets: **+2.33 pts** (CI +0.61 to +4.06, n=4642)
- vs v2 (WR/TE recalibration), rush yds: **+5.99 pts** (CI +2.78 to +9.41, n=1069)
- vs v3 (fitted team volume, full injury boost), all markets: **+2.79 pts** (CI +1.55 to +4.03, n=6449)
- vs v3 (fitted team volume, full injury boost), receiving markets: **+2.56 pts** (CI +0.93 to +4.16, n=4642)
- vs v3 (fitted team volume, full injury boost), rush yds: **+5.33 pts** (CI +2.62 to +7.88, n=1069)
- vs v4 (injury redistribution scaled), all markets: **+2.39 pts** (CI +1.07 to +3.70, n=6449)
- vs v4 (injury redistribution scaled), receiving markets: **+2.13 pts** (CI +0.40 to +3.74, n=4642)
- vs v4 (injury redistribution scaled), rush yds: **+4.77 pts** (CI +2.08 to +7.40, n=1069)

Win % on receiving markets by week:

| week | v1 (original) | v2 (WR/TE recalibration) | v3 (fitted team volume, full injury boost) | v4 (injury redistribution scaled) | v5 (current: median correction) | lines |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 52.6% | 55.4% | 51.2% | 53.3% | 53.3% | 285 |
| 2 | 47.2% | 46.9% | 49.9% | 50.1% | 50.1% | 346 |
| 3 | 48.2% | 53.2% | 52.6% | 55.2% | 53.8% | 360 |
| 4 | 55.8% | 56.5% | 56.0% | 56.5% | 54.5% | 397 |
| 5 | 47.6% | 50.4% | 50.4% | 50.1% | 53.0% | 359 |
| 6 | 51.0% | 53.2% | 52.4% | 52.7% | 53.0% | 363 |
| 7 | 44.7% | 49.3% | 52.4% | 53.9% | 59.7% | 351 |
| 8 | 49.0% | 51.3% | 51.3% | 50.1% | 58.3% | 359 |
| 9 | 54.1% | 56.3% | 55.2% | 55.7% | 55.7% | 379 |
| 10 | 41.6% | 45.9% | 46.5% | 45.7% | 54.6% | 368 |
| 11 | 49.9% | 52.5% | 49.6% | 49.0% | 53.1% | 345 |
| 12 | 45.0% | 48.8% | 49.0% | 49.0% | 51.4% | 424 |
| 13 | 53.4% | 55.9% | 55.4% | 56.5% | 55.1% | 356 |

## Where v5 (current: median correction) differs from v4 (injury redistribution scaled)

Lines picked by what the model did, not by how they turned out. `moved` is the change in our projection relative to the typical change for that market (so a recalibration that shifts every line alike is not a move); where the lean flips one version wins and the other loses.

| lines | n | v4 (injury redistribution scaled) win | v5 (current: median correction) win | paired difference (player-clustered 95% CI) | OVER share v4 (injury redistribution scaled) -> v5 (current: median correction) |
|---|--:|--:|--:|---|---|
| all lines | 6508 | 51.7% | 54.1% | +2.39 pts [+1.03, +3.72] (n=6449) | 65% -> 39% |
| projection moved >= 1% | 0 | | | | |
| projection moved >= 5% | 0 | | | | |
| projection moved >= 10% | 0 | | | | |
| lean flipped by v5 (current: median correction) | 1798 | 45.7% | 54.3% | +8.65 pts [+3.75, +13.31] (n=1780) | 99% -> 1% |
| projection moved < 1% | 6508 | 51.7% | 54.1% | +2.39 pts [+1.08, +3.65] (n=6449) | 65% -> 39% |

## Tier tables (all graded lines, win % and ROI at -110)

Break-even win % by tier at the usual price: lean 52.4, solid 53.0, strong 53.7, high 55.4.

**As stored (what the screen showed)**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2885 | 50.4 | -3.9 |
| lean | 1593 | 53.8 | 2.8 |
| solid | 1232 | 53.2 | 1.5 |
| strong | 636 | 53.4 | 2.0 |
| high | 162 | 51.2 | -2.2 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1038 | 1593 | 53.7 | 2.5 |
| solid | 608 | 1232 | 55.5 | 5.9 |
| strong | 139 | 636 | 49.6 | -5.2 |
| high | 1 | 162 | 100.0 | 90.9 |

**v2 (WR/TE recalibration), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2861 | 50.6 | -3.5 |
| lean | 1751 | 51.0 | -2.7 |
| solid | 1246 | 52.8 | 0.7 |
| strong | 531 | 52.8 | 0.9 |
| high | 119 | 53.0 | 1.2 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1240 | 1751 | 50.9 | -2.8 |
| solid | 608 | 1246 | 53.6 | 2.3 |
| strong | 105 | 531 | 44.8 | -14.5 |
| high | 2 | 119 | 50.0 | -4.5 |

**v3 (fitted team volume, full injury boost), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2994 | 49.8 | -4.9 |
| lean | 1693 | 52.1 | -0.5 |
| solid | 1266 | 51.6 | -1.5 |
| strong | 453 | 57.2 | 9.2 |
| high | 102 | 54.9 | 4.8 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1235 | 1693 | 52.8 | 0.7 |
| solid | 593 | 1266 | 51.6 | -1.5 |
| strong | 64 | 453 | 56.2 | 7.4 |
| high | 2 | 102 | 100.0 | 90.9 |

**v4 (injury redistribution scaled), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3027 | 50.2 | -4.2 |
| lean | 1691 | 52.7 | 0.6 |
| solid | 1230 | 52.3 | -0.2 |
| strong | 474 | 57.1 | 9.0 |
| high | 86 | 50.0 | -4.5 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1211 | 1691 | 52.9 | 1.0 |
| solid | 552 | 1230 | 52.7 | 0.7 |
| strong | 65 | 474 | 56.9 | 8.7 |
| high | 1 | 86 | 100.0 | 90.9 |

**v5 (current: median correction), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2971 | 53.1 | 1.3 |
| lean | 1735 | 55.1 | 5.1 |
| solid | 1265 | 55.6 | 6.1 |
| strong | 464 | 53.0 | 1.3 |
| high | 73 | 57.5 | 9.8 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1151 | 1735 | 54.9 | 4.8 |
| solid | 862 | 1265 | 57.0 | 8.8 |
| strong | 273 | 464 | 53.7 | 2.5 |
| high | 15 | 73 | 73.3 | 40.0 |

## Filters and role agreement

- v1 (original): 6508 rows -> 3488 pass the always-on guard -> 1768 Recommended; role_ratio median 0.94, 66% inside the 0.85-1.20 band
- v2 (WR/TE recalibration): 6508 rows -> 3137 pass the always-on guard -> 1955 Recommended; role_ratio median 1.03, 76% inside the 0.85-1.20 band
- v3 (fitted team volume, full injury boost): 6508 rows -> 3021 pass the always-on guard -> 1894 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band
- v4 (injury redistribution scaled): 6508 rows -> 2983 pass the always-on guard -> 1829 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band
- v5 (current: median correction): 6508 rows -> 3125 pass the always-on guard -> 2301 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band

- OVER share by market, v1 (original): pass TD 54%, pass yds 63%, rec yds 83%, receptions 78%, rush yds 68%
- OVER share by market, v2 (WR/TE recalibration): pass TD 54%, pass yds 63%, rec yds 72%, receptions 56%, rush yds 68%
- OVER share by market, v3 (fitted team volume, full injury boost): pass TD 52%, pass yds 63%, rec yds 76%, receptions 53%, rush yds 67%
- OVER share by market, v4 (injury redistribution scaled): pass TD 52%, pass yds 63%, rec yds 78%, receptions 55%, rush yds 68%
- OVER share by market, v5 (current: median correction): pass TD 42%, pass yds 61%, rec yds 43%, receptions 29%, rush yds 40%
