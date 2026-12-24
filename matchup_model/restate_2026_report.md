# Production-pipeline exam: model versions on the 2026 graded lines

7625 graded lines, weeks 1-15, run through `dfs.props.edges_from_raw` under each version: v1 (original); v2 (WR/TE recalibration); v3 (fitted team volume, full injury boost); v4 (injury redistribution scaled); v5 (current: median correction). Every constant of v1-v3 was fixed from 2023-25 box scores; nothing there was fitted on 2026. v4's injury scales (`INJ_REDIST`) were fitted on 2022-26 box scores, of which 2026 is a small share (`injury_absorption_report.md` lists the fit with each season left out, 2026 included), so v4's lift on these lines is not a clean out-of-sample test. v5's median factors (`median_cal.py`) are learned for each week from the graded lines of the weeks before it, so they never see the week they are applied to, but the rule was chosen after looking at weeks 1-8: week 9 onward is the clean test. ROI is at a flat -110 (prices are not stored per line).

**Harness check** -- v1 (original) reproduces what the screen stored when the lines were pulled: our proj within 0.15 on 41% of rows, same lean 76%, same tier 54%, role_ratio within .02 55% (the rest is injury / data drift since the pull).

## Win rate of the leans

| lines | bets | win | ROI at -110 | OVER share | OVER win | UNDER win |
|---|--:|--:|--:|--:|--:|--:|
| all markets, v1 (original) | 7548 | 49.9% | -4.8% | 76% | 48.7% | 53.6% |
| all markets, v2 (WR/TE recalibration) | 7548 | 51.4% | -1.8% | 64% | 49.7% | 54.6% |
| all markets, v3 (fitted team volume, full injury boost) | 7548 | 51.7% | -1.2% | 65% | 49.9% | 55.1% |
| all markets, v4 (injury redistribution scaled) | 7548 | 52.0% | -0.7% | 66% | 50.1% | 55.6% |
| all markets, v5 (current: median correction) | 7548 | 53.7% | +2.5% | 38% | 52.4% | 54.4% |
| receiving (rec yds + receptions), v1 (original) | 5438 | 50.1% | -4.4% | 81% | 48.9% | 55.0% |
| receiving (rec yds + receptions), v2 (WR/TE recalibration) | 5438 | 52.2% | -0.3% | 65% | 50.3% | 55.7% |
| receiving (rec yds + receptions), v3 (fitted team volume, full injury boost) | 5438 | 52.3% | -0.2% | 66% | 50.3% | 56.0% |
| receiving (rec yds + receptions), v4 (injury redistribution scaled) | 5438 | 52.5% | +0.3% | 67% | 50.5% | 56.6% |
| receiving (rec yds + receptions), v5 (current: median correction) | 5438 | 53.8% | +2.7% | 36% | 52.7% | 54.4% |
| rec yds, v1 (original) | 2745 | 50.7% | -3.2% | 83% | 49.7% | 55.6% |
| rec yds, v2 (WR/TE recalibration) | 2745 | 51.5% | -1.6% | 72% | 50.3% | 54.8% |
| rec yds, v3 (fitted team volume, full injury boost) | 2745 | 51.3% | -2.1% | 77% | 50.1% | 55.3% |
| rec yds, v4 (injury redistribution scaled) | 2745 | 51.3% | -2.0% | 78% | 50.1% | 55.7% |
| rec yds, v5 (current: median correction) | 2745 | 52.6% | +0.5% | 43% | 51.7% | 53.3% |
| receptions, v1 (original) | 2693 | 49.4% | -5.7% | 78% | 48.0% | 54.5% |
| receptions, v2 (WR/TE recalibration) | 2693 | 52.9% | +0.9% | 57% | 50.3% | 56.3% |
| receptions, v3 (fitted team volume, full injury boost) | 2693 | 53.3% | +1.7% | 54% | 50.7% | 56.3% |
| receptions, v4 (injury redistribution scaled) | 2693 | 53.7% | +2.6% | 56% | 51.1% | 57.1% |
| receptions, v5 (current: median correction) | 2693 | 55.0% | +4.9% | 29% | 54.2% | 55.2% |
| rush yds, v1 (original) | 1251 | 46.4% | -11.3% | 68% | 44.4% | 50.9% |
| rush yds, v2 (WR/TE recalibration) | 1251 | 46.4% | -11.3% | 68% | 44.4% | 50.9% |
| rush yds, v3 (fitted team volume, full injury boost) | 1251 | 46.9% | -10.4% | 67% | 44.6% | 51.6% |
| rush yds, v4 (injury redistribution scaled) | 1251 | 47.4% | -9.5% | 68% | 45.0% | 52.4% |
| rush yds, v5 (current: median correction) | 1251 | 51.9% | -1.0% | 39% | 47.1% | 54.9% |
| pass yds, v1 (original) | 427 | 48.2% | -7.9% | 63% | 52.8% | 40.5% |
| pass yds, v2 (WR/TE recalibration) | 427 | 48.2% | -7.9% | 63% | 52.8% | 40.5% |
| pass yds, v3 (fitted team volume, full injury boost) | 427 | 50.4% | -3.9% | 63% | 54.5% | 43.4% |
| pass yds, v4 (injury redistribution scaled) | 427 | 50.4% | -3.9% | 63% | 54.5% | 43.4% |
| pass yds, v5 (current: median correction) | 427 | 52.0% | -0.7% | 61% | 56.0% | 45.8% |
| pass TD, v1 (original) | 428 | 59.3% | +13.3% | 54% | 57.0% | 62.1% |
| pass TD, v2 (WR/TE recalibration) | 428 | 59.3% | +13.3% | 54% | 57.0% | 62.1% |
| pass TD, v3 (fitted team volume, full injury boost) | 428 | 60.3% | +15.1% | 51% | 58.2% | 62.5% |
| pass TD, v4 (injury redistribution scaled) | 428 | 60.3% | +15.1% | 51% | 58.2% | 62.5% |
| pass TD, v5 (current: median correction) | 428 | 59.1% | +12.9% | 42% | 58.7% | 59.4% |

## Paired difference (v5 (current: median correction) minus each earlier version), same lines, player-clustered 95% CI

- vs v1 (original), all markets: **+3.80 pts** (CI +2.23 to +5.43, n=7548)
- vs v1 (original), receiving markets: **+3.73 pts** (CI +1.67 to +5.72, n=5438)
- vs v1 (original), rush yds: **+5.44 pts** (CI +2.30 to +8.57, n=1251)
- vs v2 (WR/TE recalibration), all markets: **+2.25 pts** (CI +0.86 to +3.52, n=7548)
- vs v2 (WR/TE recalibration), receiving markets: **+1.58 pts** (CI -0.09 to +3.13, n=5438)
- vs v2 (WR/TE recalibration), rush yds: **+5.44 pts** (CI +2.23 to +8.54, n=1251)
- vs v3 (fitted team volume, full injury boost), all markets: **+1.93 pts** (CI +0.66 to +3.19, n=7548)
- vs v3 (fitted team volume, full injury boost), receiving markets: **+1.51 pts** (CI -0.07 to +3.18, n=5438)
- vs v3 (fitted team volume, full injury boost), rush yds: **+4.96 pts** (CI +2.15 to +7.51, n=1251)
- vs v4 (injury redistribution scaled), all markets: **+1.68 pts** (CI +0.43 to +2.93, n=7548)
- vs v4 (injury redistribution scaled), receiving markets: **+1.27 pts** (CI -0.35 to +2.82, n=5438)
- vs v4 (injury redistribution scaled), rush yds: **+4.48 pts** (CI +1.82 to +7.03, n=1251)

Win % on receiving markets by week:

| week | v1 (original) | v2 (WR/TE recalibration) | v3 (fitted team volume, full injury boost) | v4 (injury redistribution scaled) | v5 (current: median correction) | lines |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 52.6% | 55.4% | 51.2% | 53.0% | 53.0% | 285 |
| 2 | 47.2% | 46.9% | 49.9% | 50.1% | 50.1% | 346 |
| 3 | 48.2% | 53.2% | 52.6% | 54.9% | 53.8% | 360 |
| 4 | 55.8% | 56.5% | 56.0% | 56.5% | 54.5% | 397 |
| 5 | 47.6% | 50.4% | 50.4% | 50.1% | 53.0% | 359 |
| 6 | 51.0% | 53.2% | 52.4% | 52.7% | 53.0% | 363 |
| 7 | 44.7% | 49.3% | 52.4% | 53.9% | 59.7% | 351 |
| 8 | 49.0% | 51.3% | 51.3% | 50.1% | 58.0% | 359 |
| 9 | 54.1% | 56.3% | 55.2% | 55.7% | 55.7% | 379 |
| 10 | 41.6% | 45.9% | 46.5% | 45.7% | 54.6% | 368 |
| 11 | 49.9% | 52.5% | 49.6% | 49.0% | 53.1% | 345 |
| 12 | 45.0% | 48.8% | 49.0% | 49.0% | 51.4% | 424 |
| 13 | 53.4% | 55.9% | 55.4% | 56.5% | 55.1% | 356 |
| 14 | 53.3% | 50.9% | 51.7% | 53.3% | 52.7% | 392 |
| 15 | 56.9% | 56.4% | 59.3% | 56.7% | 49.9% | 419 |

## Where v5 (current: median correction) differs from v4 (injury redistribution scaled)

Lines picked by what the model did, not by how they turned out. `moved` is the change in our projection relative to the typical change for that market (so a recalibration that shifts every line alike is not a move); where the lean flips one version wins and the other loses.

| lines | n | v4 (injury redistribution scaled) win | v5 (current: median correction) win | paired difference (player-clustered 95% CI) | OVER share v4 (injury redistribution scaled) -> v5 (current: median correction) |
|---|--:|--:|--:|---|---|
| all lines | 7625 | 52.0% | 53.7% | +1.68 pts [+0.41, +2.95] (n=7548) | 66% -> 38% |
| projection moved >= 1% | 0 | | | | |
| projection moved >= 5% | 0 | | | | |
| projection moved >= 10% | 0 | | | | |
| lean flipped by v5 (current: median correction) | 2197 | 47.1% | 52.9% | +5.84 pts [+1.30, +10.04] (n=2173) | 99% -> 1% |
| projection moved < 1% | 7625 | 52.0% | 53.7% | +1.68 pts [+0.37, +2.94] (n=7548) | 66% -> 38% |

## Tier tables (all graded lines, win % and ROI at -110)

Break-even win % by tier at the usual price: lean 52.4, solid 53.0, strong 53.7, high 55.4.

**As stored (what the screen showed)**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3413 | 50.2 | -4.1 |
| lean | 1921 | 52.8 | 0.8 |
| solid | 1420 | 54.0 | 3.1 |
| strong | 704 | 54.0 | 3.1 |
| high | 167 | 50.9 | -2.8 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1241 | 1921 | 52.1 | -0.5 |
| solid | 720 | 1420 | 56.4 | 7.6 |
| strong | 182 | 704 | 52.2 | -0.3 |
| high | 2 | 167 | 50.0 | -4.5 |

**v2 (WR/TE recalibration), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3358 | 50.3 | -3.9 |
| lean | 2010 | 51.5 | -1.7 |
| solid | 1481 | 53.4 | 2.0 |
| strong | 640 | 52.1 | -0.5 |
| high | 136 | 53.0 | 1.2 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1421 | 2010 | 51.3 | -2.1 |
| solid | 713 | 1481 | 54.1 | 3.3 |
| strong | 127 | 640 | 44.1 | -15.8 |
| high | 2 | 136 | 50.0 | -4.5 |

**v3 (fitted team volume, full injury boost), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3504 | 49.9 | -4.7 |
| lean | 1964 | 52.9 | 1.0 |
| solid | 1483 | 53.0 | 1.2 |
| strong | 562 | 55.2 | 5.4 |
| high | 112 | 55.0 | 4.9 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1429 | 1964 | 53.3 | 1.8 |
| solid | 681 | 1483 | 52.7 | 0.7 |
| strong | 82 | 562 | 53.7 | 2.4 |
| high | 2 | 112 | 100.0 | 90.9 |

**v4 (injury redistribution scaled), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3526 | 49.8 | -5.0 |
| lean | 1967 | 53.9 | 2.9 |
| solid | 1459 | 53.7 | 2.5 |
| strong | 576 | 55.2 | 5.4 |
| high | 97 | 50.5 | -3.6 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1415 | 1967 | 54.3 | 3.7 |
| solid | 636 | 1459 | 53.5 | 2.1 |
| strong | 79 | 576 | 55.7 | 6.3 |
| high | 1 | 97 | 100.0 | 90.9 |

**v5 (current: median correction), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3501 | 52.5 | 0.1 |
| lean | 2062 | 53.9 | 2.8 |
| solid | 1453 | 56.2 | 7.3 |
| strong | 531 | 53.8 | 2.7 |
| high | 78 | 56.4 | 7.7 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1352 | 2062 | 53.2 | 1.6 |
| solid | 973 | 1453 | 57.5 | 9.9 |
| strong | 316 | 531 | 54.6 | 4.3 |
| high | 16 | 78 | 68.8 | 31.2 |

## Filters and role agreement

- v1 (original): 7625 rows -> 4072 pass the always-on guard -> 2046 Recommended; role_ratio median 0.94, 66% inside the 0.85-1.20 band
- v2 (WR/TE recalibration): 7625 rows -> 3648 pass the always-on guard -> 2263 Recommended; role_ratio median 1.03, 76% inside the 0.85-1.20 band
- v3 (fitted team volume, full injury boost): 7625 rows -> 3525 pass the always-on guard -> 2194 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band
- v4 (injury redistribution scaled): 7625 rows -> 3497 pass the always-on guard -> 2131 Recommended; role_ratio median 1.02, 75% inside the 0.85-1.20 band
- v5 (current: median correction): 7625 rows -> 3618 pass the always-on guard -> 2657 Recommended; role_ratio median 1.02, 75% inside the 0.85-1.20 band

- OVER share by market, v1 (original): pass TD 53%, pass yds 63%, rec yds 83%, receptions 78%, rush yds 68%
- OVER share by market, v2 (WR/TE recalibration): pass TD 53%, pass yds 63%, rec yds 72%, receptions 57%, rush yds 68%
- OVER share by market, v3 (fitted team volume, full injury boost): pass TD 51%, pass yds 62%, rec yds 77%, receptions 54%, rush yds 67%
- OVER share by market, v4 (injury redistribution scaled): pass TD 51%, pass yds 62%, rec yds 79%, receptions 56%, rush yds 68%
- OVER share by market, v5 (current: median correction): pass TD 42%, pass yds 60%, rec yds 43%, receptions 29%, rush yds 38%
