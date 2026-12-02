# Production-pipeline exam: model versions on the 2026 graded lines

6020 graded lines, weeks 1-12, run through `dfs.props.edges_from_raw` under each version: v1 (original); v2 (WR/TE recalibration); v3 (fitted team volume, full injury boost); v4 (injury redistribution scaled); v5 (current: median correction). Every constant of v1-v3 was fixed from 2023-25 box scores; nothing there was fitted on 2026. v4's injury scales (`INJ_REDIST`) were fitted on 2022-26 box scores, of which 2026 is a small share (`injury_absorption_report.md` lists the fit with each season left out, 2026 included), so v4's lift on these lines is not a clean out-of-sample test. v5's median factors (`median_cal.py`) are learned for each week from the graded lines of the weeks before it, so they never see the week they are applied to, but the rule was chosen after looking at weeks 1-8: week 9 onward is the clean test. ROI is at a flat -110 (prices are not stored per line).

**Harness check** -- v1 (original) reproduces what the screen stored when the lines were pulled: our proj within 0.15 on 47% of rows, same lean 81%, same tier 60%, role_ratio within .02 60% (the rest is injury / data drift since the pull).

## Win rate of the leans

| lines | bets | win | ROI at -110 | OVER share | OVER win | UNDER win |
|---|--:|--:|--:|--:|--:|--:|
| all markets, v1 (original) | 5963 | 49.2% | -6.0% | 76% | 47.5% | 54.5% |
| all markets, v2 (WR/TE recalibration) | 5963 | 51.2% | -2.2% | 64% | 48.6% | 55.8% |
| all markets, v3 (fitted team volume, full injury boost) | 5963 | 51.2% | -2.2% | 64% | 48.7% | 55.8% |
| all markets, v4 (injury redistribution scaled) | 5963 | 51.6% | -1.6% | 65% | 48.9% | 56.5% |
| all markets, v5 (current: median correction) | 5963 | 54.1% | +3.3% | 39% | 51.5% | 55.8% |
| receiving (rec yds + receptions), v1 (original) | 4288 | 48.8% | -6.8% | 80% | 47.3% | 55.0% |
| receiving (rec yds + receptions), v2 (WR/TE recalibration) | 4288 | 51.6% | -1.5% | 64% | 48.8% | 56.6% |
| receiving (rec yds + receptions), v3 (fitted team volume, full injury boost) | 4288 | 51.4% | -1.9% | 64% | 48.6% | 56.4% |
| receiving (rec yds + receptions), v4 (injury redistribution scaled) | 4288 | 51.7% | -1.3% | 66% | 48.9% | 57.2% |
| receiving (rec yds + receptions), v5 (current: median correction) | 4288 | 54.1% | +3.3% | 37% | 51.3% | 55.7% |
| rec yds, v1 (original) | 2168 | 49.3% | -5.9% | 82% | 48.0% | 55.6% |
| rec yds, v2 (WR/TE recalibration) | 2168 | 50.3% | -3.9% | 72% | 48.4% | 55.3% |
| rec yds, v3 (fitted team volume, full injury boost) | 2168 | 49.7% | -5.1% | 76% | 48.1% | 55.0% |
| rec yds, v4 (injury redistribution scaled) | 2168 | 50.0% | -4.6% | 77% | 48.2% | 55.8% |
| rec yds, v5 (current: median correction) | 2168 | 52.8% | +0.8% | 43% | 50.2% | 54.9% |
| receptions, v1 (original) | 2120 | 48.3% | -7.8% | 78% | 46.6% | 54.5% |
| receptions, v2 (WR/TE recalibration) | 2120 | 52.9% | +0.9% | 56% | 49.3% | 57.4% |
| receptions, v3 (fitted team volume, full injury boost) | 2120 | 53.1% | +1.3% | 53% | 49.4% | 57.1% |
| receptions, v4 (injury redistribution scaled) | 2120 | 53.5% | +2.2% | 55% | 49.9% | 57.9% |
| receptions, v5 (current: median correction) | 2120 | 55.4% | +5.8% | 30% | 52.9% | 56.5% |
| rush yds, v1 (original) | 991 | 47.2% | -9.8% | 68% | 44.7% | 52.5% |
| rush yds, v2 (WR/TE recalibration) | 991 | 47.2% | -9.8% | 68% | 44.7% | 52.5% |
| rush yds, v3 (fitted team volume, full injury boost) | 991 | 47.9% | -8.5% | 67% | 45.2% | 53.5% |
| rush yds, v4 (injury redistribution scaled) | 991 | 48.3% | -7.7% | 68% | 45.5% | 54.2% |
| rush yds, v5 (current: median correction) | 991 | 53.0% | +1.1% | 40% | 48.2% | 56.2% |
| pass yds, v1 (original) | 340 | 48.8% | -6.8% | 63% | 52.6% | 42.5% |
| pass yds, v2 (WR/TE recalibration) | 340 | 48.8% | -6.8% | 63% | 52.6% | 42.5% |
| pass yds, v3 (fitted team volume, full injury boost) | 340 | 49.4% | -5.7% | 63% | 53.1% | 43.3% |
| pass yds, v4 (injury redistribution scaled) | 340 | 49.4% | -5.7% | 63% | 53.1% | 43.3% |
| pass yds, v5 (current: median correction) | 340 | 51.5% | -1.7% | 60% | 54.9% | 46.3% |
| pass TD, v1 (original) | 340 | 60.6% | +15.7% | 55% | 56.7% | 65.4% |
| pass TD, v2 (WR/TE recalibration) | 340 | 60.6% | +15.7% | 55% | 56.7% | 65.4% |
| pass TD, v3 (fitted team volume, full injury boost) | 340 | 60.6% | +15.7% | 53% | 57.0% | 64.6% |
| pass TD, v4 (injury redistribution scaled) | 340 | 60.6% | +15.7% | 53% | 57.0% | 64.6% |
| pass TD, v5 (current: median correction) | 340 | 59.4% | +13.4% | 43% | 57.1% | 61.1% |

## Paired difference (v5 (current: median correction) minus each earlier version), same lines, player-clustered 95% CI

- vs v1 (original), all markets: **+4.86 pts** (CI +3.08 to +6.61, n=5963)
- vs v1 (original), receiving markets: **+5.29 pts** (CI +3.12 to +7.45, n=4288)
- vs v1 (original), rush yds: **+5.75 pts** (CI +2.17 to +9.44, n=991)
- vs v2 (WR/TE recalibration), all markets: **+2.87 pts** (CI +1.42 to +4.30, n=5963)
- vs v2 (WR/TE recalibration), receiving markets: **+2.52 pts** (CI +0.68 to +4.28, n=4288)
- vs v2 (WR/TE recalibration), rush yds: **+5.75 pts** (CI +2.15 to +9.34, n=991)
- vs v3 (fitted team volume, full injury boost), all markets: **+2.85 pts** (CI +1.48 to +4.19, n=5963)
- vs v3 (fitted team volume, full injury boost), receiving markets: **+2.73 pts** (CI +1.15 to +4.43, n=4288)
- vs v3 (fitted team volume, full injury boost), rush yds: **+5.05 pts** (CI +2.20 to +7.91, n=991)
- vs v4 (injury redistribution scaled), all markets: **+2.53 pts** (CI +1.22 to +3.89, n=5963)
- vs v4 (injury redistribution scaled), receiving markets: **+2.38 pts** (CI +0.64 to +4.07, n=4288)
- vs v4 (injury redistribution scaled), rush yds: **+4.64 pts** (CI +1.72 to +7.48, n=991)

Win % on receiving markets by week:

| week | v1 (original) | v2 (WR/TE recalibration) | v3 (fitted team volume, full injury boost) | v4 (injury redistribution scaled) | v5 (current: median correction) | lines |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 52.6% | 55.4% | 51.2% | 53.0% | 53.0% | 285 |
| 2 | 47.2% | 46.9% | 49.9% | 50.1% | 50.1% | 346 |
| 3 | 48.2% | 53.2% | 52.6% | 55.2% | 53.8% | 360 |
| 4 | 55.8% | 56.5% | 56.0% | 56.5% | 54.5% | 397 |
| 5 | 47.6% | 50.4% | 50.4% | 50.1% | 53.0% | 359 |
| 6 | 51.0% | 53.2% | 52.4% | 52.7% | 53.0% | 363 |
| 7 | 44.7% | 49.3% | 52.4% | 53.9% | 59.7% | 351 |
| 8 | 48.7% | 51.0% | 51.0% | 49.9% | 57.7% | 359 |
| 9 | 54.1% | 56.3% | 55.2% | 55.7% | 55.7% | 379 |
| 10 | 41.6% | 45.9% | 46.5% | 45.7% | 54.6% | 368 |
| 11 | 49.9% | 52.5% | 49.6% | 49.0% | 53.1% | 345 |
| 12 | 45.0% | 48.8% | 49.0% | 49.0% | 51.2% | 424 |

## Where v5 (current: median correction) differs from v4 (injury redistribution scaled)

Lines picked by what the model did, not by how they turned out. `moved` is the change in our projection relative to the typical change for that market (so a recalibration that shifts every line alike is not a move); where the lean flips one version wins and the other loses.

| lines | n | v4 (injury redistribution scaled) win | v5 (current: median correction) win | paired difference (player-clustered 95% CI) | OVER share v4 (injury redistribution scaled) -> v5 (current: median correction) |
|---|--:|--:|--:|---|---|
| all lines | 6020 | 51.6% | 54.1% | +2.53 pts [+1.22, +3.96] (n=5963) | 65% -> 39% |
| projection moved >= 1% | 0 | | | | |
| projection moved >= 5% | 0 | | | | |
| projection moved >= 10% | 0 | | | | |
| lean flipped by v5 (current: median correction) | 1634 | 45.3% | 54.7% | +9.34 pts [+4.18, +14.23] (n=1617) | 99% -> 1% |
| projection moved < 1% | 6020 | 51.6% | 54.1% | +2.53 pts [+1.18, +3.84] (n=5963) | 65% -> 39% |

## Tier tables (all graded lines, win % and ROI at -110)

Break-even win % by tier at the usual price: lean 52.4, solid 53.0, strong 53.7, high 55.4.

**As stored (what the screen showed)**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2652 | 50.2 | -4.1 |
| lean | 1469 | 53.3 | 1.7 |
| solid | 1143 | 53.1 | 1.4 |
| strong | 598 | 54.0 | 3.0 |
| high | 158 | 50.6 | -3.3 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 967 | 1469 | 53.0 | 1.2 |
| solid | 549 | 1143 | 55.0 | 5.1 |
| strong | 116 | 598 | 51.8 | -1.2 |
| high | 1 | 158 | 100.0 | 90.9 |

**v2 (WR/TE recalibration), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2659 | 50.6 | -3.3 |
| lean | 1629 | 50.5 | -3.6 |
| solid | 1143 | 53.0 | 1.1 |
| strong | 477 | 52.7 | 0.7 |
| high | 112 | 50.9 | -2.8 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1155 | 1629 | 50.4 | -3.8 |
| solid | 568 | 1143 | 53.8 | 2.7 |
| strong | 96 | 477 | 45.8 | -12.5 |
| high | 2 | 112 | 50.0 | -4.5 |

**v3 (fitted team volume, full injury boost), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2803 | 49.8 | -5.0 |
| lean | 1565 | 52.3 | -0.2 |
| solid | 1139 | 51.0 | -2.6 |
| strong | 418 | 58.2 | 11.1 |
| high | 95 | 49.5 | -5.6 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1139 | 1565 | 52.9 | 1.0 |
| solid | 542 | 1139 | 51.3 | -2.1 |
| strong | 62 | 418 | 56.5 | 7.8 |
| high | 2 | 95 | 100.0 | 90.9 |

**v4 (injury redistribution scaled), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2823 | 50.0 | -4.5 |
| lean | 1571 | 52.9 | 1.1 |
| solid | 1108 | 51.5 | -1.6 |
| strong | 433 | 57.4 | 9.6 |
| high | 85 | 47.1 | -10.2 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1122 | 1571 | 52.8 | 0.9 |
| solid | 504 | 1108 | 51.8 | -1.1 |
| strong | 62 | 433 | 56.5 | 7.8 |
| high | 1 | 85 | 100.0 | 90.9 |

**v5 (current: median correction), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2736 | 53.0 | 1.3 |
| lean | 1611 | 54.7 | 4.4 |
| solid | 1173 | 55.9 | 6.6 |
| strong | 425 | 53.9 | 2.9 |
| high | 75 | 52.0 | -0.7 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1081 | 1611 | 54.4 | 3.8 |
| solid | 802 | 1173 | 56.8 | 8.4 |
| strong | 250 | 425 | 55.1 | 5.1 |
| high | 15 | 75 | 73.3 | 40.0 |

## Filters and role agreement

- v1 (original): 6020 rows -> 3226 pass the always-on guard -> 1652 Recommended; role_ratio median 0.94, 66% inside the 0.85-1.20 band
- v2 (WR/TE recalibration): 6020 rows -> 2894 pass the always-on guard -> 1821 Recommended; role_ratio median 1.03, 76% inside the 0.85-1.20 band
- v3 (fitted team volume, full injury boost): 6020 rows -> 2768 pass the always-on guard -> 1745 Recommended; role_ratio median 1.02, 77% inside the 0.85-1.20 band
- v4 (injury redistribution scaled): 6020 rows -> 2740 pass the always-on guard -> 1689 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band
- v5 (current: median correction): 6020 rows -> 2905 pass the always-on guard -> 2148 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band

- OVER share by market, v1 (original): pass TD 55%, pass yds 62%, rec yds 82%, receptions 78%, rush yds 68%
- OVER share by market, v2 (WR/TE recalibration): pass TD 55%, pass yds 62%, rec yds 72%, receptions 56%, rush yds 68%
- OVER share by market, v3 (fitted team volume, full injury boost): pass TD 52%, pass yds 62%, rec yds 76%, receptions 53%, rush yds 67%
- OVER share by market, v4 (injury redistribution scaled): pass TD 52%, pass yds 62%, rec yds 78%, receptions 55%, rush yds 68%
- OVER share by market, v5 (current: median correction): pass TD 43%, pass yds 60%, rec yds 44%, receptions 30%, rush yds 40%
