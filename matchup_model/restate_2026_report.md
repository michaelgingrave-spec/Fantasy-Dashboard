# Production-pipeline exam: model versions on the 2026 graded lines

6020 graded lines, weeks 1-12, run through `dfs.props.edges_from_raw` under each version: v1 (original); v2 (WR/TE recalibration); v3 (fitted team volume, full injury boost); v4 (injury redistribution scaled); v5 (current: median correction). Every constant of v1-v3 was fixed from 2023-25 box scores; nothing there was fitted on 2026. v4's injury scales (`INJ_REDIST`) were fitted on 2022-26 box scores, of which 2026 is a small share (`injury_absorption_report.md` lists the fit with each season left out, 2026 included), so v4's lift on these lines is not a clean out-of-sample test. v5's median factors (`median_cal.py`) are learned for each week from the graded lines of the weeks before it, so they never see the week they are applied to, but the rule was chosen after looking at weeks 1-8: week 9 onward is the clean test. ROI is at a flat -110 (prices are not stored per line).

**Harness check** -- v1 (original) reproduces what the screen stored when the lines were pulled: our proj within 0.15 on 47% of rows, same lean 81%, same tier 60%, role_ratio within .02 60% (the rest is injury / data drift since the pull).

## Win rate of the leans

| lines | bets | win | ROI at -110 | OVER share | OVER win | UNDER win |
|---|--:|--:|--:|--:|--:|--:|
| all markets, v1 (original) | 5963 | 49.2% | -6.0% | 76% | 47.6% | 54.5% |
| all markets, v2 (WR/TE recalibration) | 5963 | 51.2% | -2.2% | 64% | 48.7% | 55.8% |
| all markets, v3 (fitted team volume, full injury boost) | 5963 | 51.2% | -2.2% | 64% | 48.7% | 55.8% |
| all markets, v4 (injury redistribution scaled) | 5963 | 51.6% | -1.6% | 65% | 48.9% | 56.5% |
| all markets, v5 (current: median correction) | 5963 | 54.1% | +3.3% | 39% | 51.5% | 55.8% |
| receiving (rec yds + receptions), v1 (original) | 4288 | 48.8% | -6.8% | 80% | 47.3% | 55.1% |
| receiving (rec yds + receptions), v2 (WR/TE recalibration) | 4288 | 51.6% | -1.5% | 64% | 48.8% | 56.6% |
| receiving (rec yds + receptions), v3 (fitted team volume, full injury boost) | 4288 | 51.4% | -1.9% | 64% | 48.6% | 56.4% |
| receiving (rec yds + receptions), v4 (injury redistribution scaled) | 4288 | 51.7% | -1.2% | 66% | 48.9% | 57.3% |
| receiving (rec yds + receptions), v5 (current: median correction) | 4288 | 54.2% | +3.4% | 37% | 51.3% | 55.8% |
| rec yds, v1 (original) | 2168 | 49.4% | -5.8% | 82% | 48.0% | 55.8% |
| rec yds, v2 (WR/TE recalibration) | 2168 | 50.4% | -3.8% | 72% | 48.4% | 55.4% |
| rec yds, v3 (fitted team volume, full injury boost) | 2168 | 49.8% | -5.0% | 76% | 48.1% | 55.1% |
| rec yds, v4 (injury redistribution scaled) | 2168 | 50.0% | -4.5% | 77% | 48.3% | 55.9% |
| rec yds, v5 (current: median correction) | 2168 | 52.9% | +1.0% | 43% | 50.3% | 54.9% |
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

- vs v1 (original), all markets: **+4.88 pts** (CI +3.11 to +6.63, n=5963)
- vs v1 (original), receiving markets: **+5.32 pts** (CI +3.13 to +7.47, n=4288)
- vs v1 (original), rush yds: **+5.75 pts** (CI +2.17 to +9.44, n=991)
- vs v2 (WR/TE recalibration), all markets: **+2.88 pts** (CI +1.44 to +4.32, n=5963)
- vs v2 (WR/TE recalibration), receiving markets: **+2.54 pts** (CI +0.71 to +4.34, n=4288)
- vs v2 (WR/TE recalibration), rush yds: **+5.75 pts** (CI +2.15 to +9.34, n=991)
- vs v3 (fitted team volume, full injury boost), all markets: **+2.87 pts** (CI +1.51 to +4.22, n=5963)
- vs v3 (fitted team volume, full injury boost), receiving markets: **+2.75 pts** (CI +1.17 to +4.45, n=4288)
- vs v3 (fitted team volume, full injury boost), rush yds: **+5.05 pts** (CI +2.20 to +7.91, n=991)
- vs v4 (injury redistribution scaled), all markets: **+2.55 pts** (CI +1.24 to +3.91, n=5963)
- vs v4 (injury redistribution scaled), receiving markets: **+2.40 pts** (CI +0.64 to +4.08, n=4288)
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
| 8 | 49.0% | 51.3% | 51.3% | 50.1% | 58.0% | 359 |
| 9 | 54.1% | 56.3% | 55.2% | 55.7% | 55.7% | 379 |
| 10 | 41.6% | 45.9% | 46.5% | 45.7% | 54.6% | 368 |
| 11 | 49.9% | 52.5% | 49.6% | 49.0% | 53.1% | 345 |
| 12 | 45.0% | 48.8% | 49.0% | 49.0% | 51.4% | 424 |

## Where v5 (current: median correction) differs from v4 (injury redistribution scaled)

Lines picked by what the model did, not by how they turned out. `moved` is the change in our projection relative to the typical change for that market (so a recalibration that shifts every line alike is not a move); where the lean flips one version wins and the other loses.

| lines | n | v4 (injury redistribution scaled) win | v5 (current: median correction) win | paired difference (player-clustered 95% CI) | OVER share v4 (injury redistribution scaled) -> v5 (current: median correction) |
|---|--:|--:|--:|---|---|
| all lines | 6020 | 51.6% | 54.1% | +2.55 pts [+1.24, +3.97] (n=5963) | 65% -> 39% |
| projection moved >= 1% | 0 | | | | |
| projection moved >= 5% | 0 | | | | |
| projection moved >= 10% | 0 | | | | |
| lean flipped by v5 (current: median correction) | 1635 | 45.3% | 54.7% | +9.39 pts [+4.38, +14.02] (n=1618) | 99% -> 1% |
| projection moved < 1% | 6020 | 51.6% | 54.1% | +2.55 pts [+1.20, +3.86] (n=5963) | 65% -> 39% |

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
| — | 2659 | 50.7 | -3.2 |
| lean | 1630 | 50.5 | -3.7 |
| solid | 1144 | 52.9 | 1.0 |
| strong | 480 | 52.4 | 0.0 |
| high | 107 | 53.3 | 1.8 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1156 | 1630 | 50.3 | -3.9 |
| solid | 568 | 1144 | 53.8 | 2.7 |
| strong | 96 | 480 | 45.8 | -12.5 |
| high | 2 | 107 | 50.0 | -4.5 |

**v3 (fitted team volume, full injury boost), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2803 | 49.8 | -4.9 |
| lean | 1566 | 52.2 | -0.3 |
| solid | 1140 | 51.0 | -2.7 |
| strong | 421 | 57.8 | 10.3 |
| high | 90 | 52.2 | -0.3 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1140 | 1566 | 52.8 | 0.9 |
| solid | 542 | 1140 | 51.3 | -2.1 |
| strong | 62 | 421 | 56.5 | 7.8 |
| high | 2 | 90 | 100.0 | 90.9 |

**v4 (injury redistribution scaled), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2823 | 50.1 | -4.4 |
| lean | 1572 | 52.9 | 1.0 |
| solid | 1109 | 51.5 | -1.7 |
| strong | 436 | 57.0 | 8.8 |
| high | 80 | 50.0 | -4.5 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1123 | 1572 | 52.8 | 0.8 |
| solid | 504 | 1109 | 51.8 | -1.1 |
| strong | 62 | 436 | 56.5 | 7.8 |
| high | 1 | 80 | 100.0 | 90.9 |

**v5 (current: median correction), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 2737 | 53.1 | 1.4 |
| lean | 1612 | 54.7 | 4.3 |
| solid | 1176 | 55.7 | 6.4 |
| strong | 426 | 53.8 | 2.7 |
| high | 69 | 56.5 | 7.9 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1080 | 1612 | 54.3 | 3.7 |
| solid | 803 | 1176 | 56.8 | 8.5 |
| strong | 250 | 426 | 55.1 | 5.1 |
| high | 15 | 69 | 73.3 | 40.0 |

## Filters and role agreement

- v1 (original): 6020 rows -> 3228 pass the always-on guard -> 1653 Recommended; role_ratio median 0.94, 66% inside the 0.85-1.20 band
- v2 (WR/TE recalibration): 6020 rows -> 2896 pass the always-on guard -> 1822 Recommended; role_ratio median 1.03, 76% inside the 0.85-1.20 band
- v3 (fitted team volume, full injury boost): 6020 rows -> 2770 pass the always-on guard -> 1746 Recommended; role_ratio median 1.02, 77% inside the 0.85-1.20 band
- v4 (injury redistribution scaled): 6020 rows -> 2742 pass the always-on guard -> 1690 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band
- v5 (current: median correction): 6020 rows -> 2906 pass the always-on guard -> 2148 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band

- OVER share by market, v1 (original): pass TD 55%, pass yds 62%, rec yds 82%, receptions 78%, rush yds 68%
- OVER share by market, v2 (WR/TE recalibration): pass TD 55%, pass yds 62%, rec yds 72%, receptions 56%, rush yds 68%
- OVER share by market, v3 (fitted team volume, full injury boost): pass TD 52%, pass yds 62%, rec yds 76%, receptions 53%, rush yds 67%
- OVER share by market, v4 (injury redistribution scaled): pass TD 52%, pass yds 62%, rec yds 77%, receptions 55%, rush yds 68%
- OVER share by market, v5 (current: median correction): pass TD 43%, pass yds 60%, rec yds 43%, receptions 30%, rush yds 40%
