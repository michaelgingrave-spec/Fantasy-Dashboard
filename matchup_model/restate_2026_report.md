# Production-pipeline exam: model versions on the 2026 graded lines

7046 graded lines, weeks 1-14, run through `dfs.props.edges_from_raw` under each version: v1 (original); v2 (WR/TE recalibration); v3 (fitted team volume, full injury boost); v4 (injury redistribution scaled); v5 (current: median correction). Every constant of v1-v3 was fixed from 2023-25 box scores; nothing there was fitted on 2026. v4's injury scales (`INJ_REDIST`) were fitted on 2022-26 box scores, of which 2026 is a small share (`injury_absorption_report.md` lists the fit with each season left out, 2026 included), so v4's lift on these lines is not a clean out-of-sample test. v5's median factors (`median_cal.py`) are learned for each week from the graded lines of the weeks before it, so they never see the week they are applied to, but the rule was chosen after looking at weeks 1-8: week 9 onward is the clean test. ROI is at a flat -110 (prices are not stored per line).

**Harness check** -- v1 (original) reproduces what the screen stored when the lines were pulled: our proj within 0.15 on 43% of rows, same lean 78%, same tier 56%, role_ratio within .02 57% (the rest is injury / data drift since the pull).

## Win rate of the leans

| lines | bets | win | ROI at -110 | OVER share | OVER win | UNDER win |
|---|--:|--:|--:|--:|--:|--:|
| all markets, v1 (original) | 6976 | 49.5% | -5.6% | 76% | 48.2% | 53.4% |
| all markets, v2 (WR/TE recalibration) | 6976 | 51.2% | -2.3% | 64% | 49.2% | 54.7% |
| all markets, v3 (fitted team volume, full injury boost) | 6976 | 51.3% | -2.0% | 65% | 49.4% | 55.0% |
| all markets, v4 (injury redistribution scaled) | 6976 | 51.8% | -1.2% | 66% | 49.7% | 55.7% |
| all markets, v5 (current: median correction) | 6976 | 54.0% | +3.0% | 39% | 52.3% | 55.0% |
| receiving (rec yds + receptions), v1 (original) | 5025 | 49.5% | -5.5% | 81% | 48.3% | 54.5% |
| receiving (rec yds + receptions), v2 (WR/TE recalibration) | 5025 | 51.9% | -1.0% | 65% | 49.7% | 55.8% |
| receiving (rec yds + receptions), v3 (fitted team volume, full injury boost) | 5025 | 51.7% | -1.3% | 65% | 49.6% | 55.7% |
| receiving (rec yds + receptions), v4 (injury redistribution scaled) | 5025 | 52.2% | -0.3% | 67% | 50.0% | 56.7% |
| receiving (rec yds + receptions), v5 (current: median correction) | 5025 | 54.1% | +3.3% | 36% | 52.6% | 55.0% |
| rec yds, v1 (original) | 2538 | 50.5% | -3.6% | 83% | 49.4% | 56.0% |
| rec yds, v2 (WR/TE recalibration) | 2538 | 51.3% | -2.1% | 72% | 49.8% | 55.1% |
| rec yds, v3 (fitted team volume, full injury boost) | 2538 | 50.7% | -3.2% | 77% | 49.5% | 54.9% |
| rec yds, v4 (injury redistribution scaled) | 2538 | 51.0% | -2.7% | 78% | 49.6% | 55.8% |
| rec yds, v5 (current: median correction) | 2538 | 53.0% | +1.1% | 43% | 51.6% | 54.0% |
| receptions, v1 (original) | 2487 | 48.5% | -7.4% | 78% | 47.1% | 53.4% |
| receptions, v2 (WR/TE recalibration) | 2487 | 52.5% | +0.2% | 57% | 49.5% | 56.3% |
| receptions, v3 (fitted team volume, full injury boost) | 2487 | 52.7% | +0.6% | 54% | 49.7% | 56.2% |
| receptions, v4 (injury redistribution scaled) | 2487 | 53.4% | +2.0% | 55% | 50.4% | 57.2% |
| receptions, v5 (current: median correction) | 2487 | 55.3% | +5.6% | 29% | 54.0% | 55.9% |
| rush yds, v1 (original) | 1154 | 46.4% | -11.3% | 69% | 44.2% | 51.2% |
| rush yds, v2 (WR/TE recalibration) | 1154 | 46.4% | -11.3% | 69% | 44.2% | 51.2% |
| rush yds, v3 (fitted team volume, full injury boost) | 1154 | 47.2% | -9.8% | 67% | 44.7% | 52.4% |
| rush yds, v4 (injury redistribution scaled) | 1154 | 47.6% | -9.2% | 68% | 45.0% | 53.0% |
| rush yds, v5 (current: median correction) | 1154 | 51.9% | -0.9% | 39% | 46.9% | 55.1% |
| pass yds, v1 (original) | 396 | 48.0% | -8.4% | 63% | 52.8% | 39.9% |
| pass yds, v2 (WR/TE recalibration) | 396 | 48.0% | -8.4% | 63% | 52.8% | 39.9% |
| pass yds, v3 (fitted team volume, full injury boost) | 396 | 50.0% | -4.5% | 63% | 54.4% | 42.6% |
| pass yds, v4 (injury redistribution scaled) | 396 | 50.0% | -4.5% | 63% | 54.4% | 42.6% |
| pass yds, v5 (current: median correction) | 396 | 52.3% | -0.2% | 61% | 56.4% | 45.8% |
| pass TD, v1 (original) | 397 | 59.4% | +13.5% | 54% | 56.8% | 62.5% |
| pass TD, v2 (WR/TE recalibration) | 397 | 59.4% | +13.5% | 54% | 56.8% | 62.5% |
| pass TD, v3 (fitted team volume, full injury boost) | 397 | 59.9% | +14.4% | 52% | 57.6% | 62.5% |
| pass TD, v4 (injury redistribution scaled) | 397 | 59.9% | +14.4% | 52% | 57.6% | 62.5% |
| pass TD, v5 (current: median correction) | 397 | 59.2% | +13.0% | 42% | 58.3% | 59.8% |

## Paired difference (v5 (current: median correction) minus each earlier version), same lines, player-clustered 95% CI

- vs v1 (original), all markets: **+4.49 pts** (CI +2.74 to +6.25, n=6976)
- vs v1 (original), receiving markets: **+4.64 pts** (CI +2.47 to +6.71, n=5025)
- vs v1 (original), rush yds: **+5.46 pts** (CI +2.27 to +8.58, n=1154)
- vs v2 (WR/TE recalibration), all markets: **+2.78 pts** (CI +1.34 to +4.23, n=6976)
- vs v2 (WR/TE recalibration), receiving markets: **+2.27 pts** (CI +0.56 to +4.03, n=5025)
- vs v2 (WR/TE recalibration), rush yds: **+5.46 pts** (CI +2.17 to +8.54, n=1154)
- vs v3 (fitted team volume, full injury boost), all markets: **+2.61 pts** (CI +1.28 to +3.88, n=6976)
- vs v3 (fitted team volume, full injury boost), receiving markets: **+2.43 pts** (CI +0.87 to +4.10, n=5025)
- vs v3 (fitted team volume, full injury boost), rush yds: **+4.68 pts** (CI +2.08 to +7.22, n=1154)
- vs v4 (injury redistribution scaled), all markets: **+2.19 pts** (CI +0.80 to +3.53, n=6976)
- vs v4 (injury redistribution scaled), receiving markets: **+1.93 pts** (CI +0.29 to +3.54, n=5025)
- vs v4 (injury redistribution scaled), rush yds: **+4.33 pts** (CI +1.76 to +6.91, n=1154)

Win % on receiving markets by week:

| week | v1 (original) | v2 (WR/TE recalibration) | v3 (fitted team volume, full injury boost) | v4 (injury redistribution scaled) | v5 (current: median correction) | lines |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 52.6% | 55.4% | 51.2% | 53.0% | 53.0% | 285 |
| 2 | 47.2% | 46.9% | 49.9% | 50.1% | 50.1% | 346 |
| 3 | 48.2% | 53.2% | 52.6% | 55.2% | 53.8% | 360 |
| 4 | 55.8% | 56.5% | 56.0% | 56.5% | 54.5% | 397 |
| 5 | 47.6% | 50.4% | 50.4% | 50.1% | 53.0% | 359 |
| 6 | 51.0% | 53.2% | 52.4% | 52.7% | 53.2% | 363 |
| 7 | 44.7% | 49.3% | 52.4% | 53.9% | 59.7% | 351 |
| 8 | 49.0% | 51.3% | 51.3% | 50.1% | 58.0% | 359 |
| 9 | 54.1% | 56.3% | 55.2% | 55.7% | 55.7% | 379 |
| 10 | 41.6% | 45.9% | 46.5% | 45.7% | 54.6% | 368 |
| 11 | 49.9% | 52.5% | 49.6% | 49.0% | 53.1% | 345 |
| 12 | 45.0% | 48.8% | 49.0% | 49.0% | 51.4% | 424 |
| 13 | 53.4% | 55.9% | 55.4% | 56.5% | 55.1% | 356 |
| 14 | 53.3% | 50.9% | 51.7% | 53.3% | 52.7% | 392 |

## Where v5 (current: median correction) differs from v4 (injury redistribution scaled)

Lines picked by what the model did, not by how they turned out. `moved` is the change in our projection relative to the typical change for that market (so a recalibration that shifts every line alike is not a move); where the lean flips one version wins and the other loses.

| lines | n | v4 (injury redistribution scaled) win | v5 (current: median correction) win | paired difference (player-clustered 95% CI) | OVER share v4 (injury redistribution scaled) -> v5 (current: median correction) |
|---|--:|--:|--:|---|---|
| all lines | 7046 | 51.8% | 54.0% | +2.19 pts [+0.91, +3.48] (n=6976) | 66% -> 38% |
| projection moved >= 1% | 0 | | | | |
| projection moved >= 5% | 0 | | | | |
| projection moved >= 10% | 0 | | | | |
| lean flipped by v5 (current: median correction) | 1986 | 46.1% | 53.9% | +7.79 pts [+3.12, +12.40] (n=1965) | 99% -> 1% |
| projection moved < 1% | 7046 | 51.8% | 54.0% | +2.19 pts [+0.87, +3.51] (n=6976) | 66% -> 38% |

## Tier tables (all graded lines, win % and ROI at -110)

Break-even win % by tier at the usual price: lean 52.4, solid 53.0, strong 53.7, high 55.4.

**As stored (what the screen showed)**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3139 | 50.5 | -3.5 |
| lean | 1748 | 53.3 | 1.7 |
| solid | 1325 | 53.6 | 2.3 |
| strong | 667 | 53.3 | 1.7 |
| high | 167 | 50.9 | -2.8 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1140 | 1748 | 52.8 | 0.9 |
| solid | 664 | 1325 | 55.8 | 6.4 |
| strong | 158 | 667 | 48.7 | -7.0 |
| high | 2 | 167 | 50.0 | -4.5 |

**v2 (WR/TE recalibration), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3089 | 50.2 | -4.1 |
| lean | 1879 | 51.0 | -2.6 |
| solid | 1353 | 52.9 | 0.9 |
| strong | 594 | 52.2 | -0.4 |
| high | 131 | 53.5 | 2.1 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1333 | 1879 | 51.0 | -2.6 |
| solid | 652 | 1353 | 53.6 | 2.4 |
| strong | 121 | 594 | 43.0 | -18.0 |
| high | 2 | 131 | 50.0 | -4.5 |

**v3 (fitted team volume, full injury boost), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3225 | 49.8 | -4.8 |
| lean | 1826 | 52.0 | -0.7 |
| solid | 1371 | 52.1 | -0.6 |
| strong | 516 | 55.7 | 6.3 |
| high | 108 | 55.6 | 6.1 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1330 | 1826 | 52.6 | 0.3 |
| solid | 636 | 1371 | 51.9 | -0.9 |
| strong | 79 | 516 | 53.2 | 1.5 |
| high | 2 | 108 | 100.0 | 90.9 |

**v4 (injury redistribution scaled), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3256 | 50.1 | -4.3 |
| lean | 1826 | 52.8 | 0.7 |
| solid | 1341 | 52.9 | 1.1 |
| strong | 530 | 55.6 | 6.1 |
| high | 93 | 51.6 | -1.5 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1310 | 1826 | 53.0 | 1.2 |
| solid | 595 | 1341 | 53.3 | 1.7 |
| strong | 76 | 530 | 55.3 | 5.5 |
| high | 1 | 93 | 100.0 | 90.9 |

**v5 (current: median correction), restated**

All bets:

| conf | n | win% | ROI@-110% |
|---|---|---|---|
| — | 3224 | 53.0 | 1.1 |
| lean | 1891 | 54.5 | 4.0 |
| solid | 1358 | 55.8 | 6.6 |
| strong | 495 | 52.9 | 0.9 |
| high | 78 | 56.4 | 7.7 |

Recommended only:

| conf | n | of all | win% | ROI@-110% |
|---|---|---|---|---|
| lean | 1254 | 1891 | 54.1 | 3.2 |
| solid | 917 | 1358 | 57.1 | 8.9 |
| strong | 292 | 495 | 52.9 | 1.1 |
| high | 16 | 78 | 68.8 | 31.2 |

## Filters and role agreement

- v1 (original): 7046 rows -> 3777 pass the always-on guard -> 1894 Recommended; role_ratio median 0.94, 66% inside the 0.85-1.20 band
- v2 (WR/TE recalibration): 7046 rows -> 3403 pass the always-on guard -> 2108 Recommended; role_ratio median 1.03, 76% inside the 0.85-1.20 band
- v3 (fitted team volume, full injury boost): 7046 rows -> 3284 pass the always-on guard -> 2047 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band
- v4 (injury redistribution scaled): 7046 rows -> 3246 pass the always-on guard -> 1982 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band
- v5 (current: median correction): 7046 rows -> 3367 pass the always-on guard -> 2479 Recommended; role_ratio median 1.02, 76% inside the 0.85-1.20 band

- OVER share by market, v1 (original): pass TD 53%, pass yds 62%, rec yds 83%, receptions 78%, rush yds 69%
- OVER share by market, v2 (WR/TE recalibration): pass TD 53%, pass yds 62%, rec yds 73%, receptions 57%, rush yds 69%
- OVER share by market, v3 (fitted team volume, full injury boost): pass TD 51%, pass yds 62%, rec yds 77%, receptions 54%, rush yds 67%
- OVER share by market, v4 (injury redistribution scaled): pass TD 51%, pass yds 62%, rec yds 78%, receptions 55%, rush yds 68%
- OVER share by market, v5 (current: median correction): pass TD 42%, pass yds 60%, rec yds 43%, receptions 29%, rush yds 39%
