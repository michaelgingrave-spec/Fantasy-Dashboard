# Data Suite projection tests (2026-12-02)

The user asked to go through the FantasyPoints Data Suite, learn its filters, and find a way to improve player
projections. They also asked whether Eli Raridon's rising route share was being accounted for, and whether tuning
by position or by betting market would help. The filters and the data feed are documented in
`matchup_model/data_suite_guide.md`. This file records what was tested and what came out.

Every test is out of sample: fit on earlier data, scored on later data, 95% intervals from resampling whole games
(or team-weeks). Lines are the audit rows (`data/dfs/.cache/best_bets_study_rows.parquet`: DraftKings 2025 closing
lines weeks 5-18, 2026 logged lines weeks 6-12, with results). Intermediate files sit in the git-ignored
`data/dfs/.cache/ds_research/`.

## Verdict

FantasyPoints' own projection and the DraftKings line already hold what the Data Suite tables know. Six new uses of
the data (filters never tried before plus a re-check of route trends) did not improve the projections in a way that
matters. One injury pattern did improve the bet rule, and it shipped:

**Skip a receptions UNDER when teammates listed Out or Doubtful take more than 8% of the team's targets with them**
(`best_bets_study.RULE["max_vac_tgt"]`, `dfs.best_bets.in_rule(..., vac_tgt=)`). `dfs.best_bets` now re-downloads
the nflverse injury report before scoring, so a Saturday pull sees Friday's statuses.

## Results

| # | Idea (script) | Result |
|---|---|---|
| 1 | Rising route share hurts UNDERs? (`route_trend_test.py`) | No. Books move the line with the trend: 2025 the line moved +0.133 SD per SD of trend [+0.112, +0.153], results +0.125, left over -0.007 [-0.051, +0.037]; 2026 left over -0.031 [-0.085, +0.023]. Rule UNDERs on rising-route players won 58.5% (651) vs 56.3% flat (1,869); trend per SD adds +0.6 pts of P(under) [about -1.4, +2.7]. Our projection does not lag it: actual minus our mean -0.040 SD per SD [-0.097, +0.016]. |
| 2 | Tune by position or market? (`segment_test.py`) | No. Fit on 2025, scored on 2026 (3,009 lines), log loss x1000 vs the pooled price fit: market -0.08 [-0.54, +0.40], position -0.02 [-0.06, +0.02], position x market +0.41 [-0.19, +0.98], with own slopes +1.01 [+0.30, +1.71] (overfits). Every cell's UNDER edge was positive both seasons but the ranking did not carry over (correlation -0.13); betting 2025's best cells returned +4.4% in 2026 vs +5.0% for the rest. |
| 3 | Expected TDs (XTD) instead of actual TDs (`td_xtd_rows.py`, `td_xtd_eval.py`; 15,825 player-games 2023-26) | Small gain for WR/TE receiving TDs, none for RBs. Using his XTD per target: 2026 Poisson deviance -9.1 x1000 [-13.0, -5.3], anytime-TD log loss -3.7 [-5.6, -1.7]; 2023-25 -1.1 / -0.4 (each season scored with a scale fitted on the others). RB rushing: +2.9 in 2026, flat before. DK points RMSE 5.840 -> 5.836: nothing for DFS. Not shipped (tiny gain, needs a weekly Data Suite pull to stay current). Side finding: WR/TE TD projections run about 10% high on everyone who played (fitted scales 0.89-0.93); their scale is set for high-usage players on purpose. |
| 4 | DFS: FantasyPoints vs ours vs a blend (`dfs_blend_rows.py`; 2026 weeks 4-12, 2,879 player-games) | FantasyPoints alone is best. RMSE 6.060 vs ours 6.147 (+1.4%), ours before the FP nudge 6.338 (+4.6%), 50/50 average 6.098 (+0.6%), walk-forward blend 6.069 (+0.1%). Errors correlate 0.937, so blending adds nothing. The DFS screens already use FantasyPoints. |
| 5 | Neutral game script (score within 8, quarters 1-3) usage (`neutral_share_test.py`; 32,019 filtered rows pulled from the data feed; 20,149 player-games 2023-26) | Worse. Next-game share RMSE (points x100): WR/TE targets 7.24 all-situation vs 7.85 neutral (7.37 for a 50/50 mix); RB targets 5.68 vs 6.20; RB carries 17.02 vs 18.48. Weight on neutral fitted on 2023-25 = 0.05, worth -0.2% to -0.4% in 2026. Halving the sample adds more noise than garbage time removes. |
| 6 | Boom-or-bust profile vs the UNDER (`skew_test.py`: aDOT, deep share, YAC share, yardage swings, explosive and stuffed-run rates) | Nothing replicates across 22 tests. Stuffed-run rate pointed the same way both seasons for rush yds (+3.2 / +4.5 pts per SD, each interval includes 0): a lead, not an edge. |
| 7 | Tournament ceilings (`ceiling_test.py`; does the profile predict a ceiling game beyond FantasyPoints' projection?) | No. Leave-one-week-out log loss x1000 vs projection only: WR/TE all features +5.4 [+0.4, +10.4], RB +11.3 [+3.7, +18.8] (worse; no single feature helps). The current ceiling (proj x (1 + position CV)) is reached by RB 28%, WR 25%, TE 21% of games. |
| 8 | Teammates out (injury report + trailing target shares) | **Real for receptions.** Price-window receptions UNDERs: 2025 kept 61.5% of 646 (+8.8 pts over the price) vs skipped 57.7% of 272 (+4.9); 2026 kept 62.7% of 415 (+10.0) vs skipped 54.0% of 126 (+0.7). Per 10 points of vacated target share, both seasons: -3.1 pts of P(under) [-6.0, -0.3]; rec yds -0.2, rush yds +0.9 (noise). Our projection is not biased on these players: the book stops shading the over. With the limit, the 2026 rule is 60.5% of 807, +12.3% (was 60.0% of 881, +11.1%; the skipped bets 55.4% of 74, -2.3%). In 2025 the skipped bets still made about +3%, so the limit trades volume for a cleaner list. |

Trial count for this round: about 8 ideas, about 60 sub-tests, all on the same lines. Only #8 cleared a pooled 95%
interval, and it was found while comparing 3 markets. 2025 and 2026 point the same way, but treat 2026 weeks 13+
as its forward test.

## Re-running

From this folder (`python <script>`; `neutral_share_test.py` takes the CSV path as its argument). `td_xtd_rows.py`
and `dfs_blend_rows.py` use 6 worker processes (the PC is also the user's gaming machine: do not raise that).
The neutral-script pull came from the data feed (see the guide, "Getting data to disk"):
`/api/nfl/receiving` (WR,TE,RB,FB) and `/api/nfl/rushing` (QB,RB,WR,TE,FB) with
`splits=week&scoreDiffMin=-8&scoreDiffMax=8&quarter=1,2,3`, 2022-2026, in `regWeeks` batches under the
1,500-row cap.
