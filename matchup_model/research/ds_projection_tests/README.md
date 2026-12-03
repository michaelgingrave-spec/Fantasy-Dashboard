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

## Round 2 (2026-12-03): game and role context inside the rule (`rule_context_tests.py`)

The user said "continue to improve the model". Six checks were fixed before looking, with one acceptance bar: same direction in both
seasons, the pooled 95% interval excludes 0, and at least 3 points of P(under). The checks were QB change, the player's own Questionable
tag, opponent defenders out, prime time, wind and cold, and the spread, run by market for 40 comparisons. About one pass is expected by
chance.

| Check | Result |
|---|---|
| **Team a 6+ point underdog** | **Passes** for all three markets pooled (+5.9 pts [+2.1, +9.7]) and for rec yds alone (+7.7 [+2.4, +13.1]); same sign in every market and both seasons; dropping any one team leaves +3 to +7 pts; the spread effect survives a team-total control better than team total survives the spread. Price-window UNDERs with no projection filter: 2025 60.9% of 586 (+14.1%), 2026 61.2% of 338 (+14.3%), vs 54.8% / 56.2% for everyone else. In 2026 the projection filter had dropped 162 of these (projection at or over the line) that won 64.8% (+21.5%): our model gives underdog offenses catch-up volume they do not get. All lines, fitted on 2025 and scored on 2026: log loss -0.91 x1000 [-2.92, +1.06] (right direction, same coefficient both seasons, +0.225 / +0.217, not significant). |
| Prime time | Passes for rush yds only (+6.4 [+0.8, +12.0]); pooled +2.6 [-1.1, +6.3]. A single-market pass among 40 looks: a lead, not shipped. |
| QB change / new starter | No (pooled +1.7 [-3.8, +7.2]). |
| Own Questionable | No (pooled -4.0 [-12.1, +4.1]). |
| Opponent secondary / front out | No (front out for rush yds +12.9 [-0.6, +26.3] on 51 bets: watch). |
| Wind 15+ / freezing | 2026 weather is not in the games file, so it can't be judged (2025 rec yds in wind: +16.7 vs +3.3 pts on 138 bets). |

Shipped: **a big underdog does not need the projection to agree** (`RULE["dog_spread"] = -6`; the price window, line limits and
teammates-out limit still apply), plus a `big_dog` term in the win-chance calibration (+0.217). 2026 rule: 61.1% of 976, +13.6%
(was 60.5% of 807, +12.3%); the added bets 63.9% of 169, +19.8%; what the projection still screens out 51.9% of 699, -2.9%. By market,
big-underdog UNDERs with no projection filter: rec yds 62.1% / 58.8%, receptions 63.5% / 67.1%, rush yds 57.1% / 60.0% (2025 / 2026).
`dfs.best_bets` now also re-downloads games.csv before scoring (23% of these bets sit at 6-6.5 points, so a half-point move matters).
Leads, not shipped: pick'em games (|spread| < 2.5) were the weakest bucket in both seasons (+2.9 / +0.9 pts); QB rushing UNDERs in the
price window went 51.4% (2025) and 57.4% (2026).

## Round 3 (2026-12-02): OVERs on big favorites, the mirror of the underdog UNDER (`favorite_over_test.py`)

The user asked whether OVERs on favorites by some spread threshold work the way UNDERs on big underdogs do. Fixed before looking: OVER side,
any price, the 6-point cut as the primary test, cuts 3 / 7 / 10 and a -149..-105 over-price window as extras, 20 comparisons in all. Bar (a):
being favored moves OVER results versus the price (same sign both seasons, pooled 95% interval excludes 0, at least 3 pts). Bar (b), to be a
bet: OVER win rate >= 55% and a profit at the DK price in both seasons.

**No.** Nothing passes either bar. OVERs lose at every spread level in both seasons (all three markets, any price):

| Team spread | 2025 | 2026 |
|---|---|---|
| Underdog 6+ | 40.5% of 1,001, -23.0% | 41.1% of 564, -20.8% |
| Pick'em (< 3) | 45.6% of 1,293, -13.4% | 47.6% of 622, -8.9% |
| Favorite 6-9.5 | 45.8% of 730, -12.3% | 44.8% of 433, -14.5% |
| Favorite 10+ | 48.0% of 375, -9.1% | 49.3% of 211, -5.6% |

Being favored only makes OVERs less bad: pooled effect at 6+ is +1.5 pts [-1.6, +4.7]; at 10+ it is +3.4 [-1.8, +8.6]. That is not enough to
overcome the ~3.5-pt shade every OVER carries plus the vig. Single-season spots that did not repeat: rec yds OVERs on 10+ favorites (2026
58.0% of 88, 2025 47.7% of 155); receptions OVERs on 6+ favorites priced -149..-105 (2025 57.2% of 145, 2026 50.7% of 69). In 2026 (in-sample:
no 2025 projections), OVERs on 6+ favorites where our projection also says over went 51.0% of 245, -4.5%. The rule stays UNDER-only.

## Round 4 (2026-12-02): parlay independence and weather (`parlay_dependence_test.py`, `weather_fill.py`, `weather_test.py`)

The user asked what research could improve the tool, then pointed at datawithbliss.com/weather-data (Tom Bliss's NFL weather archive,
built from Meteostat; its GitHub copy was last updated 2021-10, so no 2025-26). `weather_fill.py` rebuilds the method with the free
Open-Meteo archive (hourly at the stadium over the kickoff hour to +3 h, outdoor or roof-open games; 180 games 2025, 123 in 2026; wind
correlates 0.83 with nflverse's kickoff readings and runs ~1 mph lower) plus the forecast issued about a day before (Open-Meteo
previous-runs API), which is what a Saturday check would see.

**Parlays: different games are independent.** Correlation of rule-UNDER results after the price: different games, same week -0.002
[-0.004, +0.000] (same kickoff window -0.005 [-0.008, -0.002]); same game, same team +0.019 [+0.006, +0.034]; same game, opposite teams
+0.009 [-0.006, +0.025]. Random one-week tickets hit as the product says: 5 legs 5.4% vs 5.6% (ratio 0.96 [0.82, 1.11]), 7 legs ratio
1.01 [0.79, 1.25]. Keep one leg per game; the ticket chances need no correlation term.

**Weather (12 comparisons per version, the same bar as round 2):**
- Rain observed in the game window (0.05+ in): **passes** for all three markets pooled, +7.3 pts [+1.9, +12.8], same both seasons (2025
  62.5% of 112 bets in 12 games, 2026 63.9% of 169 in 18 games); game-level permutation p = 0.022 two-sided. Rec yds +9.6 [+0.7, +18.5],
  rush yds +0.3.
- Wind observed (game-window average >= 12.6 mph, the same share of outdoor games as nflverse's 15+): rec yds +7.5 [-0.7, +15.7]
  (permutation p = 0.038), pooled +4.2 [-2.1, +10.5]; only 6 windy games in 2026.
- Freezing: no 2026 games yet.
- **With the day-before forecast (bet time), nothing passes.** The forecast flagged 14 of the 30 rainy games (plus 9 false alarms;
  rain amounts correlate 0.46); forecast-wet pooled +4.4 [-2.9, +11.7]. Wind forecasts are good (0.84): forecast-windy rec yds +6.6
  [-0.3, +13.6], +6.7 / +6.6 by season; rush yds UNDERs in wind -3.6 (rushing goes up).
Verdict: a real-looking weather effect on receiving UNDERs that a forecast only partly captures. Forward test to register: receiving
UNDERs (rec yds, receptions) in games forecast windy (>= 12.6 mph game-window average) or wet (0.05+ in), weeks 13-18; not shipped.

## Round 5 (2026-12-02): a statistician's agenda, steps 1-5 (`consensus_test.py`, `outcome_dist_test.py`, `partial_pooling_test.py`)

The user asked what modelling research could improve the tool, then said to complete and push steps 1-5. Each step had its ship rule
fixed before looking. Two shipped as features (consensus context, live tracking), one as an engine fix (parlay search), two did not ship.

**1. Multi-book consensus (Kaunitz, Zhong & Kreiner 2017): context only.** Ten books' closing lines, 2026 weeks 6-12
(`python -m dfs.historical_lines 2026 6 12 --multibook`, 3,000 credits; Caesars returned nothing): 3,235 DK props with a result, 6.2
other books per prop, Pinnacle on 2,993. DK's number differs from the others' median on 32.6% of props, but once the others are moved
to DK's number their chance is within 1.0 pt of DK's on average. Rule: into the win chances only if the log-loss gain's 95% interval
excludes 0. Leave-one-week-out log loss x1000 against DK's price alone: + consensus -0.42 [-1.86, +1.18]; + Pinnacle +0.65 [-0.18,
+1.54]; consensus instead of DK -0.73 [-1.81, +0.35]. Rule price-window UNDERs where the others like the UNDER more went 57.0% of
1,060 (+6.2% at DK), the rest 57.5% of 657 (+7.3%). Kaunitz-style bets worth +2% at the consensus chance: 21 in seven weeks, too few.
Ten books cost the same credits as two (verified on the live pull: 42 credits for 14 games x 3 markets), so `dfs.best_bets` now buys
all ten and shows "Other books %" beside each bet. The close is where DK is sharpest; whether the others know more at bet time
(mid-week) is the registered forward check (`dfs.best_bets.FORWARD['consensus']`). Week 13 at Wednesday's pull: the others sat 0.04
pts from DK on average (SD 1.5 pts).

**2. Whole-outcome distributions (GAMLSS-style; `matchup_model/opp/outcome_dist.py`): not shipped.** Receptions as a negative binomial
(variance about 1.4x the mean at every projection level), yards as a hurdle gamma (the zero share and the tail move with the projection),
mean = exp(a + b log projection); maximum likelihood, leave-one-week-out, on 5,289 graded 2026 lines (weeks 1-12). Alone, log loss
x1000: distribution 717.8, the app's normal curve 701.2, the book 689.7 (a coin flip is 693.1); distribution minus app +16.6 [+10.0,
+23.2]. It fixes the app's lean (mean P(under) minus the actual rate -0.2 pts vs the app's -5.8) but is overconfident because it ignores
what the line knows. The gate (the Recommended Bets calibration, DK closing lines 2026 weeks 6-12, leave-one-week-out): in place of
the agree / strong-under terms +1.42 [-1.35, +4.24] (worse), on top of them -0.05 [-1.20, +1.04]. The projection's information is
already in the line, the same lesson as the Benter blend (model weight .28).

**3. Partial pooling of the win chances by position x market (ridge = Gaussian random effect; Efron & Morris 1975): not shipped.**
Penalty 10 by leave-one-week-out; gain against no cells -0.33 [-1.21, +0.57]; across seasons 2025 -> 2026 -0.32 [-1.20, +0.64] but
2026 -> 2025 +0.61 [-0.85, +2.20]; in the 2026 calibration -0.53 [-1.15, +0.11]. The bar was "not worse in either direction": fails.
The worry behind it (big-underdog QB rushing UNDERs over-trusted) is not in the data: QB rushing rule bets won 67.4% of 86 against
57.8% predicted.

**4. Live tracking with confidence sequences: shipped** (screen: Track record -> "Live record since week 13"). Win rate and return per
$1 at the DK price with 95% ranges that stay valid however often they are checked (Robbins' normal mixture; Howard, Ramdas, McAuliffe &
Sekhon 2021), bets in one game treated as correlated 0.03 (measured +0.019 same team, +0.009 opposite teams). Registered rule: confirmed
when the return's range is above 0; stop and re-audit when it is below 0; the 55% bar is met when the win rate's range is above 55%.
Expect "not decided" for weeks 13-18: at about 300 bets the return's range is roughly +-17 pts; a 10-13% edge takes 800+ bets to
confirm. `python -m dfs.best_bets --grade <week>` after each week feeds it.

**5. Exact parlay search: shipped.** Dynamic programming over games on the log of the payout (0.1% steps), keeping the likeliest
combination for every leg count and payout, replaces the beam search that missed better tickets. Checked against brute force (12
random pools x 3 targets x 2 objectives, `dfs/tests/test_best_bets.py`): the highest hit chance is exact (away from the window's
edges), the winnings objectives within 0.1% per leg; under 0.2 s for an 80-leg pool.

**Weather flag and forward check: shipped as context.** `dfs/weather.py`: Open-Meteo forecast at the stadium over the kickoff hour to
+3 h, outdoor games only (domes, closed and retractable roofs get none): windy 12.6+ mph, wet 0.05+ in, freezing 32 F or colder.
Saved with each pull; `python -m dfs.best_bets --weather --push` re-checks it for free (no Odds API credits; lines, picks and tickets
unchanged; commits and pushes only the week file, only when what the screen shows changes), scheduled hourly 10 AM-2 PM ET on Sundays
(Windows Task Scheduler, "Fantasy Model - Sunday weather refresh"; log in `data/dfs/.cache/best_bets/weather_refresh.log`). The
registered check (`FORWARD['weather']`) grades receiving UNDERs in flagged games against the rest after week 18. Wednesday's
forecast for week 13 flags JAX @ CHI, WAS @ TEN and HOU @ PIT (windy and wet) and CIN @ CLE (wet).

## Re-running

From this folder (`python <script>`; `neutral_share_test.py` takes the CSV path as its argument). `td_xtd_rows.py`
and `dfs_blend_rows.py` use 6 worker processes (the PC is also the user's gaming machine: do not raise that).
The neutral-script pull came from the data feed (see the guide, "Getting data to disk"):
`/api/nfl/receiving` (WR,TE,RB,FB) and `/api/nfl/rushing` (QB,RB,WR,TE,FB) with
`splits=week&scoreDiffMin=-8&scoreDiffMax=8&quarter=1,2,3`, 2022-2026, in `regWeeks` batches under the
1,500-row cap.
