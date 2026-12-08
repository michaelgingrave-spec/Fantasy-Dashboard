# Player-specific matchup sensitivity: pre-registration

Written 2026-12-08, BEFORE any test below was run. The script (`player_sensitivity_study.py`) and the report
(`player_sensitivity_report.md`) follow this plan; any deviation is listed in the report under "Deviations".

## Question

Earlier work graded scheme and defensive-efficiency matchups across the whole player population and found nothing
(`matchup_model/matchup_study_verdict.md`, `research/ds_projection_tests/README.md`; individual defenders in
`research/defender_influence_report.md` on branch `claude/player-defensive-influence-test-8zo46w`). The hypothesis
here: a minority of players are genuinely sensitive to the opponent (a WR much worse against man, a deep threat
against two-high shells, a QB against the blitz, an RB against stacked boxes), and averaging over everyone washed
them out. Should the projection be adjusted for SPECIFIC players?

## Eras

- **Selection era: 2022-2024** regular season. Everything that is estimated (slopes, shrinkage, the frozen lists, group
  membership) uses these seasons only. 2021 is used only as history for the first pre-game opponent numbers of 2022.
- **Test era: 2025** regular season (primary) and **2026 weeks 1-13** (replication, only where the data exist).
- **Opponent numbers are pre-game**: the defense's previous 16 games (crossing seasons), weighted by opportunities,
  shrunk toward the league mean with a prior worth 3 average games, then z-scored on the 2022-2024 distribution.

## Players, outcomes and opportunities (one primary outcome each, to limit the number of tests)

| Group | Outcome per opportunity | Opportunity (weight) | Source |
|---|---|---|---|
| WR, TE receiving | receiving yards per route run (YPRR) | routes | Data Suite weekly (receiving man-vs-zone table: routes and YPRR overall and by coverage faced) |
| RB receiving | receiving yards per on-field dropback | on-field dropbacks | nflverse pbp + participation |
| RB rushing | rushing yards per carry, each carry capped at 30 yards | carries (designed runs) | nflverse pbp |
| QB | EPA per dropback (sacks and scrambles included) | dropbacks | nflverse pbp |

## Opponent features

Game level (the defense's pre-game tendency or efficiency; Data Suite weekly team-defense table unless noted):
man rate, two-high rate, blitz rate, pressure rate, average men in the box, EPA per dropback allowed, fantasy points
allowed per game to the player's position (WR / TE / RB), yards per carry allowed (nflverse).

Play level (the coverage the player actually faced on the play or route):
man vs zone, two-high vs single-high (WR/TE from the Data Suite weekly splits; QB from nflverse participation, where
single-high = Cover 0, 1, 3 and two-high = Cover 2, 2-Man, 4, 6; Cover 9 / combo / blown dropped), 5+ rushers vs 4 or
fewer, pressured vs not, 8+ in the box vs 7 or fewer (nflverse participation).

## The tests (82 decision tests in four families; every one counted)

### Family A: does player-to-player variation in sensitivity exist? (35 tests)

Game-level slopes, 25 tests:
- WR (YPRR) x {man, two-high, blitz, pressure, EPA/dropback allowed, WR fantasy points allowed}: 6
- TE (YPRR) x {man, two-high, blitz, pressure, EPA/dropback allowed, TE fantasy points allowed}: 6
- RB receiving x {man, two-high, blitz, pressure, EPA/dropback allowed, RB fantasy points allowed}: 6
- RB rushing (YPC) x {men in the box, yards per carry allowed}: 2
- QB (EPA/dropback) x {man, two-high, blitz, pressure, EPA/dropback allowed}: 5

Play-level gaps (coverage actually faced), 10 tests:
- WR x {man vs zone, two-high vs single-high}: 2; TE x the same: 2; RB receiving x {man vs zone}: 1
- RB rushing x {8+ box vs 7 or fewer}: 1
- QB x {5+ rushers, pressured, man vs zone, two-high vs single-high}: 4

Method. Each player's slope (outcome on the z-scored feature, within player-season, weighted by opportunities) or gap
(outcome vs coverage A minus vs coverage B) is estimated twice on 2022-2024: odd weeks and even weeks. Statistic =
the weighted correlation across players of the two halves (each half centred on the position's common value; weight
= harmonic mean of the player's two half-volumes). Null = **shuffled player labels**: the even-week values are
re-assigned to random players of the same position, 2,000 times; p is one-sided. Minimum volume per half: WR/TE 250
routes, RB receiving 200 dropbacks, RB rushing 100 carries, QB 300 dropbacks; play-level gaps also need 60 in the
smaller category per half. Secondary condition: season-to-season agreement (2022->2023 and 2023->2024 pairs, same
volume per season) must also be positive.

**Pass (Family A)**: Holm-adjusted p < 0.05 across the 35, AND a positive season-to-season correlation.

Reported for every one of the 35 whether or not it passes: players, the SD of true slopes across players (tau, from
the split-half covariance, with a bootstrap interval), reliability of one season and of three seasons of a player's
data, **games a player needs before his own slope reaches reliability 0.5 and 0.7**, and the **smallest tau the data
could detect** at 80% power (at alpha 0.05 and at Holm's first-step alpha 0.05/35).

### Family B: frozen lists of "sensitive" players, tested on 2025 and 2026 (35 tests, one per Family A item)

1. On 2022-2024 only: each eligible player's slope or gap (eligible = WR/TE 500 routes, RB receiving 400 dropbacks,
   RB rushing 200 carries, QB 600 dropbacks; play-level also 120 in the smaller category), shrunk toward the
   position's common value with tau^2 from the split-half covariance (empirical Bayes). If tau^2 <= 0, every player
   shrinks to the common value and the list is empty (the item fails).
2. The list = players whose posterior probability that their slope differs from the common value in the direction of
   their estimate is >= 0.80, at most 20 per item, largest shrunk deviation first. **The lists are written to
   `player_sensitivity_frozen.csv` and committed before any 2025-2026 outcome is read.**
3. On every 2025 game of a listed player: P0 = no-matchup baseline (his outcome per opportunity over his previous 16
   games, shrunk toward the position mean with a prior of 150 routes / 150 dropbacks / 60 carries / 200 QB dropbacks);
   P2 = P0 + his shrunk slope x (this opponent's pre-game feature - his average pre-game feature over the same 16
   games). For a play-level gap the same with the opponent's pre-game rate of that coverage (e.g. man rate) in place
   of the z-scored feature. Delta = opportunity-weighted MSE(P0) - MSE(P2). Also reported: P1 = P0 + the common slope
   only.
4. Null 1: bootstrap over the listed players (2,000), one-sided p for Delta > 0. Null 2: 1,000 random sets of the same
   size from the non-listed eligible players, matched on 2022-2024 volume quintile, each adjusted by its own shrunk
   slope.

**Pass (Family B)**: Holm-adjusted p < 0.05 across the 35, AND the list beats at least 95% of the random sets, AND
Delta >= 0.5% of MSE(P0) (the practical bar), AND Delta > 0 on 2026 for the same frozen list wherever 2026 data exist
for that item.

### Family C: groups defined in advance by role (8 tests, direction fixed now)

Membership from 2022-2024 profiles. Test on 2025 games (2026 replication where possible): opportunity-weighted
regression with player-season fixed effects, the feature, and group x feature; interval by bootstrapping players;
one-sided in the stated direction.

| # | Group | Feature | Hypothesis (group's slope relative to the rest of the position) |
|---|---|---|---|
| C1 | slot WRs (60%+ of routes from the slot) | man rate | lower: slot WRs do relatively better against zone-heavy defenses |
| C2 | deep-threat WRs (aDOT 14+) | two-high rate | lower: two-high shells take away the deep ball |
| C3 | TEs (vs WRs) | man rate | lower: TEs find the soft spots in zone |
| C4 | explosive RBs (top third in 10+ yard run rate) | men in the box | higher: less hurt by stacked boxes |
| C5 | mobile QBs (top third in scramble rate) | pressure rate | higher: less hurt by pressure |
| C6 | quick-release QBs (bottom third in time to throw) | blitz rate | higher: less hurt by the blitz |
| C7 | deep-passing QBs (top third in aDOT) | two-high rate | lower: more hurt by two-high shells |
| C8 | slot WRs | blitz rate | higher: hot routes beat the blitz |

**Pass (Family C)**: Holm-adjusted p < 0.05 across the 8 on 2025, AND the 2022-2024 estimate points the same way.

### Family D: individual defenders with real coverage assignments (4 tests; needs a signed-in Data Suite pull)

Data: `/defense/cornerbacks` and `/defense/shadow-index` (Claude in Chrome, the user's own sign-in, never typed).
- D1. In games where a CB shadowed a WR, does the CB's pre-game coverage quality (yards per coverage snap allowed,
  shrunk) predict the WR's production beyond his baseline? (one-sided, worse CB -> more production)
- D2. WRs whose 2022-2024 history shows a big gap against top-third coverage CBs (frozen list, same rule as Family B):
  does the gap repeat in 2025-2026? (one-sided)
- D3. WR x CB pairs with two or more shadow meetings: does one meeting's residual predict the next, beyond the same
  receiver's unrelated games? (one-sided)
- D4. Is CB coverage quality itself stable (odd vs even weeks)? (one-sided)

**Pass (Family D)**: Holm-adjusted p < 0.05 across the 4. If the pull cannot be made, Family D is reported as not run.

### Priced in? (only for what passes)

For each passing item: on 2026 weeks with a FantasyPoints projection (`data/dfs/projections.week*.csv`) and on the
DraftKings closing lines of 2025-2026 (`data/dfs/.cache/best_bets_study_rows.parquet`), regress (actual - FantasyPoints
projection) and (actual - line) on the adjustment in the stat's units. Not priced in = slope > 0 with a 95% interval
above 0 (Bonferroni across the survivors).

## What would change a projection

An item changes projections for the listed players only if it passes Family B (or a Family C group passes) AND it is
not priced into the FantasyPoints projection or the closing line. Passing Family A alone means "variation exists" but
says nothing about whether it can be found in advance. Every test run, including diagnostics, is listed in the report's
ledger; the 82 above are the decision tests. Bonferroni across all 82 (alpha 0.00061) is also shown for any survivor.
