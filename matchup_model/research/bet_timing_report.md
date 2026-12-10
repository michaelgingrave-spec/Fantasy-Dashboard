# Bet timing: Wednesday prices or closing prices? (2026 weeks 6-12)

<!-- verdict -->
**Verdict: bet close to kickoff, not on Wednesday.**

- **Pre-registered test:** DraftKings listed 590 of the rule's bets on Wednesday. Those bets earned **3.9 points less per bet at Wednesday's prices** than at the close [-7.1, -1.2], so closing prices win.
- **Selection tilt:** part of that margin comes from picking the bets at closing prices. Two checks without that tilt point the same way, but neither is significant on its own:
  - every line listed at both times: -1.4 [-3.1, +0.3];
  - the bets the rule would have picked on Wednesday: -0.7 [-3.0, +1.8]. This check is tilted toward Wednesday, and Wednesday still did not win.
- **Why:** between Wednesday and kickoff the line rose 30% of the time and fell 24% of the time. The market drifts toward the over, so UNDERs get cheaper late.
- **Coverage and injuries:** 39% of the bets the rule ends up picking were not listed at DraftKings on Wednesday afternoon. Only a late bet knows Friday's injury statuses, which the receptions limit needs.
- **What changes:** the Recommended Bets screen says to place the singles close to kickoff, after a fresh Saturday-night or Sunday-morning pull. The rule itself does not change.
- **FanDuel:** shopping still pays on Wednesday, +1.0 point per bet [+0.1, +2.2].
<!-- /verdict -->

Pre-registered in `bet_timing_prereg.md` (committed 8fa5bd8 before the Wednesday lines were bought). Script `matchup_model/research/bet_timing.py`; Wednesday lines `data/dfs/props/historical_lines_2026_wednesday.csv` (Wednesday 20:00 UTC).

## Primary test: the same bets at Wednesday's price vs the closing price

- Rule bets at the close: 976 (971 priced at DraftKings); DraftKings listed 590 of those on Wednesday (61%).
- ROI on those 590: at Wednesday's line and price +11.3%, at the closing line and price +15.2%.
- **Paired difference (Wednesday minus close): -3.92 points of return per bet [-7.07, -1.17] -> closing prices better.**
- Line between Wednesday and the close: went down 23%, unchanged 38%, went up 39%.
- Where the line did not move (223): no-vig under chance 51.7% on Wednesday vs 52.0% at the close.
- By week (points per bet): wk6 -9.6, wk7 -4.4, wk8 -7.0, wk9 -5.4, wk10 -6.1, wk11 -0.7, wk12 +0.3
- By market: rec yds -1.7 (n=307), receptions -4.0 (n=171), rush yds -9.8 (n=112)
- Robustness (descriptive), the price-part rule without the projection: -2.65 [-5.07, -0.43] over 965 bets.

## Bias checks (added after the primary ran; descriptive)

The primary picks its bets on closing prices, and a line that rose by the close is more likely to be picked, which tilts it toward the close. Two checks without that tilt:

- Every DraftKings UNDER listed at both times, no selection (1,644 lines): Wednesday minus close -1.36 points per bet [-3.08, +0.34]; the line went up by the close 30% of the time, down 24%.
- The bets the rule picks on Wednesday prices, settled at both prices (631 bets; this one tilts toward Wednesday): -0.66 [-3.02, +1.83].

## Secondary (descriptive): what a Wednesday bettor would have picked

- The rule on Wednesday's DraftKings prices (no teammates-out limit): 631 bets, ROI +8.5%.
- The same rule at closing prices: 1055 bets, ROI +12.5%; 501 bets are in both.
- Difference -4.0 points [-10.6, +2.6] (different bets: does not decide alone).

## FanDuel shopping on Wednesday (descriptive)

- On 555 of the primary bets with a FanDuel line on Wednesday: FanDuel used on 16%, gain +1.05 points per bet [+0.09, +2.33].

## Notes

- Lines: Wednesday 20:00 UTC (3-4 PM ET) historical snapshot vs 5 minutes before each kickoff. Thursday games are included (Wednesday is before them).
- Outcomes: nflverse box scores; played without a stat = 0 (snap counts), did not play = void (removed).
- 1,873 Wednesday lines in the three markets (1,691 at DraftKings) vs 3,265 closing lines in the study.
