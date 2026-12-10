# Bet timing: Wednesday prices or closing prices? (pre-registered 2026-12-10, before the Wednesday lines were bought)

**Question.** Should the Recommended Bets rule's UNDERs be bet at Wednesday-afternoon prices, or near kickoff?

**Data.** 2026 weeks 6-12 (100 games). The lines are DraftKings and FanDuel (plus 8 other books, which cost the same) at Wednesday 20:00 UTC: `python -m dfs.historical_lines 2026 6 12 --wednesday`, saved to `data/dfs/props/historical_lines_2026_wednesday.csv`. They are compared with the same games' lines 5 minutes before kickoff (the study's row cache, built from `historical_lines_2026*`). Outcomes come from nflverse box scores. A player who played without a stat counts as 0; a player who did not play is void and removed, as DraftKings does.

**Primary test (same bets, two prices).** This uses the 976 rule bets selected at the close, the screen's rule as it stands, on 2026 weeks 6-12.
- For each bet that DraftKings also listed on Wednesday (same player and market, any line), compute the return of 1 unit at Wednesday's DraftKings line and under price, minus the return at the closing line and price.
- Statistic: the mean of that paired difference per bet, with a 95% bootstrap interval resampling games (2,000 resamples).
- Decision:
  - interval entirely above 0: Wednesday prices are better for the same bets;
  - entirely below 0: closing prices are better;
  - otherwise: no detectable difference, so bet late, because late bets know the injury news.

**Secondary (what a Wednesday bettor would actually pick).** The rule is applied to Wednesday's DraftKings prices:
- price window and line limits;
- the projection's agreement measured against the Wednesday line (the same logged weekly projection);
- the big-underdog override (spread from games.csv, as in the study);
- no teammates-out limit, because Friday's statuses are unknown on Wednesday.

This is compared with the same rule, also without the teammates-out limit, at closing prices: ROI of each, and the difference with a game bootstrap. It compares different bets, so it is descriptive and does not decide alone.

**Descriptive.**
- The share of the closing rule bets that DraftKings listed on Wednesday.
- How often the line moved down, up, or not at all.
- The average move in the no-vig under chance at an unchanged line.
- The Wednesday gain from shopping FanDuel.

There is one decision test, the primary. Nothing else changes the decision.

**What a pass changes.** Only the screen's timing advice, and possibly when the week's pull runs. The rule itself does not change.
