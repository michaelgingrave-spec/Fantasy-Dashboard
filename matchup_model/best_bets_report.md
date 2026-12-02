# Recommended Bets: the audit and the rule

Built 2026-12-02 19:58 UTC by `python -m matchup_model.opp.best_bets_study`. Lines are DraftKings closing lines (FanDuel where DraftKings had none). Win rates carry 95% intervals; returns are at the actual DraftKings price of the side bet. Pushes and players who did not play are left out.

## 1. The base rates

- 2025 (weeks 5-18): always UNDER 54.8% of 5,620 [53.5, 56.1], +2.7% at the DK price; always OVER 45.2% of 5,620 [43.9, 46.5], -13.9% at the DK price; the price's own no-vig P(under) averaged 50.4%.
- 2026 (weeks 6-12): always UNDER 54.4% of 3,265 [52.7, 56.1], +1.7% at the DK price; always OVER 45.6% of 3,265 [43.9, 47.3], -12.9% at the DK price; the price's own no-vig P(under) averaged 50.6%.

UNDERs win about 4 points more often than DraftKings' prices imply, in both seasons. That bias is the edge; OVERs lose at the posted prices.

## 2. Do trend, matchup, environment or injuries beat the price?

Fitted on 2025 (5,620 lines), scored on 2026 (3,265 lines, never seen). Log loss x1000, negative = better; 95% intervals resample whole games.

- The price re-calibrated on 2025 (it learns the UNDER tilt) vs the raw price: -2.95 [-6.72, +0.89]
- + recent trend (last 1/3/5 games, season, hit rate, usage and snap trend): +2.72 [-0.96, +6.76] vs the re-calibrated price
- + opponent matchup (allowed to the position vs league): +0.29 [-0.67, +1.26] vs the re-calibrated price
- + game environment (implied team total, spread, dome): +2.94 [-0.00, +6.18] vs the re-calibrated price
- + injuries (teammates out, opponent defenders out, own Questionable): -0.06 [-0.43, +0.33] vs the re-calibrated price
- + FanDuel vs DraftKings number: +0.02 [-0.03, +0.07] vs the re-calibrated price
- + all of them: +5.75 [+0.99, +11.13]

None of the requested factors improves on the closing price out of sample; together they make it worse (they fit 2025's noise). The book already prices recent form, the matchup, the game script and the injury report. They are shown on the screen as context only.

## 3. The UNDER edge by price

- -150 or shorter, 2025: 62.0% of 495 [57.7, 66.2], -1.2% at the DK price
- -150 or shorter, 2026: 60.4% of 328 [55.0, 65.5], -4.6% at the DK price
- -149 to -130, 2025: 64.8% of 438 [60.3, 69.2], +11.4% at the DK price
- -149 to -130, 2026: 61.9% of 273 [56.0, 67.5], +6.4% at the DK price
- -129 to -116, 2025: 57.2% of 584 [53.1, 61.1], +5.1% at the DK price
- -129 to -116, 2026: 56.6% of 431 [51.9, 61.2], +4.0% at the DK price
- -115 to -105, 2025: 53.9% of 3,302 [52.2, 55.6], +2.2% at the DK price
- -115 to -105, 2026: 54.1% of 1,753 [51.7, 56.4], +2.7% at the DK price
- -104 or longer, 2025: 47.1% of 801 [43.6, 50.5], +0.7% at the DK price
- -104 or longer, 2026: 45.2% of 480 [40.8, 49.7], -2.4% at the DK price

Plus-money UNDERs lose; -150 and shorter wins often but not enough to pay the juice. -149 to -105 is positive in both seasons.

## 4. The rule

UNDER only, receptions / receiving yards / rushing yards, DraftKings under price -149 to -105, and the app's projection (median) below the DraftKings line by 0 to 0.5 outcome SDs. Receiving-yard lines under 16 and rushing lines over 50.5 are skipped: UNDERs on those did not beat their prices in either season. That limit was added after looking at both seasons, so it is not independently tested.

- Price part alone (with the line limits), 2025: 55.9% of 3,116 [54.2, 57.7], +4.5% at the DK price; without the line limits 55.4% of 4,324 [53.9, 56.9], +3.5% at the DK price
- Price part alone (with the line limits), 2026: 57.2% of 1,724 [54.8, 59.5], +6.6% at the DK price; without the line limits 55.4% of 2,457 [53.4, 57.3], +3.3% at the DK price

### 4b. Teammates out (added 2026-12-02)

Receptions UNDERs in the price window, split by the share of the team's targets that teammates listed Out or Doubtful take with them (over 8% = skipped). The cut-off was read off 2025 (anything from 5% to 12% gives the same split there) and 2026 repeated the direction. Receiving and rushing yards UNDERs show no such drop (logistic per 10 points of vacated share: receptions -3.1 pts of P(under) [-6.0, -0.3] over both seasons; rec yds -0.2, rush yds +0.9, both inside noise). Our projection is not biased on these players; the book simply stops shading the over when a teammate is out.

- 2025: kept 61.5% of 646 [57.6, 65.1], +10.0% at the DK price (+8.8 pts over the price); skipped 57.7% of 272 [51.8, 63.4], +3.0% at the DK price (+4.9 pts)
- 2026: kept 62.7% of 415 [57.9, 67.2], +12.1% at the DK price (+10.0 pts over the price); skipped 54.0% of 126 [45.3, 62.4], -4.4% at the DK price (+0.7 pts)

- With the projection filter, 2026 weeks 6-12: 60.5% of 807 [57.1, 63.8], +12.3% at the DK price (without the line limits 58.8% of 978 [55.7, 61.8], +9.5% at the DK price; without the teammates-out limit 60.0% of 881 [56.8, 63.2], +11.1% at the DK price; the bets it skips 55.4% of 74 [44.1, 66.2], -2.3% at the DK price)
  - v4 weeks 6-9: 61.7% of 329 [56.3, 66.8], +14.2% at the DK price; v5 weeks 10-12: 59.6% of 478 [55.2, 63.9], +11.0% at the DK price
  - same price window where the projection disagrees: 54.3% of 868 [50.9, 57.6], +1.5% at the DK price
  - week by week: wk6 62% (74); wk7 66% (89); wk8 53% (87); wk9 66% (79); wk10 61% (158); wk11 59% (142); wk12 58% (178)
  - by market: rec yds 56.6% of 412 [51.7, 61.3], +7.0% at the DK price; receptions 65.5% of 229 [59.1, 71.4], +16.6% at the DK price; rush yds 63.3% of 166 [55.7, 70.2], +19.7% at the DK price

The projection filter was chosen on 2026 itself (2025 has no logged projections), so it has no fully independent check yet: weeks 13+ are the forward test. The price part is checked across two seasons.

## 5. The win chance shown per bet

P(under) = logistic(const + a*logit(DraftKings no-vig P(under)) + b*[projection agrees] + ...), fitted on the 2026 lines with the app's projection; leave-one-week-out log loss 0.68422. Coefficients: const +0.055, x_mkt +0.933, agree +0.230, strong_under -0.396, m_rec +0.003, m_rush +0.031.

Rule bets by the leave-one-week-out probability: 55-58%: 60.1% of 459 [55.6, 64.5], +14.0% at the DK price (mean shown 57.0%); 58-61%: 58.7% of 276 [52.8, 64.3], +8.0% at the DK price (mean shown 59.1%); 61+%: 69.4% of 72 [58.0, 78.9], +18.2% at the DK price (mean shown 62.1%)

## 6. Parlays

Legs on different games, so DraftKings prices them as the product of the legs and they are close to independent. Hit chance = the product of the legs' probabilities. At ~58% a leg, two legs hit about a third of the time and six about one time in 25-30.

