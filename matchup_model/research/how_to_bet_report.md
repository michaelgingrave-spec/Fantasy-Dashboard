# How to take the Recommended Bets

Source: DraftKings and FanDuel closing lines, 2025 weeks 5-18 and 2026 weeks 6-12; script `matchup_model/research/how_to_bet.py`.
The 2025 rows use the rule's price part, because 2025 has no logged projection; this is the edge that held in both seasons, about +5% a single.
The 2026 full rule (+14%) is in-sample: its projection filter was chosen on 2026.
Timing is in `bet_timing_report.md`.

## Verdict

1. **Real money: singles, the same stake on each.**
   - Within the rule, the calibrated chance does not separate winners: corr(chance, win) -0.012, corr(edge, profit) -0.047.
   - Flat stakes returned +13.6%; Kelly-weighted +10.6%; the top 8 a week by chance +3.6%; by edge +18.5% (noisy).
2. **Parlays multiply the per-leg edge, and its uncertainty.**
   - The average rises with legs, but a weekly long ticket loses in most seasons.
   - With no edge, a 7-leg loses about 25% per ticket, against 4% for a single.
3. **Bonus bets: long parlays.** The stake is not returned, so conversion rises with the legs.
4. **Shop FanDuel.** Take FanDuel when it has the same number at a better price, or a higher number at a price inside the rule's window.

## Singles vs parlays (every one-leg-per-game combination of each week; weeks weighted equally; interval resamples weeks)

**2025 price-part rule** (3116 bets, 14 weeks): 1-leg +4.6% [+1.6, +7.8], hits 56.0%; 2-leg +9.2% [+2.6, +16.1], hits 31.3%; 3-leg +13.9% [+3.7, +24.8], hits 17.5%; 5-leg +23.6% [+4.4, +45.0], hits 5.4%; 7-leg +34.0% [+5.1, +66.7], hits 1.7%

**2026 price-part rule** (1724 bets, 7 weeks): 1-leg +6.7% [+3.9, +9.5], hits 57.2%; 2-leg +13.5% [+7.8, +19.2], hits 32.6%; 3-leg +20.3% [+11.3, +29.4], hits 18.6%; 5-leg +33.9% [+17.2, +51.7], hits 5.9%; 7-leg +46.9% [+21.7, +74.0], hits 1.9%

**2026 full rule (in-sample)** (976 bets, 7 weeks): 1-leg +14.6% [+8.8, +20.7], hits 61.6%; 2-leg +31.2% [+17.5, +44.4], hits 37.9%; 3-leg +49.8% [+26.6, +72.1], hits 23.3%; 5-leg +93.7% [+45.3, +141.6], hits 8.7%; 7-leg +145.7% [+69.6, +225.6], hits 3.2%

## A season of each (17 weeks at 10 units a week, real weeks resampled)

**2025 price-part rule**

| Each week | Average | Median | Seasons ahead | Worst 10% |
|---|---|---|---|---|
| 10 x 1-leg at 1u | +8u | +8u | 74% | -8u |
| 5 x 2-leg at 2u | +17u | +18u | 69% | -23u |
| 2 x 3-leg at 5u | +26u | +25u | 58% | -70u |
| 1 x 7-leg at 10u | +65u | -170u | 25% | -170u |

**2026 full rule (in-sample)**

| Each week | Average | Median | Seasons ahead | Worst 10% |
|---|---|---|---|---|
| 10 x 1-leg at 1u | +22u | +22u | 96% | +6u |
| 5 x 2-leg at 2u | +47u | +47u | 93% | +5u |
| 2 x 3-leg at 5u | +76u | +77u | 81% | -19u |
| 1 x 7-leg at 10u | +232u | -170u | 42% | -170u |

## Bonus bets: cash per bonus unit (the stake is not returned)

- 2025 price-part rule: 1-leg 0.49, 2-leg 0.80, 3-leg 0.98, 4-leg 1.10, 5-leg 1.27, 6-leg 1.32, 7-leg 1.37, 8-leg 1.60
- 2026 full rule (in-sample): 1-leg 0.52, 2-leg 0.90, 3-leg 1.20, 4-leg 1.49, 5-leg 1.81, 6-leg 2.06, 7-leg 2.40, 8-leg 2.46
- With no edge at all, legs at -120 and a fair 52.2%: 1-leg 0.43, 4-5 legs about 0.76 (the best), 7-leg 0.72.

## DraftKings vs the better of DraftKings / FanDuel (`dfs.best_bets.bet_at`)

- 2025 price-part rule: 2987 bets with both books. FanDuel had the same number 48% and a higher number 17%, and was used on 39%. ROI +3.4% -> +4.5%; gain +1.09 points per bet [+0.69, +1.54].
- 2026 price-part rule: 1705 bets with both books. FanDuel had the same number 52% and a higher number 15%, and was used on 29%. ROI +6.4% -> +6.9%; gain +0.54 points per bet [+0.18, +1.05].
- 2026 full rule (in-sample): 966 bets with both books. FanDuel had the same number 50% and a higher number 14%, and was used on 28%. ROI +13.4% -> +13.9%; gain +0.49 points per bet [+0.06, +1.10].
