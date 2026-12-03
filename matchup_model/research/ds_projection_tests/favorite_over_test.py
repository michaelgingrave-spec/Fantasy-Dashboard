"""Round 3 (2026-12-02): the mirror of the big-underdog UNDER.  Do OVERs on players whose team is a big FAVORITE beat their price?

The user asked: "Are there any signals for over bets on favorites by a certain threshold like unders".

Fixed before looking:
  rows      the audit's DK lines with results (2025 closing weeks 5-18, 2026 logged weeks 6-12), rec yds / receptions / rush yds, any price
  side      OVER: win = the result went over the line (pushes dropped), fair chance = 1 - DK no-vig P(under), ROI at the DK over price
  primary   the player's team favored by 6+ (the same cut as the underdog rule), per market and pooled
  bar       (a) the favorite flag moves OVER results versus the price: same sign both seasons, pooled 95% interval excludes 0, at least 3 pts;
            (b) and, to be a bet: OVER win rate >= 55% and a profit at the DK price in BOTH seasons
  also      every cut 3 / 6 / 7 / 10 points, a -149..-105 over-price window (the UNDER rule's window mirrored), RB vs QB rushing, and the 2026
            lines where our projection is over the line (2026 only: no 2025 projections, so in-sample)
Every comparison is printed so the trial count is visible.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 240)
pd.set_option("display.float_format", lambda v: f"{v:,.1f}")
R = pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet")
R = R[R.market.isin(S.CORE) & R.p_under_mkt.notna() & R.under_win.notna() & R.over_price.notna()].copy()
R["win"] = 1.0 - R.under_win.astype(float)
R["fair"] = 1.0 - R.p_under_mkt
R["dec_o"] = R.over_price.map(S.dec)
R["grp"] = np.where(R.market == "rush yds", np.where(R.pos == "QB", "rush yds QB", "rush yds RB/WR"), R.market)
print("rows with a spread:", R.spread_fav.notna().mean().round(3), " by season:", R.groupby("season").size().to_dict())
R = R[R.spread_fav.notna()].copy()


def logit_fit(Xm, y, groups):
    Xm = np.asarray(Xm, float); y = np.asarray(y, float)
    b = np.zeros(Xm.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-Xm @ b))
        st = np.linalg.solve(Xm.T @ (Xm * (p * (1 - p))[:, None]), Xm.T @ (y - p))
        b += st
        if np.abs(st).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-Xm @ b))
    Gm = pd.DataFrame(Xm * (y - p)[:, None]).groupby(np.asarray(groups)).sum().to_numpy()
    Hi = np.linalg.inv(Xm.T @ (Xm * (p * (1 - p))[:, None]))
    return b, np.sqrt(np.diag(Hi @ (Gm.T @ Gm) @ Hi)), float((p * (1 - p)).mean())


def line(x):
    if not len(x):
        return dict(n=0)
    lo, hi = S.wilson(int(x.win.sum()), len(x))
    return dict(n=len(x), win=100 * x.win.mean(), ci=f"{100 * lo:.0f}-{100 * hi:.0f}", fair=100 * x.fair.mean(),
                edge=100 * (x.win.mean() - x.fair.mean()), roi=100 * ((x.win * x.dec_o).mean() - 1))


# 1. OVER results by the player's team spread (all prices)
B = pd.cut(R.spread_fav, [-99, -6.01, -2.99, 2.99, 5.99, 9.99, 99],
           labels=["dog 6+", "dog 3-5.5", "pick'em (<3)", "fav 3-5.5", "fav 6-9.5", "fav 10+"])
rows = []
for s in (2025, 2026, "both"):
    for b in B.cat.categories:
        x = R[(B == b) & ((R.season == s) if s != "both" else True)]
        rows.append(dict(season=s, spread=b, **line(x)))
print("\n1. OVERs by team spread, all three markets, any price (edge = OVER win % minus the price's fair %)")
print(pd.DataFrame(rows).to_string(index=False))

# 2. the pre-registered test and the threshold sweep, per market group
out = []
for cut in (3, 6, 7, 10):
    R["fav"] = (R.spread_fav >= cut).astype(float)
    for m in ["rec yds", "receptions", "rush yds RB/WR", "rush yds QB", "all three"]:
        x = R if m == "all three" else R[R.grp == m]
        row = dict(cut=cut, market=m)
        for s in (2025, 2026):
            z = x[x.season == s]
            on, off = z[z.fav == 1], z[z.fav == 0]
            row[f"n_{s}"] = len(on)
            row[f"win_{s}"] = 100 * on.win.mean() if len(on) else np.nan
            row[f"edge_{s}"] = 100 * (on.win.mean() - on.fair.mean()) if len(on) else np.nan
            row[f"roi_{s}"] = 100 * ((on.win * on.dec_o).mean() - 1) if len(on) else np.nan
            row[f"rel_{s}"] = row[f"edge_{s}"] - 100 * (off.win.mean() - off.fair.mean()) if len(off) and len(on) else np.nan
        if x.fav.sum() >= 30 and (x.fav == 0).sum() >= 30:
            p = x.fair.clip(.02, .98)
            cols = [np.ones(len(x)), np.log(p / (1 - p)), x.fav]
            if m == "all three":
                cols += [(x.market == "receptions").astype(float), (x.market == "rush yds").astype(float)]
            b, se, k = logit_fit(np.column_stack(cols), x.win, x.event_id)
            row.update(pts=100 * k * b[2], lo=100 * k * (b[2] - 1.96 * se[2]), hi=100 * k * (b[2] + 1.96 * se[2]))
            row["moves"] = bool(np.sign(row["rel_2025"]) == np.sign(row["rel_2026"]) and (row["lo"] > 0 or row["hi"] < 0) and abs(row["pts"]) >= 3)
            row["bet"] = bool(row["win_2025"] >= 55 and row["win_2026"] >= 55 and row["roi_2025"] > 0 and row["roi_2026"] > 0)
        out.append(row)
O = pd.DataFrame(out)
print("\n2. OVERs on teams favored by >= cut.  win/edge/roi = those OVERs; rel = their edge minus everyone else's; pts [lo, hi] = pooled effect of")
print("   being favored on OVER results at the same price (games resampled).  moves = bar (a); bet = bar (b)")
print(O.to_string(index=False))
print("comparisons:", int(O.pts.notna().sum()), "  passing (a):", O[O.moves == True][["cut", "market", "pts", "lo", "hi"]].to_string(index=False),
      "  passing (b):", O[O.bet == True][["cut", "market"]].to_string(index=False))

# 3. the UNDER rule's price window, mirrored onto the over price (-149..-105), favorites 6+
W = R[R.over_price.between(-149, -105) & (R.spread_fav >= 6)]
rows = [dict(season=s, market=m, **line(W[(W.season == s) & ((W.grp == m) if m != "all" else True)]))
        for s in (2025, 2026) for m in ["rec yds", "receptions", "rush yds RB/WR", "rush yds QB", "all"]]
print("\n3. OVERs on 6+ point favorites priced -149..-105 on the over")
print(pd.DataFrame(rows).to_string(index=False))

# 4. 2026 only: our projection agrees with the OVER (median 0-0.5 SD over the line), favorites 6+ vs everyone
M = S.attach_model(pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet"))
M = M[M.market.isin(S.CORE) & M.under_win.notna() & M.over_price.notna() & M.spread_fav.notna()].copy()
M["win"] = 1.0 - M.under_win.astype(float); M["fair"] = 1.0 - M.p_under_mkt; M["dec_o"] = M.over_price.map(S.dec)
agree = (M.z_model > 0) & (M.z_model <= 0.5)
rows = [dict(group=g, **line(M[f])) for g, f in [("projection agrees with OVER, fav 6+", agree & (M.spread_fav >= 6)),
                                                    ("projection agrees with OVER, everyone else", agree & (M.spread_fav < 6)),
                                                    ("projection > 0.5 SD over, fav 6+", (M.z_model > 0.5) & (M.spread_fav >= 6)),
                                                    ("all 2026 OVERs", M.z_model.notna())]]
print("\n4. 2026 (in-sample: no 2025 projections), OVERs by our projection")
print(pd.DataFrame(rows).to_string(index=False))
O.to_csv(ROOT / "data" / "dfs" / ".cache" / "ds_research" / "favorite_over_test.csv", index=False)
