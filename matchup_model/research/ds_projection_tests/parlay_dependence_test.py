"""Round 4 (2026-12-02): do the rule's UNDERs in DIFFERENT games of the same week win together more often than independence says?

Why it matters: DraftKings prices a parlay of different games as the plain product of the leg prices, and our tickets' hit chances assume
independence too. A shared week or kickoff-window shock (scoring environment, weather fronts, officiating) would make all-UNDER tickets hit
more often than the product says (positive correlation) or less often (negative).

Fixed before looking:
  rows   the audit's DK lines with results, inside the rule's price part (price window, line limits, teammates-out limit; no projection
         filter, because 2025 has no projections), both seasons
  model  p_i = logistic(a + b*logit(DK no-vig P(under)) + market + season), residual z_i = (win_i - p_i) / sqrt(p_i (1 - p_i))
  stat   the average z_i * z_j over pairs = their correlation, by pair type: same game same team, same game opposite teams, different games
         same kickoff window, different games other windows (same week); 95% intervals by resampling whole weeks
  bar    the cross-game correlation's interval excludes 0 and both seasons point the same way; then translate it into the parlay hit chance
Also a direct check: random 2- / 5- / 7-leg tickets (one leg per game, legs from one week) vs the product of their p_i.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S

R = pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet")
R = R[R.market.isin(S.CORE) & R.p_under_mkt.notna() & R.under_win.notna()].copy()
R = R[S.in_rule(R, need_model=False)].copy()
G = pd.read_csv(ROOT / "data" / "dfs" / "nflverse" / "games.csv")
G = G[G.season.isin([2025, 2026])].copy()
G["home_ab"] = G.home_team.map(S.canon)
G["window"] = G.gameday.astype(str) + " " + G.gametime.astype(str)
R = R.merge(G[["season", "week", "home_ab", "window"]], on=["season", "week", "home_ab"], how="left")
print("rows", len(R), " with a kickoff window", R.window.notna().mean().round(3), " weeks", R.groupby("season").week.nunique().to_dict())

# calibrated probabilities (fit on all rows: this test is about the residuals' dependence, not the level)
p = R.p_under_mkt.clip(.02, .98)
X = np.column_stack([np.ones(len(R)), np.log(p / (1 - p)), (R.market == "receptions"), (R.market == "rush yds"), (R.season == 2026)]).astype(float)
y = R.under_win.to_numpy(float)
b = np.zeros(X.shape[1])
for _ in range(50):
    q = 1 / (1 + np.exp(-X @ b))
    b += np.linalg.solve(X.T @ (X * (q * (1 - q))[:, None]), X.T @ (y - q))
R["p"] = 1 / (1 + np.exp(-X @ b))
R["z"] = (y - R.p) / np.sqrt(R.p * (1 - R.p))
R["wk"] = R.season.astype(str) + "-" + R.week.astype(str).str.zfill(2)


def pair_sums(df, key):
    g = df.groupby(key).z.agg(["sum", "count"])
    sq = df.groupby(key).z.apply(lambda s: (s ** 2).sum())
    return float(((g["sum"] ** 2 - sq) / 2).sum()), float((g["count"] * (g["count"] - 1) / 2).sum())


def corr_by_type(df):
    s_wk, n_wk = pair_sums(df, ["wk"])
    s_win, n_win = pair_sums(df, ["wk", "window"])
    s_game, n_game = pair_sums(df, ["wk", "event_id"])
    s_team, n_team = pair_sums(df, ["wk", "event_id", "team"])
    return {"same game, same team": (s_team / n_team, n_team),
            "same game, opposite teams": ((s_game - s_team) / (n_game - n_team), n_game - n_team),
            "different games, same kickoff window": ((s_win - s_game) / (n_win - n_game), n_win - n_game),
            "different games, other windows": ((s_wk - s_win) / (n_wk - n_win), n_wk - n_win),
            "different games, any window": ((s_wk - s_game) / (n_wk - n_game), n_wk - n_game)}


def boot(df, reps=2000, seed=11):
    rng = np.random.default_rng(seed)
    weeks = df.wk.unique()
    parts = {w: d for w, d in df.groupby("wk")}
    est = corr_by_type(df)
    draws = {k: [] for k in est}
    for _ in range(reps):
        pick = rng.choice(weeks, len(weeks))
        bd = pd.concat([parts[w].assign(wk=f"{w}#{i}") for i, w in enumerate(pick)])
        for k, (v, _) in corr_by_type(bd).items():
            draws[k].append(v)
    return {k: (est[k][0], np.percentile(draws[k], 2.5), np.percentile(draws[k], 97.5), est[k][1]) for k in est}


rows = []
for s in (2025, 2026, "both"):
    df = R if s == "both" else R[R.season == s]
    for k, (v, lo, hi, n) in boot(df, reps=500 if s != "both" else 2000).items():
        rows.append(dict(season=s, pairs=k, corr=v, lo=lo, hi=hi, n_pairs=int(n)))
T = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\ncorrelation of rule UNDER results (after the price), by pair type; 95% interval from resampling weeks")
print(T.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

# direct check: random one-week tickets, one leg per game
rng = np.random.default_rng(5)
out = []
for k in (2, 5, 7):
    hits, prods, wks = [], [], []
    for w, d in R.groupby("wk"):
        games = d.event_id.unique()
        if len(games) < k:
            continue
        for _ in range(400):
            gs = rng.choice(games, k, replace=False)
            legs = d[d.event_id.isin(gs)].groupby("event_id").sample(1, random_state=int(rng.integers(1e9)))
            hits.append(float(legs.under_win.prod())); prods.append(float(legs.p.prod())); wks.append(w)
    H = pd.DataFrame(dict(hit=hits, prod=prods, wk=wks))
    wk = H.groupby("wk")[["hit", "prod"]].mean()
    ratios = [wk.loc[rng.choice(wk.index, len(wk))].pipe(lambda x: x.hit.mean() / x["prod"].mean()) for _ in range(2000)]
    out.append(dict(legs=k, tickets=len(H), hit=100 * H.hit.mean(), product=100 * H["prod"].mean(), ratio=H.hit.mean() / H["prod"].mean(),
                    lo=np.percentile(ratios, 2.5), hi=np.percentile(ratios, 97.5)))
print("\nrandom one-week tickets (one leg per game): actual hit % vs the product of the legs' calibrated chances (ratio 1 = independent)")
print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
T.to_csv(ROOT / "data" / "dfs" / ".cache" / "ds_research" / "parlay_dependence_test.csv", index=False)
