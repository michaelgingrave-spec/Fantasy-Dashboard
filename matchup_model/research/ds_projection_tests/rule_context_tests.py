"""Round 2 (2026-12-03): game and role context inside the UNDER rule.  Does any of these change how often a rule UNDER beats its price?

    T1 the team starts a different QB than last game (backup or new starter)
    T2 the player himself is listed Questionable (and plays)
    T3 the opponent is missing defensive regulars (secondary for receiving, front for rushing)
    T4 prime time (Thursday, Saturday, Sunday night, Monday)
    T5 wind 15+ mph outdoors / freezing temperature
    T6 the point spread (big underdog / close / big favorite)

Rows: the audit's DK lines with results (2025 closing weeks 5-18, 2026 logged weeks 6-12), inside the CURRENT rule's price part (price window,
line limits, teammates-out limit). Acceptance, fixed before looking: same direction in both seasons, the pooled 95% interval (games resampled)
excludes 0, and at least 3 points of P(under).  Every comparison is printed, so the trial count is visible.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 220)
R = pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet")
R = R[R.market.isin(S.CORE) & R.p_under_mkt.notna() & R.under_win.notna()].copy()
R["win"] = R.under_win.astype(float)
R["dec_u"] = R.under_price.map(S.dec)

G = pd.read_csv(ROOT / "data" / "dfs" / "nflverse" / "games.csv")
G = G[G.season.isin([2025, 2026]) & (G.game_type == "REG")].copy()
for c in ("home_team", "away_team"):
    G[c] = G[c].map(S.canon)
# one row per team-game: starter, kickoff slot, weather
side = []
for r in G.itertuples(index=False):
    for team, qb in ((r.home_team, r.home_qb_id), (r.away_team, r.away_qb_id)):
        side.append(dict(season=r.season, week=r.week, team=team, qb=qb, weekday=r.weekday, gametime=r.gametime, roof=r.roof, temp=r.temp,
                         wind=r.wind))
T = pd.DataFrame(side).sort_values(["team", "season", "week"])
T["prev_qb"] = T.groupby(["team", "season"]).qb.shift(1)
T["starts_before"] = T.groupby(["team", "season", "qb"]).cumcount()
T["qb_change"] = ((T.qb != T.prev_qb) & T.prev_qb.notna() & T.qb.notna()).astype(float)
T["new_starter"] = ((T.starts_before < 2) & (T.week >= 4) & T.qb.notna()).astype(float)
hh = pd.to_numeric(T.gametime.str.slice(0, 2), errors="coerce")
T["primetime"] = ((T.weekday != "Sunday") | (hh >= 19)).astype(float)
T["outdoor"] = T.roof.isin(["outdoors", "open"]).astype(float)
T["windy"] = ((T.outdoor == 1) & (pd.to_numeric(T.wind, errors="coerce") >= 15)).astype(float)
T["cold"] = ((T.outdoor == 1) & (pd.to_numeric(T.temp, errors="coerce") <= 32)).astype(float)
T["weather_known"] = (T.outdoor == 0) | pd.to_numeric(T.wind, errors="coerce").notna()

X = R.merge(T[["season", "week", "team", "qb_change", "new_starter", "primetime", "windy", "cold", "weather_known"]], on=["season", "week", "team"],
            how="left")
X["own_q"] = X.own_q.fillna(0).astype(float)
X["opp_sec2"] = (X.opp_sec_out.fillna(0) >= 2).astype(float)
X["opp_sec1"] = (X.opp_sec_out.fillna(0) >= 1).astype(float)
X["opp_front2"] = (X.opp_front_out.fillna(0) >= 2).astype(float)
X["big_dog"] = (X.spread_fav <= -6).astype(float)
X["big_fav"] = (X.spread_fav >= 6).astype(float)
rule = S.in_rule(X, need_model=False)
X = X[rule].copy()
print("rule rows:", X.groupby(["season", "market"]).size().unstack(0).to_string())
print("join coverage: qb", round(X.qb_change.notna().mean(), 3), " weather known", round(X.weather_known.fillna(False).mean(), 3))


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
    return b, np.sqrt(np.diag(Hi @ (Gm.T @ Gm) @ Hi))


TESTS = [("T1 QB change vs last game", "qb_change", ["receptions", "rec yds", "rush yds"]),
         ("T1 new starter (<2 starts)", "new_starter", ["receptions", "rec yds", "rush yds"]),
         ("T2 own Questionable", "own_q", ["receptions", "rec yds", "rush yds"]),
         ("T3 opp 1+ secondary out", "opp_sec1", ["receptions", "rec yds"]),
         ("T3 opp 2+ secondary out", "opp_sec2", ["receptions", "rec yds"]),
         ("T3 opp 2+ front out", "opp_front2", ["rush yds"]),
         ("T4 prime time", "primetime", ["receptions", "rec yds", "rush yds"]),
         ("T5 wind 15+", "windy", ["receptions", "rec yds", "rush yds"]),
         ("T5 freezing", "cold", ["receptions", "rec yds", "rush yds"]),
         ("T6 big underdog (6+)", "big_dog", ["receptions", "rec yds", "rush yds"]),
         ("T6 big favorite (6+)", "big_fav", ["receptions", "rec yds", "rush yds"])]
out = []
for name, f, mkts in TESTS:
    for m in mkts + ["all three"]:
        x = X if m == "all three" else X[X.market == m]
        if f in ("windy", "cold"):
            x = x[x.weather_known.fillna(False)]
        x = x[x[f].notna()]
        row = dict(test=name, market=m)
        for s in (2025, 2026):
            z = x[x.season == s]
            on, off = z[z[f] == 1], z[z[f] == 0]
            row[f"n_on_{s}"] = len(on)
            row[f"edge_on_{s}"] = 100 * (on.win.mean() - on.p_under_mkt.mean()) if len(on) else np.nan
            row[f"edge_off_{s}"] = 100 * (off.win.mean() - off.p_under_mkt.mean()) if len(off) else np.nan
        if x[f].sum() >= 20 and (x[f] == 0).sum() >= 20:
            p = x.p_under_mkt.clip(.02, .98)
            Xm = np.column_stack([np.ones(len(x)), np.log(p / (1 - p)), x[f]] + ([] if m != "all three" else
                                 [(x.market == "receptions").astype(float), (x.market == "rush yds").astype(float)]))
            b, se = logit_fit(Xm, x.win, x.event_id)
            k = 0.245 * 100
            row.update(pts=k * b[2], lo=k * (b[2] - 1.96 * se[2]), hi=k * (b[2] + 1.96 * se[2]))
            d25, d26 = row["edge_on_2025"] - row["edge_off_2025"], row["edge_on_2026"] - row["edge_off_2026"]
            row["passes"] = bool(np.sign(d25) == np.sign(d26) and (row["lo"] > 0 or row["hi"] < 0) and abs(row["pts"]) >= 3)
        out.append(row)
O = pd.DataFrame(out)
pd.set_option("display.float_format", lambda v: f"{v:,.1f}")
print("\nedge = UNDER win % minus the price's no-vig %, for games WITH the flag (on) and WITHOUT (off); pts = pooled logistic effect of the flag")
print(O.to_string(index=False))
print("\ncomparisons:", int(O.pts.notna().sum()), " passing all three criteria:", O[O.passes == True][["test", "market", "pts", "lo", "hi"]].to_string(index=False))
O.to_csv(ROOT / "data" / "dfs" / ".cache" / "ds_research" / "rule_context_tests.csv", index=False)
