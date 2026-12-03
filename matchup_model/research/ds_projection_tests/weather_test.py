"""Round 4b (2026-12-02): does weather change how often the rule's UNDERs beat their price?  (Round 2 could not judge it: no 2026 weather.)

Weather: weather_fill.py (Open-Meteo hourly at the stadium over the game window, outdoor or roof-open games; indoor = no weather).
The 2025 lead (rec yds UNDERs in 15+ mph wind: +16.7 vs +3.3 pts, 138 bets, nflverse kickoff wind) was found on 2025, so 2026 is its check.
Fixed before looking:
  windy     game-window average wind >= T, T set so the same share of 2025 outdoor games qualifies as nflverse's 15+ mph (the reanalysis runs
            ~1 mph lower than nflverse's kickoff readings)
  freezing  kickoff temperature <= 32 F
  wet       0.05+ inches of precipitation in the game window
  rows      the audit's DK lines with results inside the rule's price part (price window, line limits, teammates-out limit), both seasons
  bar       same direction both seasons, pooled 95% interval (games resampled) excludes 0, at least 3 pts of P(under)
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 220)
W = pd.read_csv(ROOT / "data" / "dfs" / ".cache" / "ds_research" / "game_weather_2025_2026.csv")
W["home_ab"] = W.home_team.map(S.canon)
nv = W[(W.season == 2025) & W.nv_wind.notna()]
share = float((nv.nv_wind >= 15).mean())
T = float(np.quantile(W[W.season == 2025].wind_avg, 1 - share))
print(f"2025 outdoor games with nflverse wind 15+: {100 * share:.1f}%  ->  game-window average wind threshold T = {T:.1f} mph")
FC = "--forecast" in sys.argv          # the bet-time version: the forecast issued about a day before kickoff
W["windy"] = ((W.wind_fc1 if FC else W.wind_avg) >= T).astype(float)
W["freezing"] = ((W.temp_fc1 if FC else W.temp_ko) <= 32).astype(float)
W["wet"] = ((W.precip_fc1 if FC else W.precip_sum) >= 0.05).astype(float)
print("weather used:", "day-before forecast" if FC else "observed")
print("outdoor games flagged:", W.groupby("season")[["windy", "freezing", "wet"]].sum().astype(int).to_dict("index"))

R = pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet")
R = R[R.market.isin(S.CORE) & R.p_under_mkt.notna() & R.under_win.notna()].copy()
R = R[S.in_rule(R, need_model=False)].copy()
R = R.merge(W[["season", "week", "home_ab", "windy", "freezing", "wet", "wind_avg", "temp_ko"]], on=["season", "week", "home_ab"], how="left")
for f in ("windy", "freezing", "wet"):
    R[f] = R[f].fillna(0.0)                      # indoor / roof closed: no weather
R["win"] = R.under_win.astype(float)
print("rule rows:", R.groupby("season").size().to_dict(), " outdoor share:", R.wind_avg.notna().groupby(R.season).mean().round(2).to_dict())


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


out = []
for f in ("windy", "freezing", "wet"):
    for m in ["rec yds", "receptions", "rush yds", "all three"]:
        x = R if m == "all three" else R[R.market == m]
        row = dict(flag=f, market=m)
        for s in (2025, 2026):
            z = x[x.season == s]
            on, off = z[z[f] == 1], z[z[f] == 0]
            row[f"n_{s}"] = len(on)
            row[f"win_{s}"] = 100 * on.win.mean() if len(on) else np.nan
            row[f"edge_{s}"] = 100 * (on.win.mean() - on.p_under_mkt.mean()) if len(on) else np.nan
            row[f"rel_{s}"] = row[f"edge_{s}"] - 100 * (off.win.mean() - off.p_under_mkt.mean()) if len(on) else np.nan
        if x[f].sum() >= 20:
            p = x.p_under_mkt.clip(.02, .98)
            cols = [np.ones(len(x)), np.log(p / (1 - p)), x[f]]
            if m == "all three":
                cols += [(x.market == "receptions").astype(float), (x.market == "rush yds").astype(float)]
            b, se, k = logit_fit(np.column_stack(cols), x.win, x.event_id)
            row.update(pts=100 * k * b[2], lo=100 * k * (b[2] - 1.96 * se[2]), hi=100 * k * (b[2] + 1.96 * se[2]))
            row["passes"] = bool(np.sign(row["rel_2025"]) == np.sign(row["rel_2026"]) and (row["lo"] > 0 or row["hi"] < 0) and abs(row["pts"]) >= 3)
        out.append(row)
O = pd.DataFrame(out)
print("\nrule UNDERs: win % and edge (win % minus the price's fair %) WITH the flag; rel = that edge minus the edge without it;")
print("pts [lo, hi] = pooled effect of the flag at the same price (games resampled)")
print(O.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
print("comparisons:", int(O.pts.notna().sum()), " passing:", O[O.passes == True][["flag", "market", "pts", "lo", "hi"]].to_string(index=False))
O.to_csv(ROOT / "data" / "dfs" / ".cache" / "ds_research" / ("weather_test_forecast.csv" if FC else "weather_test.csv"), index=False)
