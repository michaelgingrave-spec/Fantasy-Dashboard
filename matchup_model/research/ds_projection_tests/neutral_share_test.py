"""Neutral game-script usage (Data Suite filter: score within 8, quarters 1-3) vs all-situation usage as the basis for a player's projected
share.  Target = the player's ALL-situation share in the next game (what the model projects).  Same estimator as the model: EWMA
half-life 4 over the last 10 games, across seasons; only games before the week.

    python neutral_share_test.py <neutral csv>
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "dfs" / ".cache" / "ds_research"     # git-ignored: intermediate rows + the Data Suite pull
CACHE.mkdir(parents=True, exist_ok=True)
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import data as D
from matchup_model.opp import model as M
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 220)
N = pd.read_csv(sys.argv[1])
N.columns = ["kind", "season", "week", "pid", "name", "team", "pos", "snaps", "routes", "targets", "receptions", "rec_yards", "air_yards",
             "team_db", "team_plays", "attempts", "yards", "i5", "i10", "i20"]
N["team"] = N.team.map(D.canon_team)
rec = N[N.kind == "receiving"].copy()
rush = N[N.kind == "rushing"].copy()
rec["team_tgt_n"] = rec.groupby(["season", "week", "team"]).targets.transform("sum")
rush["team_att_n"] = rush.groupby(["season", "week", "team"]).attempts.transform("sum")
rec["tgt_share_n"] = rec.targets / rec.team_tgt_n.replace(0, np.nan)
rec["route_n"] = rec.routes / rec.team_db.replace(0, np.nan)
rush["car_share_n"] = rush.attempts / rush.team_att_n.replace(0, np.nan)
print("neutral rows:", rec.groupby("season").size().to_dict(), rush.groupby("season").size().to_dict())

pw = M._pw_with_team()
pw = pw[pw.position.isin(["WR", "TE", "RB"]) & (pw.season >= 2022)].copy()
sn = D.snaps()
sn = sn[(sn.offense_snaps > 0) & sn.position.isin(["WR", "TE", "RB"]) & (sn.season >= 2022)]
ids = pw[["season", "name_key", "team", "player_id"]].drop_duplicates(["season", "name_key", "team"])
sn = sn.merge(ids, on=["season", "name_key", "team"], how="inner")
G = sn[["season", "week", "player_id", "position", "team"]].merge(
    pw[["season", "week", "player_id", "target_share", "carry_share", "targets", "carries"]], on=["season", "week", "player_id"], how="left")
G["target_share"] = G.target_share.fillna(0.0)
G["carry_share"] = G.carry_share.fillna(0.0)
G = G.merge(rec[["season", "week", "pid", "tgt_share_n", "route_n", "team_db"]].rename(columns={"pid": "player_id"}),
            on=["season", "week", "player_id"], how="left")
G = G.merge(rush[["season", "week", "pid", "car_share_n", "team_att_n"]].rename(columns={"pid": "player_id"}),
            on=["season", "week", "player_id"], how="left")
# a game where the team had neutral plays but the player has no neutral row = 0 share in that state
tdb = rec.groupby(["season", "week", "team"]).team_db.max().rename("tdb").reset_index()
tat = rush.groupby(["season", "week", "team"]).team_att_n.max().rename("tat").reset_index()
G = G.merge(tdb, on=["season", "week", "team"], how="left").merge(tat, on=["season", "week", "team"], how="left")
G.loc[G.tgt_share_n.isna() & (G.tdb > 0), "tgt_share_n"] = 0.0
G.loc[G.car_share_n.isna() & (G.tat > 0), "car_share_n"] = 0.0
G = G.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
print("player-games:", len(G), " neutral target share present:", round(G.tgt_share_n.notna().mean(), 3), " carry:", round(G.car_share_n.notna().mean(), 3))


def ew(v):
    return M._ewma(np.asarray(v, float))


rows = []
for pid, g in G.groupby("player_id", sort=False):
    g = g.reset_index(drop=True)
    for i in range(3, len(g)):
        r = g.iloc[i]
        if r.season < 2023:
            continue
        h = g.iloc[max(0, i - 10):i]
        rows.append(dict(pid=pid, pos=r.position, season=r.season, week=r.week, team=r.team,
                         y_tgt=r.target_share, y_car=r.carry_share,
                         all_tgt=ew(h.target_share), neu_tgt=ew(h.tgt_share_n), all_car=ew(h.carry_share), neu_car=ew(h.car_share_n),
                         n_neu=int(h.tgt_share_n.notna().sum()), last_tgt=h.target_share.iloc[-1]))
R = pd.DataFrame(rows)
R["gid"] = R.season.astype(str) + "-" + R.week.astype(str) + "-" + R.team
print("evaluation rows:", len(R), R.groupby(["pos"]).size().to_dict())


def rmse(e):
    return float(np.sqrt(np.nanmean(np.square(e))))


for label, y, a, n, sub in (("target share, WR/TE", "y_tgt", "all_tgt", "neu_tgt", R.pos.isin(["WR", "TE"])),
                            ("target share, RB", "y_tgt", "all_tgt", "neu_tgt", R.pos == "RB"),
                            ("carry share, RB", "y_car", "all_car", "neu_car", R.pos == "RB")):
    x = R[sub & R[a].notna() & R[n].notna()].copy()
    x["mix"] = 0.5 * x[a] + 0.5 * x[n]
    print(f"\n=== {label}: RMSE of next-game share (share points x100), n={len(x)} ===")
    for s in (2023, 2024, 2025, 2026, None):
        z = x if s is None else x[x.season == s]
        base = (100 * (z[y] - z[a])) ** 2
        line = f"  {('all' if s is None else s)!s:5s} all-situations {rmse(100 * (z[y] - z[a])):.3f}  neutral {rmse(100 * (z[y] - z[n])):.3f}  50/50 {rmse(100 * (z[y] - z.mix)):.3f}"
        for c in (n, "mix"):
            m, lo, hi = S._boot(((100 * (z[y] - z[c])) ** 2 - base).to_numpy(), z.gid.to_numpy(), reps=1000)
            line += f"   {('neutral' if c == n else 'mix')} dMSE {m:+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(line)
    # best weight on neutral, fitted on 2023-25 and checked on 2026
    tr, te = x[x.season < 2026], x[x.season == 2026]
    best = min(np.linspace(0, 1, 21), key=lambda w: np.mean((tr[y] - ((1 - w) * tr[a] + w * tr[n])) ** 2))
    p = (1 - best) * te[a] + best * te[n]
    m, lo, hi = S._boot(((100 * (te[y] - p)) ** 2 - (100 * (te[y] - te[a])) ** 2).to_numpy(), te.gid.to_numpy(), reps=1000)
    print(f"  weight on neutral fitted on 2023-25: {best:.2f}; 2026: RMSE {rmse(100 * (te[y] - te[a])):.3f} -> {rmse(100 * (te[y] - p)):.3f}, "
          f"dMSE {m:+.3f} [{lo:+.3f},{hi:+.3f}] ({100 * (rmse(100 * (te[y] - p)) / rmse(100 * (te[y] - te[a])) - 1):+.1f}%)")
R.to_parquet(str(CACHE / "neutral_rows.parquet"))
