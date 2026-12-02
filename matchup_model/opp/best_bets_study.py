"""The audit behind the Recommended Bets screen: what predicts DraftKings closing-line prop outcomes beyond the price, and which betting rule
clears 55% with a positive return out of sample.

    python -m matchup_model.opp.best_bets_study            # rebuild the study rows (a few minutes), re-run every test, write the model + report
    python -m matchup_model.opp.best_bets_study --cached   # re-use the cached study rows

Inputs (all already on disk, nothing bought): 2025 DraftKings + FanDuel closing lines (data/dfs/props/historical_lines_2025.csv, weeks 5-18), the
2026 closing payloads the weekly job buys (data/dfs/.cache/historical_raw/2026_wk*), the app's own projections logged per line
(data/dfs/props/line_history.csv, model v4 weeks 6-9 and v5 from week 10), nflverse box scores / snaps / injuries / schedule + Vegas lines.

Tests, each on data the choice was not made on:
  1. Feature blocks the user asked about (recent trend, opponent matchup, game environment, injuries on both sides, the FanDuel-DraftKings
     gap), added to the DraftKings no-vig price: fitted on 2025, scored on 2026 by log loss (the gate), plus a walk-forward through 2026.
  2. The UNDER bias by price, market and line size, in both seasons.
  3. The app's projection on top of the price (2026; leave-one-week-out), and the betting rule built from 2 and 3.
Writes data/dfs/props/best_bets_model.json (the rule + a compact calibration the pipeline and screen use) and matchup_model/best_bets_report.md.
"""
from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dfs import historical_lines as HL
from dfs.config import DATA, ROOT
from dfs.names import normalize_name
from dfs.props import _sigma

NV = DATA / "nflverse"
RAW = DATA / ".cache" / "historical_raw"
ROWS_CACHE = DATA / ".cache" / "best_bets_study_rows.parquet"
MODEL_PATH = DATA / "props" / "best_bets_model.json"
REPORT_PATH = ROOT / "matchup_model" / "best_bets_report.md"
FULL = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF", "Carolina Panthers": "CAR",
        "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
        "Detroit Lions": "DET", "Green Bay Packers": "GB", "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
        "Kansas City Chiefs": "KC", "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
        "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG", "New York Jets": "NYJ",
        "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA",
        "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA", "JAC": "JAX", "WSH": "WAS", "ARZ": "ARI"}
CORE = ["rec yds", "receptions", "rush yds"]
MARKET_STAT = {"rec yds": "receiving_yards", "receptions": "receptions", "rush yds": "rushing_yards", "pass yds": "passing_yards", "pass TD": "passing_tds"}
MARKET_COMP = {"rec yds": "rec_yds", "receptions": "rec", "rush yds": "rush_yds", "pass yds": "pass_yds", "pass TD": "pass_td"}
SECONDARY = {"CB", "S", "SS", "FS", "DB", "SAF"}
FRONT = {"DE", "DT", "NT", "LB", "OLB", "ILB", "MLB", "EDGE", "DL"}
OUT_STATUS = {"Out", "Doubtful"}

# the betting rule (chosen from tests 2 and 3; see the report)
RULE = {"markets": CORE, "side": "under", "price_lo": -149, "price_hi": -105, "z_lo": -0.5, "z_hi": 0.0,
        # added after looking at both seasons (so not independently tested): UNDERs on fringe receivers' tiny yardage lines and on lead backs'
        # big rushing lines did not beat their prices in either season (report section 4)
        "min_line": {"rec yds": 16.0}, "max_line": {"rush yds": 50.5},
        # added 2026-12-02 (report section 4b): a receptions UNDER loses most of its edge when teammates listed Out / Doubtful take more than 8% of
        # the team's targets with them (2025 +4.9 vs +8.8 pts over the price, 2026 +0.7 vs +11.2); receiving and rushing yards show no such drop
        "max_vac_tgt": {"receptions": 0.08},
        # added 2026-12-03 (report section 4c): when the player's team is a 6+ point underdog the projection does not have to agree. Price-window UNDERs on
        # big underdogs won 60.9% (586, 2025) and 61.2% (338, 2026) with no projection filter; in 2026 the filter had dropped 162 of them that won 64.8%
        "dog_spread": -6.0}


def canon(t) -> str:
    t = str(t or "").upper().strip()
    return TEAM_FIX.get(t, t)


def imp(price) -> float:
    price = float(price)
    return 100 / (price + 100) if price > 0 else -price / (-price + 100)


def dec(price) -> float:
    price = float(price)
    return 1 + price / 100 if price > 0 else 1 + 100 / -price


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


# ------------------------------------------------------------------ lines
def raw_lines(season: int) -> pd.DataFrame:
    rows = []
    for evf in sorted(RAW.glob(f"{season}_wk*_events.json")):
        wk = int(re.search(r"_wk(\d+)_events", evf.name).group(1))
        for e in json.loads(evf.read_text(encoding="utf-8")):
            f = RAW / f"{season}_wk{wk}_{e['id']}.json"
            if not f.exists():
                f = RAW / f"{season}_wk{wk}_{e['id']}_core.json"
            if not f.exists():
                continue
            payload = json.loads(f.read_text(encoding="utf-8"))
            for r in HL.parse_event_books(payload.get("data") or {}):
                rows.append(dict(season=season, week=wk, event_id=e["id"], away=e.get("away_team"), home=e.get("home_team"),
                                 commence_time=e["commence_time"], **r))
    return pd.DataFrame(rows)


def book_lines(h: pd.DataFrame, season: int) -> pd.DataFrame:
    """One row per (week, event, player, market): DraftKings' point and prices (FanDuel's when DraftKings has none), FanDuel's alongside."""
    h = h[h["market"].isin(MARKET_STAT) & h["over_price"].notna() & h["under_price"].notna()].copy()
    h["bal"] = (h["over_price"].map(imp) - h["under_price"].map(imp)).abs()
    h = h.sort_values("bal").drop_duplicates(["week", "event_id", "player", "market", "book"], keep="first")
    key = ["week", "event_id", "away", "home", "player", "market"]
    dk = h[h["book"] == "draftkings"].set_index(key)[["point", "over_price", "under_price"]]
    fd = h[h["book"] == "fanduel"].set_index(key)[["point", "over_price", "under_price"]].add_prefix("fd_")
    out = dk.join(fd, how="outer").reset_index()
    out["book"] = np.where(out["point"].notna(), "draftkings", "fanduel")
    for c in ("point", "over_price", "under_price"):
        out[c] = out[c].fillna(out["fd_" + c])
    out["season"] = season
    out["p_under_mkt"] = out["under_price"].map(imp) / (out["under_price"].map(imp) + out["over_price"].map(imp))
    out["fd_minus_dk"] = out["fd_point"] - out["point"]
    out["home_ab"], out["away_ab"] = out["home"].map(FULL), out["away"].map(FULL)
    out["nk"] = out["player"].map(normalize_name)
    return out


# ------------------------------------------------------------------ nflverse context
def load_nv(season: int):
    st = pd.read_parquet(NV / f"stats_player_week_{season}.parquet")
    st = st[st["season_type"] == "REG"].copy()
    for c in ("team", "opponent_team"):
        st[c] = st[c].map(canon)
    st["nk"] = st["player_display_name"].map(normalize_name)
    sn = pd.read_parquet(NV / f"snap_counts_{season}.parquet")
    sn = sn[sn["game_type"] == "REG"].copy() if "game_type" in sn.columns else sn.copy()
    sn["team"], sn["opponent"] = sn["team"].map(canon), sn["opponent"].map(canon)
    sn["nk"] = sn["player"].map(normalize_name)
    inj = pd.read_parquet(NV / f"injuries_{season}.parquet")
    inj = inj[inj["game_type"] == "REG"].copy() if "game_type" in inj.columns else inj.copy()
    inj["team"] = inj["team"].map(canon)
    inj["nk"] = inj["full_name"].map(normalize_name)
    inj = inj.drop_duplicates(["week", "team", "nk"], keep="last")
    g = pd.read_csv(NV / "games.csv")
    g = g[(g["season"] == season) & (g["game_type"] == "REG")].copy()
    g["home_team"], g["away_team"] = g["home_team"].map(canon), g["away_team"].map(canon)
    return st, sn, inj, g


class Context:
    """Pre-game facts for one season up to (not including) a week: the player's recent output, usage, the opponent's allowed numbers, the
    game environment and the injury report. Used by the study (every past week) and by the weekly pipeline (this week)."""

    def __init__(self, season: int):
        self.season = season
        st, sn, inj, g = load_nv(season)
        self.st, self.sn, self.inj, self.g = st, sn, inj, g
        self.stat_cols = sorted(set(MARKET_STAT.values()) | {"targets", "carries", "attempts"})
        snp = sn[["week", "nk", "team", "offense_pct"]].drop_duplicates(["week", "nk", "team"])
        hist = st[["week", "nk", "team", "position"] + self.stat_cols].merge(snp, on=["week", "nk", "team"], how="left").sort_values("week")
        self.hist = hist
        self.by_player = {k: v for k, v in hist.groupby("nk")}
        self.pos_of = st.groupby("nk")["position"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else None).to_dict()
        self.team_tot = st.groupby(["week", "team"])[["targets", "carries"]].sum()
        st2 = st.assign(pg=st["position"].replace({"FB": "RB", "HB": "RB"}))
        self.allowed = (st2[st2["pg"].isin(["WR", "TE", "RB", "QB"])].groupby(["opponent_team", "week", "pg"])[list(set(MARKET_STAT.values()))]
                        .sum().reset_index().rename(columns={"opponent_team": "defense"}))
        self.env = {}
        for r in g.itertuples():
            sp, tot = r.spread_line, r.total_line
            for team, sign in ((r.home_team, 1), (r.away_team, -1)):
                fav = sign * sp if pd.notna(sp) else np.nan
                self.env[(r.week, team)] = dict(spread_fav=fav, total=tot,
                                                team_total=(tot / 2 + fav / 2) if pd.notna(tot) and pd.notna(fav) else np.nan,
                                                dome=int(str(r.roof) in ("dome", "closed")))
        self.dsn = sn[["week", "nk", "team", "position", "defense_pct"]].copy()

    def player_team(self, nk: str, week: int, teams: set) -> str | None:
        """The player's team in this game: his latest team on file among the two teams playing."""
        hp = self.by_player.get(nk)
        if hp is not None:
            prior = hp[(hp["week"] <= week) & hp["team"].isin(teams)]
            if len(prior):
                return prior["team"].iloc[-1]
        s = self.sn[(self.sn["nk"] == nk) & self.sn["team"].isin(teams)]
        return s["team"].iloc[-1] if len(s) else None

    def features(self, nk: str, market: str, point: float, week: int, team: str | None, opp: str | None) -> dict:
        stat = MARKET_STAT[market]
        sig = _sigma(MARKET_COMP[market], point)
        f = {"sigma": sig, "n_prior": 0, "pos": self.pos_of.get(nk)}
        hp = self.by_player.get(nk)
        if hp is not None and team is not None:
            prior = hp[hp["week"] < week]
            f["n_prior"] = len(prior)
            if len(prior):
                v = prior[stat].fillna(0).to_numpy(float)
                f.update(L1=v[-1], L2=v[-2:].mean(), L3=v[-3:].mean(), L5=v[-5:].mean(), season_avg=v.mean(),
                         hit5=float((v[-5:] > point).mean()), med5=float(np.median(v[-5:])))
                use = "targets" if market in ("rec yds", "receptions") else ("carries" if market == "rush yds" else "attempts")
                u = prior[use].fillna(0).to_numpy(float)
                f.update(use_L3=u[-3:].mean(), use_season=u.mean())
                sp_ = prior["offense_pct"].to_numpy(float)
                if np.isfinite(sp_).any():
                    f.update(snap_L2=np.nanmean(sp_[-2:]) if np.isfinite(sp_[-2:]).any() else np.nan, snap_season=np.nanmean(sp_))
        pg = {"FB": "RB", "HB": "RB"}.get(f.get("pos"), f.get("pos"))
        if market in ("pass yds", "pass TD"):
            pg = "QB"
        if opp is not None and pg in ("WR", "TE", "RB", "QB"):
            a = self.allowed[(self.allowed["week"] < week) & (self.allowed["pg"] == pg)]
            ad = a[a["defense"] == opp]
            if len(ad) >= 3:
                league = a.groupby(["defense", "week"])[stat].sum().mean()
                f["opp_allow"] = ad[stat].mean() / league if league else np.nan
                per_def = a.groupby("defense")[stat].mean().rank(ascending=True)        # 1 = allows the least
                f["opp_rank"] = int(per_def.get(opp)) if opp in per_def.index else None
        e = self.env.get((week, team))
        if e:
            f.update(e)
        wk_inj = self.inj[self.inj["week"] == week]
        if team is not None:
            ti = wk_inj[(wk_inj["team"] == team) & wk_inj["report_status"].isin(OUT_STATUS) & (wk_inj["nk"] != nk)]
            vac_t = vac_c = 0.0
            out_names = []
            if len(ti):
                tp = self.hist[(self.hist["team"] == team) & (self.hist["week"] < week)]
                tt = self.team_tot.xs(team, level="team") if team in self.team_tot.index.get_level_values("team") else None
                tot_t = tt.loc[tt.index < week, "targets"].sum() if tt is not None else 0
                tot_c = tt.loc[tt.index < week, "carries"].sum() if tt is not None else 0
                sub = tp[tp["nk"].isin(set(ti["nk"]))]
                vac_t = sub["targets"].sum() / tot_t if tot_t else 0.0
                vac_c = sub["carries"].sum() / tot_c if tot_c else 0.0
                share = sub.groupby("nk")[["targets", "carries"]].sum()
                out_names = [n for n in ti["full_name"] if normalize_name(n) in share.index and
                             (share.loc[normalize_name(n), "targets"] / max(tot_t, 1) >= 0.08 or share.loc[normalize_name(n), "carries"] / max(tot_c, 1) >= 0.15)]
            own = wk_inj[(wk_inj["team"] == team) & (wk_inj["nk"] == nk)]
            f.update(vac_tgt=vac_t, vac_car=vac_c, teammates_out=", ".join(out_names),
                     own_status=str(own["report_status"].iloc[0]) if len(own) and pd.notna(own["report_status"].iloc[0]) else "",
                     own_q=int(len(own) > 0 and str(own["report_status"].iloc[0]) == "Questionable"))
        if opp is not None:
            dprior = self.dsn[(self.dsn["team"] == opp) & (self.dsn["week"] < week)]
            if len(dprior):
                reg = dprior.groupby("nk").agg(pct=("defense_pct", "mean"), pos=("position", "last"))
                reg = reg[reg["pct"] >= 0.5]
                oi = wk_inj[(wk_inj["team"] == opp) & wk_inj["report_status"].isin(OUT_STATUS)]
                outk = set(oi["nk"]) & set(reg.index)
                f["opp_sec_out"] = sum(1 for k in outk if str(reg.loc[k, "pos"]) in SECONDARY)
                f["opp_front_out"] = sum(1 for k in outk if str(reg.loc[k, "pos"]) in FRONT)
        return f


def build_rows(season: int) -> pd.DataFrame:
    h = raw_lines(season)
    if h.empty and season == 2025:
        h = pd.read_csv(DATA / "props" / "historical_lines_2025.csv")
    L = book_lines(h, season)
    ctx = Context(season)
    st_idx = ctx.st.set_index(["week", "nk"]).sort_index()
    sn_idx = ctx.sn.set_index(["week", "nk"]).sort_index()
    rows = []
    for r in L.itertuples():
        teams = {r.home_ab, r.away_ab}
        team = actual = None
        if (r.week, r.nk) in st_idx.index:
            cand = st_idx.loc[[(r.week, r.nk)]]
            cand = cand[cand["team"].isin(teams)]
            if len(cand):
                team, actual = cand["team"].iloc[0], float(cand[MARKET_STAT[r.market]].iloc[0] or 0.0)
        if team is None and (r.week, r.nk) in sn_idx.index:
            cand = sn_idx.loc[[(r.week, r.nk)]]
            cand = cand[cand["team"].isin(teams)]
            if len(cand):
                team = cand["team"].iloc[0]
                actual = 0.0 if float(cand["offense_snaps"].fillna(0).max()) > 0 else None
        opp = (r.away_ab if team == r.home_ab else r.home_ab) if team is not None else None
        f = ctx.features(r.nk, r.market, r.point, r.week, team, opp)
        rows.append({**r._asdict(), "team": team, "opp": opp, "actual": actual, **f})
    out = pd.DataFrame(rows)
    push = out["actual"].notna() & (out["actual"] == out["point"])
    out["under_win"] = np.where(out["actual"].notna() & ~push, (out["actual"] < out["point"]).astype(float), np.nan)
    return out


# ------------------------------------------------------------------ tests
def design(d: pd.DataFrame) -> pd.DataFrame:
    s = d["sigma"].astype(float)
    p = d["p_under_mkt"].clip(0.02, 0.98)
    X = pd.DataFrame(index=d.index)
    X["x_mkt"] = np.log(p / (1 - p))
    X["m_receptions"] = (d["market"] == "receptions").astype(float)
    X["m_rush_yds"] = (d["market"] == "rush yds").astype(float)
    X["log_line"] = np.log(d["point"].clip(0.5, None))
    rec = d["market"].isin(["rec yds", "receptions"]).astype(float)
    for c in ("L1", "L3", "L5", "season_avg", "med5"):
        X["z_" + c] = ((d[c] - d["point"]) / s).clip(-3, 3).fillna(0.0)
    X["hit5"] = (d["hit5"] - 0.5).fillna(0.0)
    X["use_trend"] = np.log((d["use_L3"].fillna(0) + 0.5) / (d["use_season"].fillna(0) + 0.5)).clip(-1.5, 1.5).fillna(0.0)
    X["snap_trend"] = (d["snap_L2"] - d["snap_season"]).clip(-0.6, 0.6).fillna(0.0)
    X["early"] = (d["n_prior"].fillna(0) < 3).astype(float)
    X["opp_allow"] = np.log(d["opp_allow"].clip(0.3, 3)).fillna(0.0)
    X["team_total"] = (d["team_total"] - 22.5).fillna(0.0) / 5
    X["spread_fav"] = d["spread_fav"].fillna(0.0) / 7
    X["dome"] = d["dome"].fillna(0).astype(float)
    X["vac"] = pd.Series(np.where(rec == 1, d["vac_tgt"], d["vac_car"]), index=d.index).fillna(0.0).clip(0, 0.8)
    X["opp_sec_out"] = (d["opp_sec_out"].fillna(0) * rec).clip(0, 4)
    X["opp_front_out"] = (d["opp_front_out"].fillna(0) * (1 - rec)).clip(0, 4)
    X["own_q"] = d["own_q"].fillna(0).astype(float)
    X["fd_gap"] = (d["fd_minus_dk"] / s).clip(-1, 1).fillna(0.0)
    return X


BLOCKS = {
    "market only": ["x_mkt", "m_receptions", "m_rush_yds", "log_line"],
    "recent trend (last 1/3/5 games, season, hit rate, usage and snap trend)": ["z_L1", "z_L3", "z_L5", "z_season_avg", "z_med5", "hit5", "use_trend",
                                                                                 "snap_trend", "early"],
    "opponent matchup (allowed to the position vs league)": ["opp_allow"],
    "game environment (implied team total, spread, dome)": ["team_total", "spread_fav", "dome"],
    "injuries (teammates out, opponent defenders out, own Questionable)": ["vac", "opp_sec_out", "opp_front_out", "own_q"],
    "FanDuel vs DraftKings number": ["fd_gap"],
}


def _ll(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _boot(diff: np.ndarray, games: np.ndarray, reps: int = 2000, seed: int = 7) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    ug = np.unique(games)
    idx = {g: np.where(games == g)[0] for g in ug}
    bs = [diff[np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])].mean() for _ in range(reps)]
    return float(np.mean(diff)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summ(x: pd.DataFrame, side: str = "under") -> dict:
    n = len(x)
    if not n:
        return dict(n=0, win=None, lo=None, hi=None, roi=None)
    win = x["under_win"] if side == "under" else 1 - x["under_win"]
    price = x["under_price"] if side == "under" else x["over_price"]
    lo, hi = wilson(int(win.sum()), n)
    return dict(n=n, win=100 * float(win.mean()), lo=100 * lo, hi=100 * hi, roi=100 * float((win * price.map(dec)).mean() - 1),
                med_price=int(price.median()))


def test_blocks(d: pd.DataFrame) -> dict:
    from sklearn.linear_model import LogisticRegression
    X, y = design(d), d["under_win"].astype(int)
    tr, te = d["season"] == 2025, d["season"] == 2026
    raw = _ll(y[te], d.loc[te, "p_under_mkt"].clip(0.01, 0.99))
    base_cols = BLOCKS["market only"]
    m0 = LogisticRegression(C=0.3, max_iter=2000).fit(X.loc[tr, base_cols], y[tr])
    l0 = _ll(y[te], m0.predict_proba(X.loc[te, base_cols])[:, 1])
    games = d.loc[te, "event_id"].to_numpy()
    out = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "raw_ll": float(raw.mean()),
           "refit_vs_raw": _boot(1000 * (l0 - raw), games), "blocks": []}
    allc = list(base_cols)
    for name, cols in BLOCKS.items():
        if name == "market only":
            continue
        allc += cols
        m = LogisticRegression(C=0.3, max_iter=2000).fit(X.loc[tr, base_cols + cols], y[tr])
        lb = _ll(y[te], m.predict_proba(X.loc[te, base_cols + cols])[:, 1])
        out["blocks"].append({"block": name, "vs_price": _boot(1000 * (lb - l0), games)})
    mA = LogisticRegression(C=0.3, max_iter=2000).fit(X.loc[tr, allc], y[tr])
    lA = _ll(y[te], mA.predict_proba(X.loc[te, allc])[:, 1])
    out["everything_vs_price"] = _boot(1000 * (lA - l0), games)
    return out


def attach_model(d: pd.DataFrame) -> pd.DataFrame:
    """The app's own projection for each 2026 line (as logged in line_history at the time), against the DraftKings number in outcome SDs."""
    lh = pd.read_csv(DATA / "props" / "line_history.csv")
    lh = lh[lh["season"] == 2026].copy()
    lh["nk"] = lh["player"].map(normalize_name)
    lh["model_ver"] = pd.to_numeric(lh["model_ver"], errors="coerce")
    lh = lh[["week", "nk", "market", "our proj", "our med", "model_ver"]].drop_duplicates(["week", "nk", "market"], keep="last")
    x = d[d["season"] == 2026].merge(lh, on=["week", "nk", "market"], how="left")
    x = x[x["our proj"].notna()].copy()
    x["z_model"] = ((x["our med"].fillna(x["our proj"]) - x["point"]) / x["sigma"]).clip(-3, 3)
    return x


def big_dog(df: pd.DataFrame, rule: dict = RULE) -> pd.Series:
    """The player's team is an underdog by at least -rule['dog_spread'] points (spread_fav < 0 = underdog)."""
    if "dog_spread" not in rule or "spread_fav" not in df.columns:
        return pd.Series(False, index=df.index)
    return (df["spread_fav"] <= rule["dog_spread"]).fillna(False)


def in_rule(df: pd.DataFrame, rule: dict = RULE, need_model: bool = True, line_limits: bool = True, vac_limit: bool = True,
            dog_override: bool = True) -> pd.Series:
    keep = df["market"].isin(rule["markets"]) & df["under_price"].between(rule["price_lo"], rule["price_hi"])
    if line_limits:
        for m, lo in rule.get("min_line", {}).items():
            keep &= ~((df["market"] == m) & (df["point"] < lo))
        for m, hi in rule.get("max_line", {}).items():
            keep &= ~((df["market"] == m) & (df["point"] > hi))
    if vac_limit and "vac_tgt" in df.columns:
        for m, cap in rule.get("max_vac_tgt", {}).items():
            keep &= ~((df["market"] == m) & (df["vac_tgt"].fillna(0.0) > cap))
    if need_model:
        agrees = (df["z_model"] < rule["z_hi"]) & (df["z_model"] >= rule["z_lo"])
        if dog_override:
            agrees |= big_dog(df, rule) & df["z_model"].notna()        # a big underdog needs a projection on file, not its agreement
        keep &= agrees
    return keep


def calib_design(x: pd.DataFrame) -> pd.DataFrame:
    p = x["p_under_mkt"].clip(0.02, 0.98)
    return pd.DataFrame({"x_mkt": np.log(p / (1 - p)),
                         "agree": ((x["z_model"] < 0) & (x["z_model"] >= -0.5)).astype(float),
                         "strong_under": (x["z_model"] < -0.5).astype(float),
                         "m_rec": (x["market"] == "receptions").astype(float),
                         "m_rush": (x["market"] == "rush yds").astype(float),
                         "big_dog": big_dog(x).astype(float)}, index=x.index)


def fit_calibration(x: pd.DataFrame) -> tuple[dict, pd.Series]:
    """P(under) = logistic(const + a*logit(DK no-vig P(under)) + b*[our projection 0-0.5 SD under] + ...), fitted on the 2026 lines that have the
    app's projection; also returns the leave-one-week-out predictions used to check it."""
    from sklearn.linear_model import LogisticRegression
    Xc, y = calib_design(x), x["under_win"].astype(int)
    pred = pd.Series(np.nan, index=x.index)
    for w in sorted(x["week"].unique()):
        m = LogisticRegression(C=1.0, max_iter=1000).fit(Xc[x["week"] != w], y[x["week"] != w])
        pred[x["week"] == w] = m.predict_proba(Xc[x["week"] == w])[:, 1]
    m = LogisticRegression(C=1.0, max_iter=1000).fit(Xc, y)
    return {"const": float(m.intercept_[0]), **{k: float(v) for k, v in zip(Xc.columns, m.coef_[0])}}, pred


def run(cached: bool = False) -> dict:
    if cached and ROWS_CACHE.exists():
        rows = pd.read_parquet(ROWS_CACHE)
    else:
        rows = pd.concat([build_rows(2025), build_rows(2026)], ignore_index=True)
        ROWS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(ROWS_CACHE)
    d = rows[rows["market"].isin(CORE) & rows["under_win"].notna() & rows["p_under_mkt"].notna()].copy()
    res = {"seasons": {}, "built": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    for s in (2025, 2026):
        g = d[d["season"] == s]
        res["seasons"][s] = {"weeks": [int(g["week"].min()), int(g["week"].max())], "always_under": summ(g), "always_over": summ(g, "over"),
                             "market_p_under": 100 * float(g["p_under_mkt"].mean())}
    res["blocks"] = test_blocks(d)
    d["prb"] = pd.cut(d["under_price"], [-1000, -150, -130, -116, -105, 1000], labels=["-150 or shorter", "-149 to -130", "-129 to -116", "-115 to -105", "-104 or longer"])
    res["by_price"] = {f"{b}|{s}": summ(g) for (b, s), g in d.groupby(["prb", "season"], observed=True)}
    x = attach_model(d)
    res["rule_no_model"] = {s: summ(d[(d["season"] == s) & in_rule(d, need_model=False)]) for s in (2025, 2026)}
    res["rule_no_model_no_limits"] = {s: summ(d[(d["season"] == s) & in_rule(d, need_model=False, line_limits=False, vac_limit=False)]) for s in (2025, 2026)}
    # receptions UNDERs in the price window, split by the share of team targets that teammates listed Out / Doubtful take with them
    cap = RULE["max_vac_tgt"]["receptions"]
    rec = d[in_rule(d, need_model=False, vac_limit=False) & (d["market"] == "receptions")]
    res["vac"] = {s: {"kept": summ(rec[(rec["season"] == s) & (rec["vac_tgt"].fillna(0) <= cap)]),
                      "skipped": summ(rec[(rec["season"] == s) & (rec["vac_tgt"].fillna(0) > cap)]),
                      "edge_kept": 100 * float((lambda g: g["under_win"].mean() - g["p_under_mkt"].mean())(rec[(rec["season"] == s) & (rec["vac_tgt"].fillna(0) <= cap)])),
                      "edge_skipped": 100 * float((lambda g: g["under_win"].mean() - g["p_under_mkt"].mean())(rec[(rec["season"] == s) & (rec["vac_tgt"].fillna(0) > cap)]))}
                  for s in (2025, 2026)}
    # price-window UNDERs on big underdogs, no projection filter, both seasons (the evidence for the override)
    pp = d[in_rule(d, need_model=False)]
    res["dog"] = {s: {"dog": summ(pp[(pp["season"] == s) & big_dog(pp)]), "other": summ(pp[(pp["season"] == s) & ~big_dog(pp)])} for s in (2025, 2026)}
    r2 = x[in_rule(x)]
    res["rule"] = {"all": summ(r2), "v4 (weeks 6-9)": summ(r2[r2["model_ver"] == 4]), "v5 (weeks 10-12)": summ(r2[r2["model_ver"] == 5]),
                   "without the underdog override": summ(x[in_rule(x, dog_override=False)]),
                   "added by the underdog override": summ(x[in_rule(x) & ~in_rule(x, dog_override=False)]),
                   "without the line limits": summ(x[in_rule(x, line_limits=False)]),
                   "without the teammates-out limit": summ(x[in_rule(x, vac_limit=False)]),
                   "skipped by the teammates-out limit": summ(x[in_rule(x, vac_limit=False) & ~in_rule(x)]),
                   "model disagrees": summ(x[in_rule(x, need_model=False) & ~in_rule(x)]),
                   "weeks": {int(w): summ(g) for w, g in r2.groupby("week")},
                   "markets": {m: summ(g) for m, g in r2.groupby("market")}}
    coefs, pred = fit_calibration(x)
    x["p_cal"] = pred
    sel = x[in_rule(x)]
    res["calibration"] = {"coef": coefs, "loo_ll": float(_ll(x["under_win"], pred).mean()),
                          "bins": {b: {**summ(g), "mean_p": 100 * float(g["p_cal"].mean())}
                                   for b, g in sel.groupby(pd.cut(sel["p_cal"], [0, .55, .58, .61, 1], labels=["<55", "55-58", "58-61", "61+"]), observed=True)}}
    model = {"version": 1, "fitted": res["built"], "rule": RULE,
             "rule_text": ("UNDER only, in receptions / receiving yards (lines 16+) / rushing yards (lines up to 50.5); DraftKings under price -149 to -105; "
                           "the app's projection (median) below DraftKings' line by 0 to 0.5 outcome SDs, except that a player whose team is a 6+ "
                           "point underdog needs no agreement; and no receptions UNDER when teammates listed Out / Doubtful take more than 8% of the "
                           "team's targets with them."),
             "coef": coefs, "evidence": {"rule": res["rule"]["all"], "rule_no_model": res["rule_no_model"]}}
    MODEL_PATH.write_text(json.dumps(model, indent=1, default=float), encoding="utf-8")
    REPORT_PATH.write_text(report(res), encoding="utf-8")
    return res


def _f(s: dict) -> str:
    if not s or not s.get("n"):
        return "no bets"
    return f"{s['win']:.1f}% of {s['n']:,} [{s['lo']:.1f}, {s['hi']:.1f}], {s['roi']:+.1f}% at the DK price"


def report(res: dict) -> str:
    b = res["blocks"]
    lines = [
        "# Recommended Bets: the audit and the rule",
        "",
        f"Built {res['built']} by `python -m matchup_model.opp.best_bets_study`. Lines are DraftKings closing lines (FanDuel where DraftKings had none). "
        "Win rates carry 95% intervals; returns are at the actual DraftKings price of the side bet. Pushes and players who did not play are left out.",
        "",
        "## 1. The base rates",
        "",
    ]
    for s, v in res["seasons"].items():
        lines.append(f"- {s} (weeks {v['weeks'][0]}-{v['weeks'][1]}): always UNDER {_f(v['always_under'])}; always OVER {_f(v['always_over'])}; "
                     f"the price's own no-vig P(under) averaged {v['market_p_under']:.1f}%.")
    lines += ["", "UNDERs win about 4 points more often than DraftKings' prices imply, in both seasons. That bias is the edge; OVERs lose at the posted prices.", "",
              "## 2. Do trend, matchup, environment or injuries beat the price?", "",
              f"Fitted on 2025 ({b['n_train']:,} lines), scored on 2026 ({b['n_test']:,} lines, never seen). Log loss x1000, negative = better; "
              "95% intervals resample whole games.", "",
              f"- The price re-calibrated on 2025 (it learns the UNDER tilt) vs the raw price: {b['refit_vs_raw'][0]:+.2f} [{b['refit_vs_raw'][1]:+.2f}, {b['refit_vs_raw'][2]:+.2f}]"]
    for blk in b["blocks"]:
        v = blk["vs_price"]
        lines.append(f"- + {blk['block']}: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}] vs the re-calibrated price")
    v = b["everything_vs_price"]
    lines += [f"- + all of them: {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]", "",
              "None of the requested factors improves on the closing price out of sample; together they make it worse (they fit 2025's noise). "
              "The book already prices recent form, the matchup, the game script and the injury report. They are shown on the screen as context only.", "",
              "## 3. The UNDER edge by price", ""]
    for k, s in res["by_price"].items():
        bucket, season = k.split("|")
        lines.append(f"- {bucket}, {season}: {_f(s)}")
    lines += ["", "Plus-money UNDERs lose; -150 and shorter wins often but not enough to pay the juice. -149 to -105 is positive in both seasons.", "",
              "## 4. The rule", "",
              "UNDER only, receptions / receiving yards / rushing yards, DraftKings under price -149 to -105, and the app's projection (median) below the "
              "DraftKings line by 0 to 0.5 outcome SDs. Receiving-yard lines under 16 and rushing lines over 50.5 are skipped: UNDERs on those did not beat "
              "their prices in either season. That limit was added after looking at both seasons, so it is not independently tested.", ""]
    for s, v in res["rule_no_model"].items():
        lines.append(f"- Price part alone (with the line limits), {s}: {_f(v)}; without the line limits {_f(res['rule_no_model_no_limits'][s])}")
    r = res["rule"]
    lines += ["", "### 4b. Teammates out (added 2026-12-02)", "",
              "Receptions UNDERs in the price window, split by the share of the team's targets that teammates listed Out or Doubtful take with them "
              f"(over {100 * RULE['max_vac_tgt']['receptions']:.0f}% = skipped). The cut-off was read off 2025 (anything from 5% to 12% gives the same "
              "split there) and 2026 repeated the direction. Receiving and rushing yards UNDERs show no such drop (logistic per 10 points of vacated "
              "share: receptions -3.1 pts of P(under) [-6.0, -0.3] over both seasons; rec yds -0.2, rush yds +0.9, both inside noise). Our projection is "
              "not biased on these players; the book simply stops shading the over when a teammate is out.", ""]
    for s, v in res["vac"].items():
        lines.append(f"- {s}: kept {_f(v['kept'])} ({v['edge_kept']:+.1f} pts over the price); skipped {_f(v['skipped'])} ({v['edge_skipped']:+.1f} pts)")
    lines += ["", "### 4c. Big underdogs (added 2026-12-03)", "",
              "From a list of six game and role checks fixed before looking (QB change, own Questionable, opponent defenders out, prime time, wind and "
              "cold, the spread; 40 comparisons, `matchup_model/research/ds_projection_tests/rule_context_tests.py`), only the spread passed: UNDERs "
              "on players whose team is a 6+ point underdog beat their price by about 5-6 more points, in both seasons and all three markets "
              "(pooled +5.9 pts of P(under) [+2.1, +9.7]; dropping any one team leaves +3 to +7). Our projection gives these offenses catch-up passing "
              "volume they do not get, so the projection filter was throwing the best of them away. The override keeps the price window, line "
              "limits and teammates-out limit and only drops the projection-agreement condition. Fitted on all 2025 lines and scored on all 2026 "
              "lines, a big-underdog term improves log loss by -0.91 x1000 [-2.92, +1.06]: right direction, same coefficient both seasons "
              "(+0.225 / +0.217), not significant on all lines; the win rates on the bets themselves are below.", ""]
    for s, v in res["dog"].items():
        lines.append(f"- {s}, price-window UNDERs (no projection filter): big underdogs {_f(v['dog'])}; everyone else {_f(v['other'])}")
    lines += ["", f"- 2026 rule without the override {_f(r['without the underdog override'])}; the bets the override adds {_f(r['added by the underdog override'])}",
              "", f"- With the projection filter, 2026 weeks 6-12: {_f(r['all'])} (without the line limits {_f(r['without the line limits'])}; "
              f"without the teammates-out limit {_f(r['without the teammates-out limit'])}; the bets it skips {_f(r['skipped by the teammates-out limit'])})",
              f"  - v4 weeks 6-9: {_f(r['v4 (weeks 6-9)'])}; v5 weeks 10-12: {_f(r['v5 (weeks 10-12)'])}",
              f"  - same price window where the projection disagrees: {_f(r['model disagrees'])}",
              "  - week by week: " + "; ".join(f"wk{w} {v['win']:.0f}% ({v['n']})" for w, v in r["weeks"].items()),
              "  - by market: " + "; ".join(f"{m} {_f(v)}" for m, v in r["markets"].items()),
              "",
              "The projection filter was chosen on 2026 itself (2025 has no logged projections), so it has no fully independent check yet: weeks 13+ are "
              "the forward test. The price part is checked across two seasons.", "",
              "## 5. The win chance shown per bet", "",
              "P(under) = logistic(const + a*logit(DraftKings no-vig P(under)) + b*[projection agrees] + ...), fitted on the 2026 lines with the app's "
              f"projection; leave-one-week-out log loss {res['calibration']['loo_ll']:.5f}. Coefficients: "
              + ", ".join(f"{k} {v:+.3f}" for k, v in res["calibration"]["coef"].items()) + ".", "",
              "Rule bets by the leave-one-week-out probability: " + "; ".join(f"{k}%: {_f(v)} (mean shown {v['mean_p']:.1f}%)"
                                                                              for k, v in res["calibration"]["bins"].items()), "",
              "## 6. Parlays", "",
              "Legs on different games, so DraftKings prices them as the product of the legs and they are close to independent. Hit chance = the product "
              "of the legs' probabilities. At ~58% a leg, two legs hit about a third of the time and six about one time in 25-30.", ""]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(cached="--cached" in sys.argv)
    print(REPORT_PATH.read_text(encoding="utf-8"))
