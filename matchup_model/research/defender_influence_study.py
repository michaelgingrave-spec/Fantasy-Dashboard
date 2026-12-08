"""Is there a player-to-player defensive signal? (individual defenders, and receiver x defender pairs)

    python -m matchup_model.research.defender_influence_study      # writes matchup_model/research/defender_influence_report.md

Earlier work (matchup_study_verdict.md, ds_projection_tests/README.md) found that team-level defensive *scheme* tables add
nothing to a receiver's projection. This asks the next question: do specific defensive PLAYERS move receiver production,
either in general (a defender who lowers what every opposing receiver does) or for specific receiver x defender pairs.

Data (free, nflverse, cached in the git-ignored data/dfs/nflverse/):
  pbp/play_by_play_{Y}.parquet              every dropback, the targeted receiver, yards / catch / TD / EPA
  pbp_participation/pbp_participation_{Y}   the 11 defenders on the field for every play (2021 is ~91% filled)
  players/players.parquet                   positions
Seasons 2021-2025, regular season. Coverage ASSIGNMENTS (who guarded whom) are not public: "facing" a defender here
means the defender was on the field for the receiver's dropbacks.

Outcome: receiving PPR points produced on the play (catch 1 + 0.1 x yards + 6 x TD; 0 on incompletions and sacks),
i.e. what a defense gives up to the receivers it faces. EPA per dropback is the secondary outcome.

Tests
  1. Individual defenders, stability. Ridge (RAPM-style) rating of every defender per season, fitted separately on odd
     and even weeks. If defenders have their own effect, the two halves agree. Reported raw (includes team quality,
     which the defender shares with his teammates) and within-team (each rating minus his team's snap-weighted mean,
     i.e. "who on this defense matters"). Plus the cleanest version: defenders who CHANGED teams - does last season's
     rating follow him to the new team?
  2. Projection value. Prior-season defender ratings x who actually played this game, minus the defense's normal
     lineup, against opposing WR/TE points beyond what the offense and the defense's season usually produce. Plus the
     simple "a top-2 CB (by snaps) missed the game" version, split by how good that CB rated the year before.
  3. Receiver x defender pairs. A receiver's game residual (PPR points minus his own season level, adjusted for the
     defense's season allowance) when the same CB / S was on the field for most of his dropbacks in two or more games.
     Does the residual in one meeting predict the next, more than for the same receiver in unrelated game pairs?
     Also receiver x defense team (the "he owns that team" idea), and pairs where the defender switched teams between
     meetings (pure player-to-player, the team changed).

Intervals: bootstrap over clusters (receivers for test 3, team-games for test 2), 1,000 draws, 95%.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

from matchup_model.config import ROOT
from matchup_model.opp.data import _download

CACHE = ROOT / "data" / "dfs" / "nflverse"
CACHE.mkdir(parents=True, exist_ok=True)
REL = "https://github.com/nflverse/nflverse-data/releases/download"
SEASONS = [2021, 2022, 2023, 2024, 2025]
REPORT = Path(__file__).resolve().parent / "defender_influence_report.md"
RNG = np.random.default_rng(20261208)
ALPHA = 400.0          # ridge penalty (in dropbacks); see sensitivity line in the report
MIN_HALF = 150         # dropbacks on field per half for a defender to enter the odd/even comparison
MIN_SEASON = 300       # dropbacks on field per season for the mover / prior-rating tests
NBOOT = 1000


# ----------------------------------------------------------------------------- data
def fetch() -> None:
    jobs = []
    for y in SEASONS:
        jobs.append((f"{REL}/pbp/play_by_play_{y}.parquet", CACHE / f"pbp_{y}.parquet"))
        jobs.append((f"{REL}/pbp_participation/pbp_participation_{y}.parquet", CACHE / f"part_{y}.parquet"))
    jobs.append((f"{REL}/players/players.parquet", CACHE / "players_master.parquet"))
    for url, dest in jobs:
        if not dest.exists():
            print("  +", dest.name)
            _download(url, dest)


_POS = {"CB": "CB", "DB": "CB", "S": "S", "SS": "S", "FS": "S", "SAF": "S",
        "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB",
        "DE": "DL", "DT": "DL", "NT": "DL", "DL": "DL"}


def positions(part_all: pd.DataFrame) -> pd.Series:
    """gsis id -> CB / S / LB / DL. 2024+ participation carries the position per play (most reliable);
    earlier players fall back to the nflverse players file."""
    m = pd.read_parquet(CACHE / "players_master.parquet", columns=["gsis_id", "position", "ngs_position", "pff_position"])
    base = {}
    for r in m.itertuples(index=False):
        p = _POS.get(str(r.ngs_position or "")) or _POS.get(str(r.pff_position or "")) or _POS.get(str(r.position or ""))
        if p:
            base[r.gsis_id] = p
    rec = part_all.dropna(subset=["defense_positions"])
    rec = rec[rec.defense_positions.str.len() > 0]
    if len(rec):
        ids = rec.defense_players.str.split(";").explode()
        ps = rec.defense_positions.str.split(";").explode()
        t = pd.DataFrame({"id": ids.values, "p": ps.map(_POS).values}).dropna()
        mode = t.groupby("id").p.agg(lambda s: s.value_counts().index[0])
        base.update(mode.to_dict())
    return pd.Series(base)


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Returns plays (one row per dropback with outcome), on-field rows (play x defender), receiver on-field rows."""
    fetch()
    cols = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "play_type", "qb_dropback",
            "two_point_attempt", "complete_pass", "receiving_yards", "pass_touchdown", "receiver_player_id", "epa",
            "down", "ydstogo", "yardline_100", "score_differential"]
    plays, parts = [], []
    for y in SEASONS:
        p = pd.read_parquet(CACHE / f"pbp_{y}.parquet", columns=cols)
        p = p[(p.season_type == "REG") & (p.play_type == "pass") & (p.qb_dropback == 1) & (p.two_point_attempt != 1)]
        pa = pd.read_parquet(CACHE / f"part_{y}.parquet")
        pa = pa.rename(columns={"nflverse_game_id": "game_id"})
        pa["play_id"] = pa.play_id.astype(float)
        p["play_id"] = p.play_id.astype(float)
        keep = ["game_id", "play_id", "defense_players", "offense_players"]
        keep += [c for c in ("defense_positions",) if c in pa.columns]
        p = p.merge(pa[keep], on=["game_id", "play_id"], how="inner")
        p = p[p.defense_players.fillna("").str.count(";") >= 9]   # 10-11 listed defenders
        plays.append(p)
        parts.append(pa[keep].assign(season=y))
    plays = pd.concat(plays, ignore_index=True)
    plays["fp"] = (plays.complete_pass.fillna(0) * (1 + 0.1 * plays.receiving_yards.fillna(0))
                   + 6 * plays.pass_touchdown.fillna(0))
    plays["epa"] = plays.epa.fillna(0)
    # situation cell: down x distance x field zone x score state. Ratings are fitted on the outcome minus the cell
    # mean, so a defender who only plays on 3rd-and-long is not credited for what the situation does.
    sit = (plays.down.fillna(1).astype(int).astype(str)
           + pd.cut(plays.ydstogo, [-1, 3, 7, 12, 99], labels=list("abcd")).astype(str)
           + pd.cut(plays.yardline_100, [-1, 10, 20, 50, 100], labels=list("rzmo")).astype(str)
           + pd.cut(plays.score_differential.fillna(0), [-99, -9, 8, 99], labels=list("-=+")).astype(str))
    plays["sit"] = sit
    for c in ("fp", "epa"):
        plays[c + "_s"] = plays[c] - plays.groupby("sit")[c].transform("mean")
    plays["pid"] = np.arange(len(plays))
    pos = positions(pd.concat(parts, ignore_index=True) if "defense_positions" in parts[-1] else plays)
    return plays, pos


def onfield(plays: pd.DataFrame, col: str = "defense_players") -> pd.DataFrame:
    s = plays[col].str.split(";")
    ex = plays[["pid"]].assign(pl=s).explode("pl")
    return ex[ex.pl.notna() & (ex.pl.str.len() > 3)].rename(columns={"pl": "player"})


# ----------------------------------------------------------------------------- ridge ratings
def ratings(plays: pd.DataFrame, of: pd.DataFrame, y: str = "fp", alpha: float = ALPHA) -> pd.DataFrame:
    """Ridge rating per defender: points allowed per dropback vs average with him on the field (negative = good
    defender). The outcome is first centred on the offense-season mean so offense quality is removed."""
    if plays.empty:
        return pd.DataFrame(columns=["player", "beta", "n"])
    ys = plays[y + "_s"] if y + "_s" in plays else plays[y]
    yy = ys - ys.groupby([plays.season, plays.posteam]).transform("mean")
    idx = pd.Series(np.arange(len(plays)), index=plays.pid.values)
    o = of[of.pid.isin(idx.index)]
    players = pd.Index(o.player.unique())
    X = sparse.csr_matrix((np.ones(len(o)), (idx.loc[o.pid].values, players.get_indexer(o.player))),
                          shape=(len(plays), len(players)))
    r = Ridge(alpha=alpha, fit_intercept=True).fit(X, yy.values)
    n = np.asarray(X.sum(axis=0)).ravel()
    return pd.DataFrame({"player": players, "beta": r.coef_, "n": n})


def team_of(plays: pd.DataFrame, of: pd.DataFrame) -> pd.DataFrame:
    """Defender's main team in each season (most dropbacks)."""
    t = of.merge(plays[["pid", "season", "defteam"]], on="pid")
    c = t.groupby(["season", "player", "defteam"]).size().rename("n").reset_index()
    return c.sort_values("n").drop_duplicates(["season", "player"], keep="last")


def within_team(r: pd.DataFrame, teams: pd.DataFrame, season: int) -> pd.DataFrame:
    r = r.merge(teams[teams.season == season][["player", "defteam"]], on="player", how="left")
    w = r.groupby("defteam").apply(lambda g: np.average(g.beta, weights=g.n), include_groups=False).rename("team_mean")
    r = r.merge(w, left_on="defteam", right_index=True, how="left")
    r["beta_w"] = r.beta - r.team_mean
    return r


def corr_ci(x, y) -> tuple[float, float, float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 5:
        return (np.nan, np.nan, np.nan, n)
    r = np.corrcoef(x, y)[0, 1]
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return (r, math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se), n)


def f(t) -> str:
    r, lo, hi, n = t
    return f"{r:+.3f} [{lo:+.3f}, {hi:+.3f}] (n={n})"


# ----------------------------------------------------------------------------- test 1
def test1(plays, of, pos, teams) -> tuple[list[str], dict]:
    out = ["## 1. Do individual defenders have a stable effect?", "",
           "Each defender rated twice per season, once on odd weeks and once on even weeks (ridge, offense-season "
           "centred). Correlation of the two ratings across defenders with at least "
           f"{MIN_HALF} dropbacks on the field in each half. Raw = includes his team's quality; within-team = his rating "
           "minus his defense's snap-weighted mean (does he matter more or less than his teammates).", "",
           "| Outcome | Group | Raw odd vs even | Within-team odd vs even |", "|---|---|---|---|"]
    full = {}
    for yv in ("fp", "epa"):
        rows = {g: [] for g in ("CB", "S", "LB", "DL", "all")}
        for s in SEASONS:
            ps = plays[plays.season == s]
            halves = []
            for odd in (1, 0):
                h = ps[(ps.week % 2) == odd]
                r = within_team(ratings(h, of, yv), teams, s)
                halves.append(r)
            m = halves[0].merge(halves[1], on="player", suffixes=("_o", "_e"))
            m = m[(m.n_o >= MIN_HALF) & (m.n_e >= MIN_HALF)]
            m["pos"] = m.player.map(pos)
            m["season"] = s
            for g in rows:
                rows[g].append(m if g == "all" else m[m.pos == g])
            full[(yv, s)] = within_team(ratings(ps, of, yv), teams, s).assign(pos=lambda d: d.player.map(pos))
        for g, lst in rows.items():
            m = pd.concat(lst)
            out.append(f"| {yv} | {g} | {f(corr_ci(m.beta_o, m.beta_e))} | {f(corr_ci(m.beta_w_o, m.beta_w_e))} |")
    # sensitivity to the penalty
    s = 2024
    ps = plays[plays.season == s]
    sens = []
    for a in (100.0, 1600.0):
        hs = [within_team(ratings(ps[(ps.week % 2) == o], of, "fp", a), teams, s) for o in (1, 0)]
        m = hs[0].merge(hs[1], on="player", suffixes=("_o", "_e"))
        m = m[(m.n_o >= MIN_HALF) & (m.n_e >= MIN_HALF)]
        sens.append(f"alpha {a:.0f}: raw {f(corr_ci(m.beta_o, m.beta_e))}, within {f(corr_ci(m.beta_w_o, m.beta_w_e))}")
    out += ["", f"Penalty check (2024, fp; main runs use alpha {ALPHA:.0f}): " + "; ".join(sens) + "."]

    # movers: does the rating follow him to a new team?
    out += ["", "### Defenders who changed teams", "",
            f"Season-long rating in year Y vs year Y+1 (at least {MIN_SEASON} dropbacks each season). If the effect "
            "is his own, it should follow him; if it is team context, it should not.", "",
            "| Outcome | Group | Stayed with team | Changed team |", "|---|---|---|---|"]
    for yv in ("fp", "epa"):
        pairs = []
        for s in SEASONS[:-1]:
            a, b = full[(yv, s)], full[(yv, s + 1)]
            m = a.merge(b, on="player", suffixes=("_a", "_b"))
            m = m[(m.n_a >= MIN_SEASON) & (m.n_b >= MIN_SEASON)]
            pairs.append(m)
        m = pd.concat(pairs)
        m["moved"] = m.defteam_a != m.defteam_b
        for g in ("CB", "S", "all"):
            mm = m if g == "all" else m[m.pos_a == g]
            st, mv = mm[~mm.moved], mm[mm.moved]
            out.append(f"| {yv} | {g} | raw {f(corr_ci(st.beta_a, st.beta_b))}; within {f(corr_ci(st.beta_w_a, st.beta_w_b))} "
                       f"| raw {f(corr_ci(mv.beta_a, mv.beta_b))}; within {f(corr_ci(mv.beta_w_a, mv.beta_w_b))} |")
    return out, full


# ----------------------------------------------------------------------------- test 2
def boot_slope(x, y, cl, n=NBOOT) -> tuple[float, float, float]:
    x, y, cl = np.asarray(x, float), np.asarray(y, float), np.asarray(cl)
    b = np.polyfit(x, y, 1)[0]
    u, inv = np.unique(cl, return_inverse=True)
    groups = [np.where(inv == k)[0] for k in range(len(u))]
    bs = []
    for _ in range(n):
        pick = np.concatenate([groups[k] for k in RNG.integers(0, len(groups), len(groups))])
        if np.std(x[pick]) > 0:
            bs.append(np.polyfit(x[pick], y[pick], 1)[0])
    return b, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def boot_mean(y, cl, n=NBOOT) -> tuple[float, float, float]:
    y, cl = np.asarray(y, float), np.asarray(cl)
    u, inv = np.unique(cl, return_inverse=True)
    sums = np.bincount(inv, weights=y)
    cnts = np.bincount(inv)
    bs = []
    for _ in range(n):
        k = RNG.integers(0, len(u), len(u))
        bs.append(sums[k].sum() / cnts[k].sum())
    return y.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def team_games(plays: pd.DataFrame) -> pd.DataFrame:
    """Defense-game: WR/TE+RB receiving points allowed, residual vs offense and defense season levels (leave-one-out)."""
    g = plays.groupby(["season", "week", "game_id", "posteam", "defteam"]).agg(fp=("fp", "sum"), db=("pid", "size")).reset_index()

    def loo(col):
        s = g.groupby(["season", col]).fp.transform("sum")
        c = g.groupby(["season", col]).fp.transform("size")
        return (s - g.fp) / (c - 1)
    lg = g.groupby("season").fp.transform("mean")
    g["exp"] = loo("posteam") + loo("defteam") - lg
    g["res"] = g.fp - g["exp"]
    return g


def test2(plays, of, pos, full) -> list[str]:
    out = ["## 2. Does knowing which defenders played improve the forecast?", "",
           "For each defense-game in 2022-2025: lineup score = sum over its defenders of (last season's rating x his "
           "share of this game's dropbacks); minus the same defense's average lineup score that season. Positive = a "
           "weaker-than-usual lineup took the field (e.g. a good CB missing). Outcome = receiving PPR points allowed "
           "beyond the offense's and the defense's season level (leave-one-out). If players matter, the slope is about "
           "+1 (one point of rating = one point allowed); 0 means the lineup adds nothing to the team-level number.", "",
           "| Outcome | Defenders used | Slope [95%] | Games |", "|---|---|---|---|"]
    g = team_games(plays)
    share = of.merge(plays[["pid", "game_id", "defteam", "season"]], on="pid")
    share = share.groupby(["game_id", "defteam", "season", "player"]).size().rename("k").reset_index()
    share = share.merge(g[["game_id", "defteam", "db"]], on=["game_id", "defteam"])
    share["sh"] = share.k / share.db
    share["pos"] = share.player.map(pos)
    for grp in ("all", "CB+S"):
        rows = []
        for s in SEASONS[1:]:
            prev = full[("fp", s - 1)]
            prev = prev[prev.n >= MIN_SEASON][["player", "beta"]]
            sh = share[share.season == s]
            if grp != "all":
                sh = sh[sh.pos.isin(["CB", "S"])]
            sh = sh.merge(prev, on="player", how="inner")
            sc = (sh.beta * sh.sh).groupby([sh.game_id, sh.defteam]).sum().rename("lineup").reset_index()
            gg = g[g.season == s].merge(sc, on=["game_id", "defteam"], how="left").fillna({"lineup": 0})
            gg["delta"] = gg.lineup - gg.groupby("defteam").lineup.transform("mean")
            gg["delta_pts"] = gg.delta * gg.db     # rating is per dropback -> points per game
            rows.append(gg)
        gg = pd.concat(rows)
        b = boot_slope(gg.delta_pts, gg.res, gg.game_id)
        out.append(f"| fp | {grp} | {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}] | {len(gg)} |")
        out.append(f"|  | SD of lineup delta | {gg.delta_pts.std():.2f} pts/game (residual SD {gg.res.std():.1f}) | |")

    # top-2 CB missing
    out += ["", "### A top-2 cornerback missed the game", "",
            "Top-2 CB = the two CBs with the most dropbacks for that defense in its PRIOR games of the season (weeks "
            "4+). Missed = on the field for under 20% of this game's dropbacks. Outcome as above (points beyond the "
            "offense's and defense's season level). Split by the missing CB's rating the season before.", "",
            "| Games | Residual pts allowed [95%] | n |", "|---|---|---|"]
    cb = share[share.pos == "CB"].merge(g[["game_id", "defteam", "week", "season"]], on=["game_id", "defteam", "season"])
    recs = []
    for (s, t), d in g.groupby(["season", "defteam"]):
        d = d.sort_values("week")
        c = cb[(cb.season == s) & (cb.defteam == t)]
        for _, row in d.iterrows():
            if row.week < 4:
                continue
            prior = c[c.week < row.week].groupby("player").k.sum().sort_values(ascending=False)
            if len(prior) < 2:
                continue
            top = prior.index[:2]
            now = c[(c.week == row.week)].set_index("player").sh
            for p in top:
                recs.append({"season": s, "game_id": row.game_id, "defteam": t, "player": p,
                             "missed": float(now.get(p, 0.0)) < 0.2, "res": row.res})
    r = pd.DataFrame(recs)
    prevr = pd.concat([full[("fp", s - 1)][["player", "beta", "n"]].assign(season=s) for s in SEASONS[1:]])
    r = r.merge(prevr, on=["season", "player"], how="left")
    r = r.drop_duplicates(["game_id", "defteam", "player"])
    out.append(f"| Both top-2 CBs played | {fmt3(boot_mean(r[~r.missed].res, r[~r.missed].game_id))} | {int((~r.missed).sum())} |")
    m = r[r.missed]
    out.append(f"| A top-2 CB missed | {fmt3(boot_mean(m.res, m.game_id))} | {len(m)} |")
    good = m[(m.n >= MIN_SEASON) & (m.beta <= m.beta.quantile(1 / 3))]
    bad = m[(m.n >= MIN_SEASON) & (m.beta >= m.beta.quantile(2 / 3))]
    if len(good) > 10:
        out.append(f"| ... missing CB rated in the best third last year | {fmt3(boot_mean(good.res, good.game_id))} | {len(good)} |")
    if len(bad) > 10:
        out.append(f"| ... missing CB rated in the worst third last year | {fmt3(boot_mean(bad.res, bad.game_id))} | {len(bad)} |")
    return out


def fmt3(t) -> str:
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


# ----------------------------------------------------------------------------- test 3
def receiver_games(plays: pd.DataFrame) -> pd.DataFrame:
    """Receiver-game for WR/TE who were on the field for >= 15 dropbacks; PPR receiving points, residual."""
    pos = pd.read_parquet(CACHE / "players_master.parquet", columns=["gsis_id", "position"]).set_index("gsis_id").position
    on = onfield(plays, "offense_players")
    on["rpos"] = on.player.map(pos)
    on = on[on.rpos.isin(["WR", "TE"])]
    on = on.merge(plays[["pid", "season", "week", "game_id", "posteam", "defteam", "receiver_player_id", "fp"]], on="pid")
    on["mine"] = np.where(on.receiver_player_id == on.player, on.fp, 0.0)
    rg = on.groupby(["season", "week", "game_id", "posteam", "defteam", "player", "rpos"]).agg(
        db=("pid", "size"), pts=("mine", "sum")).reset_index()
    rg = rg[rg.db >= 15]
    # expectation: his own season points-per-dropback (leave-one-out) x dropbacks, scaled by the defense's allowance
    s_pts = rg.groupby(["season", "player"]).pts.transform("sum") - rg.pts
    s_db = rg.groupby(["season", "player"]).db.transform("sum") - rg.db
    rg["ppd"] = s_pts / s_db.replace(0, np.nan)
    rg["n_games"] = rg.groupby(["season", "player"]).pts.transform("size")
    rg = rg[rg.n_games >= 5]
    rg["base"] = rg.ppd * rg.db
    # defense allowance to this position, relative to expectation, leave-one-game-out
    rg["gap"] = rg.pts - rg.base
    # defense allowance from its games against OTHER offenses only: a division rematch then does not enter the
    # adjustment of its partner game (which would force a negative correlation between the two meetings).
    # Expressed per receiver: mean gap per receiver-game allowed.
    dsum = rg.groupby(["season", "defteam", "rpos"]).gap.transform("sum")
    dcnt = rg.groupby(["season", "defteam", "rpos"]).gap.transform("size")
    osum = rg.groupby(["season", "defteam", "rpos", "posteam"]).gap.transform("sum")
    ocnt = rg.groupby(["season", "defteam", "rpos", "posteam"]).gap.transform("size")
    rg["def_adj"] = (dsum - osum) / (dcnt - ocnt).replace(0, np.nan)
    rg["res"] = rg.pts - rg.base - rg.def_adj.fillna(0)
    rg["rg_id"] = np.arange(len(rg))
    return rg, on


def test3(plays, of, pos) -> list[str]:
    rg, on = receiver_games(plays)
    # defender share of the receiver's dropbacks in that game
    o = on.merge(rg[["game_id", "player", "rg_id", "db"]], on=["game_id", "player"])
    d = o[["pid", "rg_id", "db"]].merge(of.rename(columns={"player": "defender"}), on="pid")
    d = d.groupby(["rg_id", "defender", "db"]).size().rename("k").reset_index()
    d = d[d.k / d.db >= 0.6]
    d["dpos"] = d.defender.map(pos)
    d = d.merge(rg[["rg_id", "player", "rpos", "season", "week", "defteam", "res"]], on="rg_id")
    out = ["## 3. Receiver x defender pairs: does a matchup repeat?", "",
           "Unit: a receiver's game residual (receiving PPR points minus his own season rate x his dropbacks, adjusted "
           "for the defense's season allowance to his position, both leave-one-game-out). A receiver 'faced' a "
           "defender when the defender was on the field for at least 60% of the receiver's dropbacks. For every pair "
           "that met in two or more games, the correlation of the residuals across meetings, against a control: the "
           "same receiver's residuals in pairs of games against DIFFERENT defenses (same construction, so the "
           "leave-one-out bias is identical). Pair-specific signal = pair correlation minus control.", "",
           "| Pairing | Meetings (game pairs) | Receivers | Residual correlation [95%] | Control | Signal [95%] |",
           "|---|---|---|---|---|---|"]

    def game_pairs(df, key):
        p = df.merge(df, on=key, suffixes=("_1", "_2"))
        return p[p.rg_id_1 < p.rg_id_2]

    def control(pairs):
        """Same receivers, games against different defenses, with the same mix of same-season / cross-season
        pairs as the target set (the receiver's own leave-one-out level only links same-season games)."""
        r = rg[rg.player.isin(pairs.player.unique())][["rg_id", "player", "defteam", "season", "res"]]
        p = r.merge(r, on="player", suffixes=("_1", "_2"))
        p = p[(p.rg_id_1 < p.rg_id_2) & (p.defteam_1 != p.defteam_2)]
        same_t = (pairs.season_1 == pairs.season_2)
        same_c = (p.season_1 == p.season_2)
        k = 5
        parts = []
        for flag, n in ((True, int(same_t.sum())), (False, int((~same_t).sum()))):
            pool = p[same_c == flag]
            if n and len(pool):
                parts.append(pool.sample(min(len(pool), n * k), random_state=1))
        return pd.concat(parts)

    def boot_corr_diff(p, c):
        cl_p, cl_c = p.player.values, c.player.values
        up = np.unique(np.concatenate([cl_p, cl_c]))
        ip = pd.Series(range(len(up)), index=up)
        gp = ip.loc[cl_p].values
        gc = ip.loc[cl_c].values
        xp, yp = p.res_1.values, p.res_2.values
        xc, yc = c.res_1.values, c.res_2.values
        bp = [np.where(gp == k)[0] for k in range(len(up))]
        bc = [np.where(gc == k)[0] for k in range(len(up))]
        rp, rc, dd = [], [], []
        for _ in range(NBOOT):
            k = RNG.integers(0, len(up), len(up))
            a = np.concatenate([bp[i] for i in k])
            b = np.concatenate([bc[i] for i in k])
            if len(a) < 5 or len(b) < 5:
                continue
            c1 = np.corrcoef(xp[a], yp[a])[0, 1]
            c2 = np.corrcoef(xc[b], yc[b])[0, 1]
            rp.append(c1); rc.append(c2); dd.append(c1 - c2)
        pc = np.corrcoef(xp, yp)[0, 1]
        cc = np.corrcoef(xc, yc)[0, 1]
        q = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5))
        return pc, q(rp), cc, pc - cc, q(dd)

    def row(name, pairs):
        if len(pairs) < 30:
            out.append(f"| {name} | {len(pairs)} | | too few | | |")
            return
        pairs = pairs.rename(columns={"player_1": "player"}) if "player_1" in pairs.columns else pairs
        pairs = pairs.drop_duplicates(["rg_id_1", "rg_id_2"])
        c = control(pairs)
        pc, pci, cc, dd, dci = boot_corr_diff(pairs, c)
        out.append(f"| {name} | {len(pairs)} | {pairs.player.nunique()} | {pc:+.3f} [{pci[0]:+.3f}, {pci[1]:+.3f}] "
                   f"| {cc:+.3f} | {dd:+.3f} [{dci[0]:+.3f}, {dci[1]:+.3f}] |")
        return pairs

    base = d[["rg_id", "player", "rpos", "defender", "dpos", "defteam", "res", "season", "week"]]
    for label, filt in [("WR x CB", (base.rpos == "WR") & (base.dpos == "CB")),
                        ("WR x S", (base.rpos == "WR") & (base.dpos == "S")),
                        ("TE x S", (base.rpos == "TE") & (base.dpos == "S")),
                        ("TE x LB", (base.rpos == "TE") & (base.dpos == "LB"))]:
        b = base[filt]
        p = game_pairs(b, ["player", "defender"])
        row(label, p)
        if label == "WR x CB":
            p_moved = p[p.defteam_1 != p.defteam_2]
            row("WR x CB, the CB had changed teams", p_moved)
            row("WR x CB, same season (division rematch)", p[p.season_1 == p.season_2])
            row("WR x CB, different seasons", p[p.season_1 != p.season_2])
    # receiver x defense team (folk-lore: 'he owns that team')
    rt = rg[["rg_id", "player", "defteam", "res", "season"]]
    p = rt.merge(rt, on=["player", "defteam"], suffixes=("_1", "_2"))
    p = p[p.rg_id_1 < p.rg_id_2]
    row("WR/TE x defense team (any defenders)", p)

    # specific pairs: does a history of 2+ big meetings predict the next one?
    out += ["", "### Specific pairs with a track record", "",
            "WR x CB pairs that met at least three times. Mean residual of all meetings before the last vs the last "
            "meeting. If some receivers really own (or are owned by) a specific CB, the slope is positive.", ""]
    b = base[(base.rpos == "WR") & (base.dpos == "CB")].sort_values(["season", "week"])
    gp = b.groupby(["player", "defender"])
    recs = []
    for (r_, c_), gdf in gp:
        if len(gdf) < 3:
            continue
        recs.append({"player": r_, "defender": c_, "before": gdf.res.iloc[:-1].mean(), "last": gdf.res.iloc[-1],
                     "n": len(gdf)})
    t = pd.DataFrame(recs)
    if len(t) > 20:
        sl = boot_slope(t.before, t["last"], t.player)
        out.append(f"{len(t)} pairs ({t.player.nunique()} receivers, {t.defender.nunique()} CBs). Slope of last "
                   f"meeting on history: {sl[0]:+.3f} [{sl[1]:+.3f}, {sl[2]:+.3f}]. ")
        # the most extreme histories, and what happened next
        names = pd.read_parquet(CACHE / "players_master.parquet", columns=["gsis_id", "display_name"]).set_index("gsis_id").display_name
        t["receiver"] = t.player.map(names)
        t["cb"] = t.defender.map(names)
        top = t[t.n >= 3].sort_values("before")
        ext = pd.concat([top.head(8), top.tail(8)])
        hi = top.tail(25)
        lo = top.head(25)
        out.append(f"The 25 pairs with the best history for the receiver (mean {hi.before.mean():+.1f} pts) went "
                   f"{hi['last'].mean():+.1f} in the next meeting; the 25 worst ({lo.before.mean():+.1f}) went "
                   f"{lo['last'].mean():+.1f}. (Residual SD of one game: {rg.res.std():.1f} pts.)")
        out += ["", "| Receiver | CB | Meetings | Mean residual before | Last meeting |", "|---|---|---|---|---|"]
        for r in ext.itertuples():
            out.append(f"| {r.receiver} | {r.cb} | {r.n} | {r.before:+.1f} | {r.last:+.1f} |")
    return out


VERDICT = """## Verdict (written 2026-12-08 from the tables below; re-running refreshes the tables, not this text)

**No usable player-to-player signal. Individual defenders do differ a little, but too little to measure from a season of
games, and specific receiver x defender (or receiver x team) matchups do not repeat at all. Nothing here should change a
projection.**

1. **Receiver vs a specific defender: nothing.** 5,416 repeat meetings of 207 WRs with the same CB (same CB on the field
   for 60%+ of his dropbacks in both games): residuals in one meeting predict the next no better than two unrelated games
   of the same receiver (difference -0.002 [-0.030, +0.026]). Same for WR x S, TE x S, TE x LB, for the CB after he
   changed teams (+0.032 [-0.028, +0.090]), and for receiver x defense team, the "he always kills that team" idea
   (+0.003 [-0.019, +0.027], 9,270 meetings). Pairs with a history: the 25 WR x CB pairs where the receiver had beaten
   his normal by +11.6 points per meeting went +0.8 in the next one; the 25 worst (-10.9) went -1.2. Pure regression to
   the mean (slope -0.02 [-0.12, +0.08]). The interval rules out a pair-specific effect with an SD of more than about
   1 PPR point a game (a one-game residual has SD 6.6), so any real one is too small to project.
2. **Individual defenders: a faint, real-looking but unstable effect.** Rating every defender on odd weeks and again on
   even weeks, the two agree at +0.07 [+0.02, +0.12] (within his own team, controlled for down, distance, field
   position, score and the offense); CBs the most at +0.12 [+0.02, +0.22]; safeties, LBs and DL not distinguishable from
   0. That makes a full season's rating about 13% signal and 87% noise. It does not carry into the next season for
   players who stayed (-0.02) and only loosely for those who moved (+0.14 [-0.00, +0.28], 183 players), and on 2024 alone it
   is 0 at every penalty tried. There is something there for cornerbacks, but a season of data cannot tell you which
   cornerbacks.
3. **For projections: who actually played adds about nothing.** Using last season's defender ratings and who was on
   the field (which is MORE than a forecaster knows before kickoff), the lineup change moves the forecast of what the
   whole receiving group scores by about 1 point a game (SD), against a game-to-game residual of 15.5. The fitted
   slope is +0.33 [-0.33, +1.00] (CB + S only +0.52 [-0.30, +1.36]), so even at full strength it would explain under
   0.5% of the variance. The plain version, a top-2 CB missing the game: opposing receivers scored +0.86 [-0.43, +2.15]
   points above their expectation in total, vs -0.42 when both played, split across 3-4 receivers. It made no difference
   whether the missing CB had rated well (+1.9) or badly (+2.7) the year before: the absence of a starter matters a
   bit, the rating of who is missing does not.

**How this fits with earlier work:** the team-scheme tables add nothing (matchup_study_verdict.md), and neither does
going down to the individual players. The one partial lead is the "opponent secondary out" angle, already tested on the
betting side in ds_projection_tests (round 2: no), and point 3 agrees: about 1 point for the whole receiving group.

**Limits:** public data does not say who covered whom. "Facing" a CB means sharing the field for most dropbacks, so a
true shadow matchup (one CB following one WR) is diluted by the two or three CBs a receiver sees. The Data Suite's
`/defense/cornerbacks` and `/defense/shadow-index` pages (in the subscription, see data_suite_guide.md) track coverage
by defender and would be the way to test shadow matchups directly; that needs a signed-in browser pull. 2021
participation is 91% complete. Seasons 2021-2025, regular season only.
"""


def main() -> None:
    plays, pos = load()
    of = onfield(plays)
    teams = team_of(plays, of)
    print(f"{len(plays):,} dropbacks, {of.player.nunique():,} defenders")
    t1, full = test1(plays, of, pos, teams)
    print("test 1 done")
    t2 = test2(plays, of, pos, full)
    print("test 2 done")
    t3 = test3(plays, of, pos)
    print("test 3 done")
    head = ["# Player-to-player defensive influence (generated by defender_influence_study.py)", "",
            f"{len(plays):,} regular-season dropbacks 2021-2025 with the defenders on the field (nflverse participation), "
            f"{of.player.nunique():,} defenders. Receiving PPR points per dropback: mean {plays.fp.mean():.3f}, SD "
            f"{plays.fp.std():.2f}.", ""]
    REPORT.write_text("\n".join(head + [VERDICT, ""] + t1 + [""] + t2 + [""] + t3) + "\n")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
