"""Do coverage scheme and defensive efficiency matter for SPECIFIC offensive players?

    python -m matchup_model.research.player_sensitivity_study select     # 2022-2024 only: Family A + the frozen lists
    python -m matchup_model.research.player_sensitivity_study evaluate   # 2025 / 2026: Families B and C + the report

The plan, the 82 decision tests and the acceptance bar are in player_sensitivity_prereg.md (committed before any of this
ran). `select` never reads a 2025 or 2026 outcome: it writes player_sensitivity_frozen.csv, which is committed before
`evaluate` runs.

Earlier work graded matchups across everyone and found nothing (matchup_study_verdict.md, ds_projection_tests/README.md,
defender_influence_report.md on branch claude/player-defensive-influence-test-8zo46w). This asks whether a minority of
players are genuinely sensitive and were washed out by the average:
  A. Is there player-to-player variation in sensitivity at all? Each player's slope (game level: his production per
     opportunity against the opponent's PRE-GAME tendency or efficiency) or gap (play level: his production against the
     coverage he actually faced), estimated on odd and on even weeks of 2022-2024. Real variation = the halves agree
     more than a shuffled-player-label null. Plus season-to-season agreement, the SD of true slopes (tau), reliability
     and the games a player needs, and the smallest tau the data could detect.
  B. Frozen lists of "sensitive" players (empirical-Bayes shrunk, picked on 2022-2024 only), tested on 2025 (and 2026
     where data exist): does adjusting THOSE players by their own slope beat no adjustment, and beat random players of
     similar volume adjusted by theirs?
  C. Eight role groups fixed in advance with a direction (slot WRs vs man, deep threats vs two-high, ...).

Data (all already on disk; nflverse is free and cached in the git-ignored data/dfs/nflverse/):
  Data Suite weekly tables in data/dfs/matchup/: receiving man-vs-zone (WR/TE routes and YPRR overall and by coverage
  faced, 2022 - 2026 wk 6), receiving advanced (2026 wk 7-12 routes, slot share, aDOT), coverage matrix (defense man and
  two-high rates, 2022 - 2026 wk 6), team defense (blitz, pressure, men in the box, 2022-2025), passing advanced (time to
  throw, aDOT). nflverse pbp 2021-2026 and participation 2021-2025 (coverage on every dropback, defenders in the box,
  pass rushers, pressure, the 11 offensive players on the field).
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from dfs.names import normalize_name
from matchup_model.config import ROOT
from matchup_model.opp.data import _download

HERE = Path(__file__).resolve().parent
NFLV = ROOT / "data" / "dfs" / "nflverse"
DSDIR = ROOT / "data" / "dfs" / "matchup"
CACHE = ROOT / "data" / "dfs" / ".cache" / "player_sensitivity"
FROZEN = HERE / "player_sensitivity_frozen.csv"
REPORT = HERE / "player_sensitivity_report.md"
REL = "https://github.com/nflverse/nflverse-data/releases/download"

SEL = (2022, 2023, 2024)            # selection era
TEST, REPL = 2025, 2026             # test era (primary) and replication
WINDOW = 16                         # games in the pre-game window (opponent numbers and the player's own baseline)
PRIOR_GAMES = 3                     # prior for an opponent's pre-game number, in average games
NPERM, NBOOT, NRAND = 2000, 2000, 1000
CAP_RUN = 30.0
SEED = 20261208

POS_LABEL = {"WR": "WR", "TE": "TE", "RBrec": "RB receiving", "RBrush": "RB rushing", "QB": "QB"}
UNITS = {"WR": "yards per route", "TE": "yards per route", "RBrec": "rec. yards per on-field dropback",
         "RBrush": "yards per carry (capped at 30)", "QB": "EPA per dropback"}
MIN_HALF = {"WR": 250, "TE": 250, "RBrec": 200, "RBrush": 100, "QB": 300}
MIN_ERA = {"WR": 500, "TE": 500, "RBrec": 400, "RBrush": 200, "QB": 600}
MIN_SMALL_HALF, MIN_SMALL_ERA = 60, 120
PRIOR_K = {"WR": 150, "TE": 150, "RBrec": 150, "RBrush": 60, "QB": 200}

FEAT_LABEL = {"man": "man rate", "twohigh": "two-high rate", "blitz": "blitz rate", "press": "pressure rate",
              "box": "men in the box", "epa_db": "EPA/dropback allowed", "fp_wr": "WR fantasy pts allowed",
              "fp_te": "TE fantasy pts allowed", "fp_rb": "RB fantasy pts allowed", "ypc": "yards per carry allowed"}
ITEMS_GAME = [("WR", f) for f in ("man", "twohigh", "blitz", "press", "epa_db", "fp_wr")] + \
             [("TE", f) for f in ("man", "twohigh", "blitz", "press", "epa_db", "fp_te")] + \
             [("RBrec", f) for f in ("man", "twohigh", "blitz", "press", "epa_db", "fp_rb")] + \
             [("RBrush", "box"), ("RBrush", "ypc")] + \
             [("QB", f) for f in ("man", "twohigh", "blitz", "press", "epa_db")]
SPLIT_LABEL = {"man_vs_zone": "man vs zone (faced)", "two_vs_single": "two-high vs single-high (faced)",
               "box8": "8+ in the box vs 7 or fewer", "blitz5": "5+ rushers vs 4 or fewer", "pressured": "pressured vs not"}
ITEMS_PLAY = [("WR", "man_vs_zone"), ("WR", "two_vs_single"), ("TE", "man_vs_zone"), ("TE", "two_vs_single"),
              ("RBrec", "man_vs_zone"), ("RBrush", "box8"), ("QB", "blitz5"), ("QB", "pressured"),
              ("QB", "man_vs_zone"), ("QB", "two_vs_single")]
# the opponent's pre-game rate of coverage A, used to turn a play-level gap into a game adjustment (Family B)
RATE_FOR = {("WR", "man_vs_zone"): "man", ("WR", "two_vs_single"): "twohigh", ("TE", "man_vs_zone"): "man",
            ("TE", "two_vs_single"): "twohigh", ("RBrec", "man_vs_zone"): "nv_man", ("RBrush", "box8"): "nv_box8",
            ("QB", "blitz5"): "nv_blitz5", ("QB", "pressured"): "nv_press", ("QB", "man_vs_zone"): "nv_man",
            ("QB", "two_vs_single"): "nv_two"}
SINGLE, TWO = ("COVER_0", "COVER_1", "COVER_3"), ("COVER_2", "2_MAN", "COVER_4", "COVER_6")
# features with 2026 source data (coverage matrix 2026 wk 1-6; nflverse pbp 2026); the team-defense table (blitz,
# pressure, box) and nflverse participation stop at 2025, so those items have no 2026 replication
HAS_2026 = {"man", "twohigh", "epa_db", "fp_wr", "fp_te", "fp_rb", "ypc"}

FULL = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
        "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
        "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
        "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
        "Los Angeles Rams": "LA", "Los Angeles Chargers": "LAC", "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA",
        "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
        "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "Seattle Seahawks": "SEA",
        "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN",
        "Washington Commanders": "WAS"}
DS2NFL = {"ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}


# ============================================================================= data
def fetch() -> None:
    for y in range(2021, 2026):
        d = NFLV / f"part_{y}.parquet"
        if not d.exists():
            _download(f"{REL}/pbp_participation/pbp_participation_{y}.parquet", d)
    d = NFLV / "players_master.parquet"
    if not d.exists():
        _download(f"{REL}/players/players.parquet", d)
    p26 = NFLV / "play_by_play_2026.parquet"
    if not p26.exists() or pd.read_parquet(p26, columns=["week"]).week.max() < 13:
        _download(f"{REL}/pbp/play_by_play_2026.parquet", p26)


def _num(s) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def ds_read(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, header=1, low_memory=False)
    d = d[_num(d["Season"]).notna() & d["Name"].ne("League Avg")].copy()
    d["Season"] = _num(d["Season"]).astype(int)
    if "WEEK" in d.columns:
        d["WEEK"] = _num(d["WEEK"])
    m = re.search(r"_(\d{4})wk(\d+)_week", path.name)
    if m and ("WEEK" not in d.columns or d["WEEK"].isna().all()):
        d["WEEK"] = float(m.group(2))
    return d


def _code(x):
    return DS2NFL.get(x, x)


PBP_COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "play_type", "qb_dropback",
            "qb_scramble", "qb_kneel", "qb_spike", "two_point_attempt", "passer_id", "rusher_player_id",
            "receiver_player_id", "receiving_yards", "rushing_yards", "complete_pass", "pass_touchdown",
            "rush_touchdown", "epa"]


def load_pbp(y: int) -> pd.DataFrame:
    p = pd.read_parquet(NFLV / f"play_by_play_{y}.parquet", columns=PBP_COLS)
    p = p[(p.season_type == "REG") & (p.two_point_attempt.fillna(0) != 1)].copy()
    p["db"] = ((p.qb_dropback == 1) & (p.qb_spike.fillna(0) != 1)).astype(int)
    p["run"] = ((p.play_type == "run") & (p.qb_scramble.fillna(0) == 0) & (p.qb_kneel.fillna(0) == 0)).astype(int)
    p["play_id"] = p.play_id.astype(float)
    return p


def load_part(y: int) -> pd.DataFrame:
    pa = pd.read_parquet(NFLV / f"part_{y}.parquet", columns=["nflverse_game_id", "play_id", "offense_players",
                                                              "defenders_in_box", "number_of_pass_rushers", "was_pressure",
                                                              "defense_man_zone_type", "defense_coverage_type"])
    pa = pa.rename(columns={"nflverse_game_id": "game_id"})
    pa["play_id"] = pa.play_id.astype(float)
    pa = pa.drop_duplicates(["game_id", "play_id"])
    mz = pa.defense_man_zone_type.replace("", np.nan)
    pa["is_man"] = mz.map({"MAN_COVERAGE": 1.0, "ZONE_COVERAGE": 0.0})
    ct = pa.defense_coverage_type.replace("", np.nan)
    pa["is_two"] = ct.map({**{c: 1.0 for c in TWO}, **{c: 0.0 for c in SINGLE}})
    pa["is_blitz5"] = np.where(pa.number_of_pass_rushers.notna(), (pa.number_of_pass_rushers >= 5).astype(float), np.nan)
    pa["is_press"] = pa.was_pressure.map({True: 1.0, False: 0.0, "TRUE": 1.0, "FALSE": 0.0, 1: 1.0, 0: 0.0})
    pa["is_box8"] = np.where(pa.defenders_in_box.notna(), (pa.defenders_in_box >= 8).astype(float), np.nan)
    return pa[["game_id", "play_id", "offense_players", "is_man", "is_two", "is_blitz5", "is_press", "is_box8"]]


def players() -> pd.DataFrame:
    m = pd.read_parquet(NFLV / "players_master.parquet", columns=["gsis_id", "display_name", "position"])
    return m.dropna(subset=["gsis_id"]).drop_duplicates("gsis_id").set_index("gsis_id")


def _split_sums(d: pd.DataFrame, keys: list[str], ycol: str, lab: str, name: str) -> pd.DataFrame:
    a = d[d[lab] == 1].groupby(keys).agg(**{f"{name}_nA": (ycol, "size"), f"{name}_yA": (ycol, "sum")})
    b = d[d[lab] == 0].groupby(keys).agg(**{f"{name}_nB": (ycol, "size"), f"{name}_yB": (ycol, "sum")})
    return a.join(b, how="outer").fillna(0.0)


def nflverse_tables() -> dict:
    """Per-game rows for QB, RB rushing and RB receiving (with play-level splits), and the defense-game table."""
    pl = players()
    qb_ids = set(pl.index[pl.position == "QB"])
    rb_ids = set(pl.index[pl.position == "RB"])
    posmap = pl.position.to_dict()
    qb, rush, rec, dfn = [], [], [], []
    for y in range(2021, 2027):
        p = load_pbp(y)
        part = load_part(y) if y <= 2025 else None
        if part is not None:
            p = p.merge(part, on=["game_id", "play_id"], how="left")
        else:
            for c in ("offense_players", "is_man", "is_two", "is_blitz5", "is_press", "is_box8"):
                p[c] = np.nan
        keys = ["season", "week", "posteam", "defteam"]
        # ---------------- QB dropbacks
        d = p[(p.db == 1) & p.passer_id.isin(qb_ids) & p.epa.notna()].copy()
        g = d.groupby(keys + ["passer_id"]).agg(w=("epa", "size"), ysum=("epa", "sum"))
        for lab, nm in (("is_blitz5", "blitz5"), ("is_press", "pressured"), ("is_man", "man_vs_zone"), ("is_two", "two_vs_single")):
            g = g.join(_split_sums(d, keys + ["passer_id"], "epa", lab, nm), how="left")
        qb.append(g.reset_index().rename(columns={"passer_id": "pid"}))
        # ---------------- RB designed runs
        r = p[(p.run == 1) & p.rusher_player_id.isin(rb_ids)].copy()
        r["yc"] = r.rushing_yards.fillna(0).clip(upper=CAP_RUN)
        g = r.groupby(keys + ["rusher_player_id"]).agg(w=("yc", "size"), ysum=("yc", "sum"))
        g = g.join(_split_sums(r, keys + ["rusher_player_id"], "yc", "is_box8", "box8"), how="left")
        rush.append(g.reset_index().rename(columns={"rusher_player_id": "pid"}))
        # ---------------- RB receiving per on-field dropback (needs participation)
        if part is not None:
            e = p[(p.db == 1) & p.offense_players.notna()][keys + ["offense_players", "receiver_player_id", "receiving_yards", "is_man"]].copy()
            e["pid"] = e.offense_players.str.split(";")
            e = e.explode("pid")
            e = e[e.pid.isin(rb_ids)]
            e["ry"] = np.where(e.receiver_player_id == e.pid, e.receiving_yards.fillna(0.0), 0.0)
            g = e.groupby(keys + ["pid"]).agg(w=("ry", "size"), ysum=("ry", "sum"))
            g = g.join(_split_sums(e, keys + ["pid"], "ry", "is_man", "man_vs_zone"), how="left")
            rec.append(g.reset_index())
        # ---------------- defense-game: efficiency allowed (nflverse) and nflverse coverage shares
        p["rec_fp"] = np.where(p.receiver_player_id.notna(),
                               p.complete_pass.fillna(0) * (1 + 0.1 * p.receiving_yards.fillna(0)) + 6 * p.pass_touchdown.fillna(0), 0.0)
        p["rush_fp"] = np.where(p.rusher_player_id.notna(), 0.1 * p.rushing_yards.fillna(0) + 6 * p.rush_touchdown.fillna(0), 0.0)
        p["rec_pos"] = p.receiver_player_id.map(posmap)
        p["rush_pos"] = p.rusher_player_id.map(posmap)
        p["yc_all"] = np.where(p.run == 1, p.rushing_yards.fillna(0).clip(upper=CAP_RUN), np.nan)
        p["epa_db"] = np.where(p.db == 1, p.epa, np.nan)
        dk = ["season", "week", "defteam"]
        dd = p.groupby(dk).agg(db=("db", "sum"), runs=("run", "sum"), epa_sum=("epa_db", "sum"), yc_sum=("yc_all", "sum"))
        for pos in ("WR", "TE", "RB"):
            fp = (p.rec_fp * (p.rec_pos == pos) + p.rush_fp * (p.rush_pos == pos))
            dd[f"fp_{pos.lower()}"] = fp.groupby([p[c] for c in dk]).sum()
        dbp, runp = p[p.db == 1], p[p.run == 1]
        for col, src, nm in (("is_man", dbp, "nv_man"), ("is_two", dbp, "nv_two"), ("is_blitz5", dbp, "nv_blitz5"),
                             ("is_press", dbp, "nv_press"), ("is_box8", runp, "nv_box8")):
            s = src.dropna(subset=[col]).groupby(dk)[col].agg(["sum", "size"])
            dd[f"{nm}_sum"], dd[f"{nm}_n"] = s["sum"], s["size"]
        dfn.append(dd.reset_index())
    out = {"QB": pd.concat(qb, ignore_index=True), "RBrush": pd.concat(rush, ignore_index=True),
           "RBrec": pd.concat(rec, ignore_index=True), "def": pd.concat(dfn, ignore_index=True), "players": pl}
    return out


def defense_features(nv_def: pd.DataFrame) -> pd.DataFrame:
    """One row per defense-game with every opponent number computed from the defense's PREVIOUS games only."""
    d = nv_def.rename(columns={"defteam": "team"}).copy()
    d["epa_db"] = d.epa_sum / d.db.replace(0, np.nan)
    d["ypc"] = d.yc_sum / d.runs.replace(0, np.nan)
    for nm in ("nv_man", "nv_two", "nv_blitz5", "nv_press", "nv_box8"):
        d[nm] = d[f"{nm}_sum"] / d[f"{nm}_n"].replace(0, np.nan)
    cm = []
    for f in sorted(DSDIR.glob("coverage-matrix_*_week.csv")):
        x = ds_read(f)
        cm.append(pd.DataFrame({"season": x.Season, "week": x.WEEK, "team": x.Name.map(FULL), "cm_db": _num(x["DB"]),
                                "man": _num(x["MAN %"]) / 100, "twohigh": _num(x["2-HI/MOF O %"]) / 100}))
    cm = pd.concat(cm).dropna(subset=["team", "week"]).astype({"week": int}).drop_duplicates(["season", "week", "team"])
    td = []
    for f in sorted(DSDIR.glob("team-defense-box_*_week.csv")):
        x = ds_read(f)
        td.append(pd.DataFrame({"season": x.Season, "week": x.WEEK, "team": x.Name.map(FULL),
                                "blitz": _num(x["BLITZ %"]) / 100, "press": _num(x["PRESS %"]) / 100, "box": _num(x["BOX"])}))
    td = pd.concat(td).dropna(subset=["team", "week"]).astype({"week": int}).drop_duplicates(["season", "week", "team"])
    d = d.merge(cm, on=["season", "week", "team"], how="left").merge(td, on=["season", "week", "team"], how="left")
    d = d.sort_values(["team", "season", "week"]).reset_index(drop=True)
    spec = {"man": "cm_db", "twohigh": "cm_db", "blitz": "db", "press": "db", "box": "runs", "epa_db": "db", "ypc": "runs",
            "fp_wr": None, "fp_te": None, "fp_rb": None, "nv_man": "nv_man_n", "nv_two": "nv_two_n",
            "nv_blitz5": "nv_blitz5_n", "nv_press": "nv_press_n", "nv_box8": "nv_box8_n"}
    sel = d.season.isin(SEL)
    out = d[["season", "week", "team"]].copy()
    for f, wc in spec.items():
        v = d[f].astype(float)
        w = (d[wc].astype(float) if wc else pd.Series(1.0, index=d.index)).where(v.notna(), 0.0).fillna(0.0)
        wv = (w * v.fillna(0.0))
        m = float((wv[sel]).sum() / w[sel].sum())
        K = PRIOR_GAMES * float(w[sel & (w > 0)].mean())
        cw = w.groupby(d.team).cumsum() - w
        cwv = wv.groupby(d.team).cumsum() - wv
        lw = w.groupby(d.team).cumsum().groupby(d.team).shift(WINDOW + 1).fillna(0.0)
        lwv = wv.groupby(d.team).cumsum().groupby(d.team).shift(WINDOW + 1).fillna(0.0)
        # previous WINDOW games = cumulative through the previous game minus cumulative through game k-WINDOW-1
        Sw, Swv = cw - lw, cwv - lwv
        pg = (Swv + K * m) / (Sw + K)
        out[f"{f}_rate"] = pg
        mu, sd = float(pg[sel].mean()), float(pg[sel].std())
        out[f] = (pg - mu) / sd
        if f not in HAS_2026:
            out.loc[out.season == REPL, [f, f"{f}_rate"]] = np.nan
    return out


def wrte_rows() -> pd.DataFrame:
    rows = []
    for f in sorted(DSDIR.glob("receiving-manvszone_*_week.csv")):
        d = ds_read(f)
        rte = lambda c: _num(d[c])  # noqa: E731
        rows.append(pd.DataFrame({
            "season": d.Season, "week": d.WEEK, "pos": d.POS, "name": d.Name, "team": d.Team.map(_code), "opp": d.OPP.map(_code),
            "src": "mvz", "w": rte("RTE"), "ysum": _num(d["YPRR"]) * rte("RTE"),
            "man_vs_zone_nA": rte("RTE.1"), "man_vs_zone_yA": _num(d["YPRR.1"]) * rte("RTE.1"),
            "man_vs_zone_nB": rte("RTE.2"), "man_vs_zone_yB": _num(d["YPRR.2"]) * rte("RTE.2"),
            "two_vs_single_nA": rte("RTE.4"), "two_vs_single_yA": _num(d["YPRR.4"]) * rte("RTE.4"),
            "two_vs_single_nB": rte("RTE.3"), "two_vs_single_yB": _num(d["YPRR.3"]) * rte("RTE.3")}))
    f = DSDIR / "receiving-advanced_2026wk7-12_week.csv"
    if f.exists():
        d = ds_read(f)
        rows.append(pd.DataFrame({"season": d.Season, "week": d.WEEK, "pos": d.POS, "name": d.Name,
                                  "team": d.Team.map(_code), "opp": d.OPP.map(_code), "src": "adv",
                                  "w": _num(d["RTE"]), "ysum": _num(d["YDS"]).fillna(0.0)}))
    df = pd.concat(rows, ignore_index=True)
    df = df[df.pos.isin(["WR", "TE"]) & df.week.notna() & (df.w > 0) & df.ysum.notna()].copy()
    split = [c for c in df.columns if c.startswith(("man_vs_zone_", "two_vs_single_"))]
    mvz = df.src == "mvz"                        # 2026 wk 7-12 rows (receiving-advanced) have no coverage splits
    df.loc[mvz, split] = df.loc[mvz, split].fillna(0.0)
    df["week"] = df.week.astype(int)
    df["key"] = df.name.map(normalize_name) + "|" + df.pos
    df = df[~df.duplicated(["key", "season", "week"], keep=False)]   # two players with one name: ambiguous, dropped
    return df


def build(rebuild: bool = False) -> dict:
    """Every player-game row with y (per opportunity), w (opportunities), the opponent's pre-game features and splits."""
    pkl = CACHE / "tables.pkl"
    if pkl.exists() and not rebuild:
        return pd.read_pickle(pkl)
    fetch()
    nv = nflverse_tables()
    feats = defense_features(nv["def"])
    pl = nv["players"]
    tabs = {}
    wt = wrte_rows()
    for pos in ("WR", "TE"):
        tabs[pos] = wt[wt.pos == pos].copy()
    for pos in ("QB", "RBrush", "RBrec"):
        t = nv[pos].rename(columns={"posteam": "team", "defteam": "opp"}).copy()
        t["name"] = t.pid.map(pl.display_name)
        t["key"] = t.pid
        tabs[pos] = t
    for pos, t in tabs.items():
        t["y"] = t.ysum / t.w
        t = t.merge(feats, left_on=["season", "week", "opp"], right_on=["season", "week", "team"], how="left", suffixes=("", "_d"))
        tabs[pos] = t.drop(columns=[c for c in ("team_d",) if c in t.columns]).sort_values(["key", "season", "week"]).reset_index(drop=True)
    out = {"tabs": tabs, "feats": feats, "players": pl}
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, pkl)
    return out


# ============================================================================= statistics
def _wcorr(a, b, w):
    w = np.asarray(w, float)
    am, bm = np.sum(w * a) / w.sum(), np.sum(w * b) / w.sum()
    ca, cb = a - am, b - bm
    cov = np.sum(w * ca * cb) / w.sum()
    den = math.sqrt(np.sum(w * ca * ca) / w.sum() * np.sum(w * cb * cb) / w.sum())
    return (cov / den if den > 0 else 0.0), cov


def game_slopes(df: pd.DataFrame, x: str) -> pd.DataFrame:
    """Each player's slope of y on x within player-season, weighted by opportunities (WLS through demeaned values)."""
    d = df[["key", "season", "y", "w", x]].dropna()
    d = d[d.w > 0]
    if d.empty:
        return pd.DataFrame(columns=["est", "se2", "vol", "small", "n"])
    grp = [d.key, d.season]
    sw = d.w.groupby(grp).transform("sum")
    xt = d[x] - (d.w * d[x]).groupby(grp).transform("sum") / sw
    yt = d.y - (d.w * d.y).groupby(grp).transform("sum") / sw
    t = pd.DataFrame({"key": d.key, "season": d.season, "w": d.w, "xx": d.w * xt * xt, "xy": d.w * xt * yt, "yy": d.w * yt * yt})
    a = t.groupby("key").agg(Sxx=("xx", "sum"), Sxy=("xy", "sum"), Syy=("yy", "sum"), vol=("w", "sum"), n=("w", "size"),
                             ns=("season", "nunique"))
    a = a[a.Sxx > 1e-9].copy()
    a["est"] = a.Sxy / a.Sxx
    dof = a.n - a.ns - 1
    a["se2"] = ((a.Syy - a.est * a.Sxy).clip(lower=0) / dof.clip(lower=1)) / a.Sxx
    a["small"] = a.vol
    return a[dof >= 2][["est", "se2", "vol", "small", "n"]]


def play_gaps(df: pd.DataFrame, s: str) -> pd.DataFrame:
    """Each player's production against coverage A minus against B (pooled over games), jackknife SE over games."""
    cols = [f"{s}_yA", f"{s}_nA", f"{s}_yB", f"{s}_nB"]
    d = df[["key"] + cols].dropna()
    d = d[(d[cols[1]] + d[cols[3]]) > 0]
    if d.empty:
        return pd.DataFrame(columns=["est", "se2", "vol", "small", "n"])
    S = d.groupby("key")[cols].sum()
    S = S[(S[cols[1]] > 0) & (S[cols[3]] > 0)]
    d = d[d.key.isin(S.index)]
    T = S.loc[d.key].to_numpy()
    v = d[cols].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        loo = (T[:, 0] - v[:, 0]) / (T[:, 1] - v[:, 1]) - (T[:, 2] - v[:, 2]) / (T[:, 3] - v[:, 3])
    j = pd.DataFrame({"key": d.key.to_numpy(), "loo": loo}).replace([np.inf, -np.inf], np.nan).dropna()
    g = j.groupby("key").loo
    n = g.size()
    se2 = (n - 1) * g.var(ddof=0)
    out = pd.DataFrame({"est": S[cols[0]] / S[cols[1]] - S[cols[2]] / S[cols[3]], "vol": S[cols[1]] + S[cols[3]],
                        "small": np.minimum(S[cols[1]], S[cols[3]])})
    out["se2"], out["n"] = se2, n
    return out[out.n >= 4].dropna()


def stat_fn(kind: str, name: str):
    return (lambda df: game_slopes(df, name)) if kind == "game" else (lambda df: play_gaps(df, name))


def halves(df: pd.DataFrame, fn, pos: str, small_min: float) -> pd.DataFrame:
    o, e = fn(df[df.week % 2 == 1]), fn(df[df.week % 2 == 0])
    m = o.join(e, lsuffix="_o", rsuffix="_e", how="inner")
    return m[(m.vol_o >= MIN_HALF[pos]) & (m.vol_e >= MIN_HALF[pos]) & (m.small_o >= small_min) & (m.small_e >= small_min)]


def split_half(df: pd.DataFrame, fn, pos: str, small_min: float, rng) -> dict:
    m = halves(df, fn, pos, small_min)
    N = len(m)
    res = {"n_players": N}
    if N < 10:
        return res
    a, b, va, vb = (m[c].to_numpy(float) for c in ("est_o", "est_e", "vol_o", "vol_e"))
    w = 2 / (1 / va + 1 / vb)
    r, cov = _wcorr(a, b, w)
    null = np.empty(NPERM)
    for k in range(NPERM):
        pi = rng.permutation(N)
        null[k] = _wcorr(a, b[pi], 2 / (1 / va + 1 / vb[pi]))[0]
    boot = np.empty(1000)
    for k in range(1000):
        ix = rng.integers(0, N, N)
        boot[k] = _wcorr(a[ix], b[ix], w[ix])[1]
    se2 = np.concatenate([m.se2_o.to_numpy(), m.se2_e.to_numpy()])
    cg = np.concatenate([(m.se2_o * m.n_o).to_numpy(), (m.se2_e * m.n_e).to_numpy()])
    res.update(r=float(r), p=float((1 + np.sum(null >= r)) / (1 + NPERM)), null_sd=float(null.std()),
               tau2=float(cov), tau2_lo=float(np.quantile(boot, 0.025)), tau2_hi=float(np.quantile(boot, 0.975)),
               v_half=float(np.median(se2)), c_game=float(np.median(cg)),
               common=float(np.sum(w * (a + b) / 2) / w.sum()), games_half=float(np.median(np.r_[m.n_o, m.n_e])))
    return res


def season_to_season(df: pd.DataFrame, fn, pos: str, small_min: float, rng) -> dict:
    per = {}
    for s in SEL:
        t = fn(df[df.season == s])
        per[s] = t[(t.vol >= MIN_HALF[pos]) & (t.small >= small_min)]
    parts = []
    for s in SEL[:-1]:
        j = per[s].join(per[s + 1], lsuffix="_a", rsuffix="_b", how="inner")
        if len(j) < 3:
            continue
        w = 2 / (1 / j.vol_a + 1 / j.vol_b)
        a = j.est_a - np.sum(w * j.est_a) / w.sum()
        b = j.est_b - np.sum(w * j.est_b) / w.sum()
        parts.append(pd.DataFrame({"key": j.index, "a": a.values, "b": b.values, "w": w.values}))
    if not parts:
        return {"n_pairs": 0}
    P = pd.concat(parts, ignore_index=True)
    if len(P) < 10:
        return {"n_pairs": len(P)}
    r = _wcorr(P.a.values, P.b.values, P.w.values)[0]
    keys = P.key.unique()
    idx = {k: np.flatnonzero(P.key.values == k) for k in keys}
    boot = []
    for _ in range(1000):
        pick = rng.choice(keys, len(keys))
        ix = np.concatenate([idx[k] for k in pick])
        boot.append(_wcorr(P.a.values[ix], P.b.values[ix], P.w.values[ix])[0])
    null = []
    for _ in range(1000):
        pi = rng.permutation(len(P))
        null.append(_wcorr(P.a.values, P.b.values[pi], P.w.values)[0])
    return {"n_pairs": len(P), "r": float(r), "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)),
            "p": float((1 + np.sum(np.array(null) >= r)) / 1001)}


def holm(ps: list[float]) -> list[float]:
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    m = len(ps)
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


def power_and_reliability(sh: dict, n_tests: int) -> dict:
    out = {}
    N = sh.get("n_players", 0)
    if "tau2" not in sh or N < 10:
        return out
    for lab, alpha in (("05", 0.05), ("holm", 0.05 / n_tests)):
        rho = math.tanh((norm.ppf(1 - alpha) + norm.ppf(0.80)) / math.sqrt(N - 3))
        out[f"tau_min_{lab}"] = math.sqrt(rho * sh["v_half"] / (1 - rho))
    t2, c = sh["tau2"], sh["c_game"]
    out["tau"] = math.sqrt(t2) if t2 > 0 else 0.0
    rel = lambda n: (t2 / (t2 + c / n)) if t2 > 0 else 0.0  # noqa: E731
    out["rel_1season"], out["rel_3seasons"] = rel(16), rel(48)
    out["games_r50"] = (c / t2) * 1.0 if t2 > 0 else math.inf
    out["games_r70"] = (c / t2) * (0.7 / 0.3) if t2 > 0 else math.inf
    return out


# ============================================================================= Family A + the frozen lists
def item_id(pos: str, kind: str, name: str) -> str:
    return f"{pos}:{kind}:{name}"


def items() -> list[tuple[str, str, str]]:
    return [(p, "game", f) for p, f in ITEMS_GAME] + [(p, "play", s) for p, s in ITEMS_PLAY]


def eligible_full(df_sel: pd.DataFrame, fn, pos: str, kind: str) -> pd.DataFrame:
    full = fn(df_sel)
    small = MIN_SMALL_ERA if kind == "play" else 0
    return full[(full.vol >= MIN_ERA[pos]) & (full.small >= small)].copy()


def shrink(full: pd.DataFrame, tau2: float) -> pd.DataFrame:
    f = full.copy()
    if tau2 is None or not (tau2 > 0) or f.empty:
        common = float(np.sum(f.est / f.se2) / np.sum(1 / f.se2)) if len(f) else float("nan")
        f["common"], f["shrunk"], f["dev"], f["post_p"] = common, common, 0.0, 0.5
        return f
    wts = 1 / (f.se2 + tau2)
    common = float(np.sum(wts * f.est) / wts.sum())
    B = tau2 / (tau2 + f.se2)
    f["common"] = common
    f["dev"] = B * (f.est - common)
    f["shrunk"] = common + f.dev
    f["post_p"] = norm.cdf(np.abs(f.dev) / np.sqrt(B * f.se2))
    return f


def run_select() -> None:
    data = build(rebuild="--rebuild" in sys.argv)
    # selection never sees a 2025 or 2026 outcome
    tabs = {pos: t[t.season.isin(SEL)].copy() for pos, t in data["tabs"].items()}
    rng = np.random.default_rng(SEED)
    resA, frozen = [], []
    for pos, kind, name in items():
        df = tabs[pos]
        df_sel = df[df.season.isin(SEL)]
        fn = stat_fn(kind, name)
        small_half = MIN_SMALL_HALF if kind == "play" else 0
        sh = split_half(df_sel, fn, pos, small_half, rng)
        ss = season_to_season(df_sel, fn, pos, small_half, rng)
        pr = power_and_reliability(sh, 35)
        full = eligible_full(df_sel, fn, pos, kind)
        f = shrink(full, sh.get("tau2"))
        lst = f[f.post_p >= 0.80].assign(absdev=lambda t: t.dev.abs()).sort_values("absdev", ascending=False).head(20)
        names = tabs[pos].drop_duplicates("key").set_index("key").name
        for k, r in lst.iterrows():
            frozen.append({"item": item_id(pos, kind, name), "key": k, "name": names.get(k, k), "pos": pos,
                           "vol_2022_24": round(float(r.vol), 1), "games": int(r.n), "raw": round(float(r.est), 5),
                           "se": round(math.sqrt(float(r.se2)), 5), "common": round(float(r.common), 5),
                           "shrunk": round(float(r.shrunk), 5), "post_p": round(float(r.post_p), 4)})
        resA.append({"item": item_id(pos, kind, name), "pos": pos, "kind": kind, "name": name, "split_half": sh,
                     "season_to_season": ss, "power": pr, "n_eligible_era": int(len(full)), "n_listed": int(len(lst))})
        print(f"  {item_id(pos, kind, name):28s} players {sh.get('n_players', 0):4d}  r {sh.get('r', float('nan')):+.3f} "
              f"p {sh.get('p', float('nan')):.4f}  tau2 {sh.get('tau2', float('nan')):+.5f}  s2s {ss.get('r', float('nan')):+.3f}  listed {len(lst)}")
    adj = holm([x["split_half"].get("p", 1.0) for x in resA])
    for x, a in zip(resA, adj):
        x["p_holm"] = a
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "familyA.json").write_text(json.dumps(resA, indent=1, default=float), encoding="utf-8")
    pd.DataFrame(frozen).to_csv(FROZEN, index=False)
    print(f"frozen lists: {len(frozen)} player-items across {sum(1 for x in resA if x['n_listed'])} items -> {FROZEN.name}")


# ============================================================================= Family B
def rolling_prev(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    """For each player-game, opportunity-weighted sums over his previous WINDOW games (all seasons).
    cols: name -> (value column, weight column or None for w)."""
    d = df.sort_values(["key", "season", "week"]).copy()
    out = pd.DataFrame(index=d.index)
    for nm, (vc, wc) in cols.items():
        v = d[vc].astype(float)
        w = (d[wc] if wc else d.w).astype(float).where(v.notna(), 0.0).fillna(0.0)
        wv = w * v.fillna(0.0)
        cw = w.groupby(d.key).cumsum() - w
        cwv = wv.groupby(d.key).cumsum() - wv
        lw = w.groupby(d.key).cumsum().groupby(d.key).shift(WINDOW + 1).fillna(0.0)
        lwv = wv.groupby(d.key).cumsum().groupby(d.key).shift(WINDOW + 1).fillna(0.0)
        out[f"{nm}_W"], out[f"{nm}_WV"] = cw - lw, cwv - lwv
    return d.join(out)


def eval_rows(df: pd.DataFrame, pos: str, kind: str, name: str) -> pd.DataFrame:
    """Every player-game with P0's ingredients and the player's previous-16 average opponent feature (or rate)."""
    xcol = name if kind == "game" else f"{RATE_FOR[(pos, name)]}_rate"
    d = df[["key", "season", "week", "y", "w", xcol]].rename(columns={xcol: "x"})
    d = d[d.w > 0]
    d = rolling_prev(d, {"y": ("y", None), "x": ("x", None)})
    sel = d.season.isin(SEL)
    m_pos = float(np.sum(d.w[sel] * d.y[sel]) / d.w[sel].sum())
    K = PRIOR_K[pos]
    d["P0"] = (d.y_WV + K * m_pos) / (d.y_W + K)
    d["xbar"] = np.where(d.x_W > 0, d.x_WV / d.x_W.replace(0, np.nan), d.x)
    d["dx"] = d.x - d.xbar
    return d


def per_player_sse(d: pd.DataFrame, slope: pd.Series, common: float) -> pd.DataFrame:
    d = d[d.key.isin(slope.index)].dropna(subset=["dx", "y", "P0"])
    b = d.key.map(slope)
    e0 = d.y - d.P0
    e1 = d.y - (d.P0 + common * d.dx)
    e2 = d.y - (d.P0 + b * d.dx)
    t = pd.DataFrame({"key": d.key, "W": d.w, "S0": d.w * e0 ** 2, "S1": d.w * e1 ** 2, "S2": d.w * e2 ** 2})
    return t.groupby("key").sum()


def family_b(data: dict, frozen: pd.DataFrame, resA: dict, rng) -> list[dict]:
    tabs = data["tabs"]
    out = []
    for pos, kind, name in items():
        iid = item_id(pos, kind, name)
        df = tabs[pos]
        fn = stat_fn(kind, name)
        full = eligible_full(df[df.season.isin(SEL)], fn, pos, kind)
        f = shrink(full, resA[iid]["split_half"].get("tau2"))
        lst = frozen[frozen.item == iid]
        rec = {"item": iid, "n_listed": int(len(lst))}
        if lst.empty:
            out.append(rec)
            continue
        recomputed = set(f[f.post_p >= 0.80].assign(a=lambda t: t.dev.abs()).sort_values("a", ascending=False).head(20).index)
        assert recomputed == set(lst.key), f"frozen list for {iid} does not reproduce"
        d = eval_rows(df, pos, kind, name)
        common = float(f.common.iloc[0])
        q = pd.qcut(f.vol.rank(method="first"), 5, labels=False)
        for season in (TEST, REPL):
            dt = d[d.season == season]
            if dt.empty or dt.dx.notna().sum() == 0:
                rec[str(season)] = None
                continue
            sse = per_player_sse(dt, f.shrunk, common)
            L = sse[sse.index.isin(lst.key)]
            if L.empty:
                rec[str(season)] = {"n_players": 0}
                continue
            W, S0, S1, S2 = L.W.sum(), L.S0.sum(), L.S1.sum(), L.S2.sum()
            Lr = dt[dt.key.isin(L.index)].dropna(subset=["dx", "y", "P0"])
            adj = Lr.key.map(f.shrunk) * Lr.dx
            delta = (S0 - S2) / W
            r = {"n_players": int(len(L)), "n_games_opps": float(W), "mse0": float(S0 / W), "delta": float(delta),
                 "delta_pct": float(100 * delta / (S0 / W)), "delta_common": float((S0 - S1) / W),
                 "adj_med_opp": float(np.median(np.abs(adj))), "adj_med_game": float(np.median(np.abs(adj * Lr.w))),
                 "adj_p90_game": float(np.quantile(np.abs(adj * Lr.w), 0.9)), "n_rows": int(len(Lr))}
            boot = np.empty(NBOOT)
            arr = L[["W", "S0", "S2"]].to_numpy()
            for k in range(NBOOT):
                ix = rng.integers(0, len(arr), len(arr))
                a = arr[ix].sum(0)
                boot[k] = (a[1] - a[2]) / a[0]
            r["p_boot"] = float((1 + np.sum(boot <= 0)) / (1 + NBOOT))
            grng = np.random.default_rng(SEED + 99)
            ga = np.c_[Lr.w, Lr.w * (Lr.y - Lr.P0) ** 2, Lr.w * (Lr.y - Lr.P0 - adj) ** 2]
            gb = ga[grng.integers(0, len(ga), (NBOOT, len(ga)))].sum(1)
            r["p_games"] = float((1 + np.sum((gb[:, 1] - gb[:, 2]) / gb[:, 0] <= 0)) / (1 + NBOOT))
            pool = sse[~sse.index.isin(lst.key)]
            pool_q = q.reindex(pool.index)
            need = q.reindex(L.index).value_counts().to_dict()
            rand = []
            byq = {k: pool.index[pool_q.values == k].to_numpy() for k in range(5)}
            allpool = pool.index.to_numpy()
            if len(allpool) >= len(L):
                for _ in range(NRAND):
                    pick = []
                    for k, cnt in need.items():
                        src = byq.get(int(k), allpool)
                        src = src if len(src) >= cnt else allpool
                        pick.extend(rng.choice(src, int(cnt), replace=False))
                    a = pool.loc[pick, ["W", "S0", "S2"]].sum()
                    rand.append((a.S0 - a.S2) / a.W)
                r["random_pct"] = float(np.mean(np.array(rand) < delta))
                r["random_median"] = float(np.median(rand))
            rec[str(season)] = r
        out.append(rec)
        print(f"  {iid:28s} listed {len(lst):2d}  2025: {rec.get('2025')}")
    ps = [((x.get("2025") or {}).get("p_boot", 1.0)) for x in out]
    for x, a in zip(out, holm(ps)):
        x["p_holm"] = a
    return out


# ============================================================================= Family C
def profiles(data: dict) -> dict:
    """Role-group membership from 2022-2024 only."""
    grp = {}
    ra = []
    for f in sorted(DSDIR.glob("receiving-advanced_20*_week.csv")):
        m = re.search(r"_(\d{4})", f.name)
        if not m or int(m.group(1)) not in SEL:
            continue
        d = ds_read(f)
        ra.append(pd.DataFrame({"key": d.Name.map(normalize_name) + "|" + d.POS, "pos": d.POS, "rte": _num(d["RTE"]),
                                "slot": _num(d["SLOT RTE %"]) / 100, "tgt": _num(d["TGT"]), "adot": _num(d["aDOT"])}))
    ra = pd.concat(ra).dropna(subset=["rte"])
    ra = ra[ra.pos == "WR"]
    s = ra.assign(sl=ra.slot * ra.rte, ad=ra.adot * ra.tgt).groupby("key").agg(rte=("rte", "sum"), sl=("sl", "sum"),
                                                                                 tgt=("tgt", "sum"), ad=("ad", "sum"))
    s = s[s.rte >= MIN_ERA["WR"]]
    grp["slot_wr"] = (s.sl / s.rte >= 0.60).astype(int)
    grp["deep_wr"] = (s.ad / s.tgt.replace(0, np.nan) >= 14).astype(int)
    # RBs: explosive-run rate (10+ yards, uncapped) among designed carries, 2022-2024
    pl = data["players"]
    rb_ids = set(pl.index[pl.position == "RB"])
    ex = []
    qbp = []
    for y in SEL:
        p = load_pbp(y)
        r = p[(p.run == 1) & p.rusher_player_id.isin(rb_ids)]
        ex.append(r.groupby("rusher_player_id").agg(n=("rushing_yards", "size"), ex=("rushing_yards", lambda v: (v >= 10).sum())))
        q = p[(p.db == 1) & p.passer_id.notna()]
        qbp.append(q.groupby("passer_id").agg(db=("db", "size"), scr=("qb_scramble", "sum")))
    ex = pd.concat(ex).groupby(level=0).sum()
    ex = ex[ex.n >= MIN_ERA["RBrush"]]
    rate = ex.ex / ex.n
    grp["explosive_rb"] = (rate >= rate.quantile(2 / 3)).astype(int)
    qbp = pd.concat(qbp).groupby(level=0).sum()
    qbp = qbp[(qbp.db >= MIN_ERA["QB"]) & qbp.index.isin(pl.index[pl.position == "QB"])]
    scr = qbp.scr / qbp.db
    grp["mobile_qb"] = (scr >= scr.quantile(2 / 3)).astype(int)
    pa = []
    for f in sorted(DSDIR.glob("passing-advanced_20*_week.csv")):
        m = re.search(r"_(\d{4})", f.name)
        if not m or int(m.group(1)) not in SEL:
            continue
        d = ds_read(f)
        pa.append(pd.DataFrame({"nk": d.Name.map(normalize_name), "db": _num(d["DB"]), "ttt": _num(d["TTT"]),
                                "att": _num(d["ATT"]), "adot": _num(d["ADOT"])}))
    pa = pd.concat(pa).dropna(subset=["db"])
    pa = pa.assign(t=pa.ttt * pa.db, a=pa.adot * pa.att).groupby("nk").agg(db=("db", "sum"), t=("t", "sum"), att=("att", "sum"), a=("a", "sum"))
    nk2id = {normalize_name(n): i for i, n in pl.display_name.items() if i in set(qbp.index)}
    pa = pa[pa.index.isin(nk2id.keys())]
    pa.index = pa.index.map(nk2id)
    ttt = pa.t / pa.db
    adot = pa.a / pa.att
    grp["quick_qb"] = (ttt <= ttt.quantile(1 / 3)).astype(int)
    grp["deep_qb"] = (adot >= adot.quantile(2 / 3)).astype(int)
    return grp


GROUPS = [  # id, group flag, rows, feature, direction, label
    ("C1", "slot_wr", "WR", "man", "lower", "slot WRs x man rate"),
    ("C2", "deep_wr", "WR", "twohigh", "lower", "deep-threat WRs x two-high rate"),
    ("C3", "te_vs_wr", "WR+TE", "man", "lower", "TEs (vs WRs) x man rate"),
    ("C4", "explosive_rb", "RBrush", "box", "higher", "explosive RBs x men in the box"),
    ("C5", "mobile_qb", "QB", "press", "higher", "mobile QBs x pressure rate"),
    ("C6", "quick_qb", "QB", "blitz", "higher", "quick-release QBs x blitz rate"),
    ("C7", "deep_qb", "QB", "twohigh", "lower", "deep-passing QBs x two-high rate"),
    ("C8", "slot_wr", "WR", "blitz", "higher", "slot WRs x blitz rate"),
]


def interaction_stats(d: pd.DataFrame, x: str) -> pd.DataFrame:
    """Per-player sums for the opportunity-weighted regression y ~ x + g*x with player-season fixed effects. g is
    constant within a player, so the demeaned g*x is g times the demeaned x; resampling whole players leaves these
    sums unchanged, which makes the player bootstrap a sum over resampled rows."""
    d = d[["key", "season", "y", "w", x, "g"]].dropna()
    d = d[d.w > 0]
    grp = [d.key, d.season]
    sw = d.w.groupby(grp).transform("sum")
    xt = d[x] - (d.w * d[x]).groupby(grp).transform("sum") / sw
    yt = d.y - (d.w * d.y).groupby(grp).transform("sum") / sw
    gt = d.g * xt
    t = pd.DataFrame({"key": d.key, "a": d.w * xt * xt, "b": d.w * xt * gt, "c": d.w * gt * gt,
                      "u": d.w * xt * yt, "v": d.w * gt * yt, "n": 1.0})
    return t.groupby("key").sum()


def _beta_gx(S: np.ndarray) -> np.ndarray:
    a, b, c, u, v = (S[..., i] for i in range(5))
    det = a * c - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a * v - b * u) / det


def family_c(data: dict, rng) -> list[dict]:
    tabs = data["tabs"]
    gp = profiles(data)
    out = []
    for cid, flag, rows, feat, direction, label in GROUPS:
        if flag == "te_vs_wr":
            df = pd.concat([tabs["WR"].assign(g=0), tabs["TE"].assign(g=1)], ignore_index=True)
            members = None
        else:
            df = tabs[rows].copy()
            members = gp[flag]
            df = df[df.key.isin(members.index)]
            df["g"] = df.key.map(members)
        rec = {"id": cid, "label": label, "feature": feat, "direction": direction,
               "n_group": int(members.sum()) if members is not None else None,
               "n_rest": int((members == 0).sum()) if members is not None else None}
        for tag, seasons in (("sel", SEL), ("2025", (TEST,)), ("2026", (REPL,))):
            d = df[df.season.isin(seasons)]
            if d[feat].notna().sum() == 0 or d.loc[d[feat].notna(), "g"].nunique() < 2:
                rec[tag] = None
                continue
            st = interaction_stats(d, feat)
            M = st[["a", "b", "c", "u", "v"]].to_numpy()
            est = float(_beta_gx(M.sum(0)))
            ix = rng.integers(0, len(M), (NBOOT, len(M)))
            boot = _beta_gx(M[ix].sum(1))
            boot = boot[np.isfinite(boot)]
            wrong = (boot >= 0) if direction == "lower" else (boot <= 0)
            g = df.drop_duplicates("key").set_index("key").g.reindex(st.index)
            rec[tag] = {"est": est, "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)),
                        "p": float((1 + wrong.sum()) / (1 + len(boot))), "games": int(st.n.sum()),
                        "players_group": int((g == 1).sum()), "players_rest": int((g == 0).sum())}
        out.append(rec)
        print(f"  {cid} {label:36s} sel {rec['sel'] and round(rec['sel']['est'], 4)}  2025 {rec['2025'] and (round(rec['2025']['est'], 4), round(rec['2025']['p'], 3))}")
    for x, a in zip(out, holm([(x.get("2025") or {}).get("p", 1.0) for x in out])):
        x["p_holm"] = a
    return out


# ============================================================================= diagnostics
def perm_precision(tabs_sel: dict, resA_list: list, nperm: int = 20000) -> dict:
    """Items whose 2,000-shuffle p sits at the floor (no shuffle beat the observed r): rerun the same shuffle null
    20,000 times so the p-value can be compared with Holm's first step (0.05/35) and Bonferroni across 82."""
    out = {}
    rng = np.random.default_rng(SEED + 7)
    for x in resA_list:
        sh = x["split_half"]
        if "p" not in sh or sh["p"] > 1.5 / (1 + NPERM):
            continue
        fn = stat_fn(x["kind"], x["name"])
        m = halves(tabs_sel[x["pos"]], fn, x["pos"], MIN_SMALL_HALF if x["kind"] == "play" else 0)
        a, b, va, vb = (m[c].to_numpy(float) for c in ("est_o", "est_e", "vol_o", "vol_e"))
        r = _wcorr(a, b, 2 / (1 / va + 1 / vb))[0]
        null = np.empty(nperm)
        for k in range(nperm):
            pi = rng.permutation(len(m))
            null[k] = _wcorr(a, b[pi], 2 / (1 / va + 1 / vb[pi]))[0]
        out[x["item"]] = {"r": float(r), "n": int(len(m)), "exceed": int(np.sum(null >= r)),
                          "p_20k": float((1 + np.sum(null >= r)) / (1 + nperm)),
                          "p_normal": float(1 - norm.cdf(np.arctanh(r) * math.sqrt(len(m) - 3)))}
    return out


def source_agreement(data: dict) -> dict:
    """How well the sources behind the opponent numbers agree (2022-2024 defense-games)."""
    f = data["feats"]
    f = f[f.season.isin(SEL)]
    pre = {k: float(f[[a, b]].corr().iloc[0, 1]) for k, (a, b) in {
        "man: coverage matrix vs nflverse participation (pre-game)": ("man_rate", "nv_man_rate"),
        "two-high: coverage matrix vs nflverse participation (pre-game)": ("twohigh_rate", "nv_two_rate"),
        "blitz: team-defense table vs nflverse 5+ rushers (pre-game)": ("blitz_rate", "nv_blitz5_rate"),
        "pressure: team-defense table vs nflverse pressure (pre-game)": ("press_rate", "nv_press_rate"),
        "men in the box: team-defense table vs nflverse 8+ share (pre-game)": ("box_rate", "nv_box8_rate")}.items()}
    cm, td = [], []
    for y in SEL:
        a = ds_read(DSDIR / f"coverage-matrix_{y}_week.csv")
        cm.append(pd.DataFrame({"season": y, "week": a.WEEK, "team": a.Name, "man_cm": _num(a["MAN %"]), "two_cm": _num(a["2-HI/MOF O %"])}))
        b = ds_read(DSDIR / f"team-defense-box_{y}_week.csv")
        td.append(pd.DataFrame({"season": y, "week": b.WEEK, "team": b.Name, "man_td": _num(b["MAN %"]), "two_td": _num(b["2-HIGH %"])}))
    j = pd.concat(cm).merge(pd.concat(td), on=["season", "week", "team"])
    pre["man %: coverage matrix vs team-defense table (same game)"] = float(j[["man_cm", "man_td"]].corr().iloc[0, 1])
    pre["two-high %: coverage matrix vs team-defense table (same game)"] = float(j[["two_cm", "two_td"]].corr().iloc[0, 1])
    pre["_games_matched"] = int(len(j))
    return pre


def practical_scale(data: dict, x: dict) -> tuple[float, str]:
    """Multiply a slope or gap by this to get the per-game effect of a 1 SD different opponent for a typical
    eligible player (median opportunities per game; for play-level gaps, times the SD of the pre-game coverage rate)."""
    t = data["tabs"][x["pos"]]
    t = t[t.season.isin(SEL)]
    vol = t.groupby("key").w.sum()
    keys = vol.index[vol >= MIN_ERA[x["pos"]]]
    opp = float(t[t.key.isin(keys)].w.median())
    unit = {"WR": "yds", "TE": "yds", "RBrec": "yds", "RBrush": "yds", "QB": "EPA"}[x["pos"]]
    if x["kind"] == "game":
        return opp, unit
    f = data["feats"]
    sd = float(f.loc[f.season.isin(SEL), f"{RATE_FOR[(x['pos'], x['name'])]}_rate"].std())
    return opp * sd, unit


# ============================================================================= report
def _f(x, nd=3, sign=True):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def label(pos: str, name: str) -> str:
    return f"{POS_LABEL[pos]} x {FEAT_LABEL.get(name) or SPLIT_LABEL.get(name)}"


def pass_a(x: dict) -> bool:
    return x.get("p_holm", 1.0) < 0.05 and (x["season_to_season"].get("r") or -1) > 0


def pass_b(x: dict) -> bool:
    a, b = x.get("2025") or {}, x.get("2026")
    ok26 = True if not b or not b.get("n_players") else b["delta"] > 0
    return (x.get("p_holm", 1.0) < 0.05 and (a.get("random_pct") or 0) >= 0.95 and (a.get("delta_pct") or -1) >= 0.5
            and ok26)


def pass_c(x: dict) -> bool:
    sel = x.get("sel") or {}
    right = (sel.get("est", 0) < 0) if x["direction"] == "lower" else (sel.get("est", 0) > 0)
    return x.get("p_holm", 1.0) < 0.05 and right


def write_report(resA: list, resB: list, resC: list, data: dict, diag: dict) -> None:
    keep = ""
    if REPORT.exists():
        m = re.search(r"<!-- verdict -->(.*?)<!-- /verdict -->", REPORT.read_text(encoding="utf-8"), re.S)
        keep = m.group(1) if m else ""
    nA, nB, nC = sum(map(pass_a, resA)), sum(map(pass_b, resB)), sum(map(pass_c, resC))
    L = ["# Player-specific matchup sensitivity", "",
         "Generated by `matchup_model/research/player_sensitivity_study.py` (`select`, then `evaluate`). Pre-registered "
         "in `player_sensitivity_prereg.md` (commit c292ced, before anything ran); the frozen lists in "
         "`player_sensitivity_frozen.csv` were committed and pushed (8adade5) before any 2025-2026 outcome was read.", "",
         "<!-- verdict -->" + (keep or "\n## Verdict\n\n(to be written from the tables below)\n") + "<!-- /verdict -->", ""]
    # ---------------------------------------------------------------- ledger
    L += ["## Test ledger", "",
          "| Family | What | Decision tests | Correction | Passed |", "|---|---|---|---|---|",
          f"| A | Does player-to-player variation in sensitivity exist? (2022-2024 odd vs even weeks) | 35 | Holm across 35 + season-to-season r > 0 | {nA} |",
          f"| B | Frozen lists of sensitive players, tested on 2025 (2026 where data exist) | 35 | Holm across 35 + beat 95% of random sets + Delta >= 0.5% + 2026 Delta > 0 | {nB} |",
          f"| C | Role groups fixed in advance, tested on 2025 | 8 | Holm across 8 + 2022-2024 sign | {nC} |",
          f"| D | Individual CBs with real coverage assignments (shadow index) | 4 | Holm across 4 | {diag.get('familyD', 'not run (see Family D)')} |",
          "| **Total** | | **82** | Bonferroni across all 82 = alpha 0.00061, shown for anything that passes | |", "",
          "Diagnostics run (not decision tests, listed so nothing is hidden): the 35 season-to-season correlations (the "
          "secondary condition of Family A); the 2026 replications (secondary conditions of Family B and C); the 'common "
          "slope only' Delta and a game-level bootstrap p for each Family B list; one 20,000-shuffle precision rerun; 7 "
          "source-agreement correlations; five D1 variants (by era, travel shadows only, controlling for the defense's "
          "EPA allowed, the routes against the CB only); the D2 split-half and season-to-season correlations; 4 "
          "agreement checks between the Chrome pulls and the tables already on disk.", ""]
    # ---------------------------------------------------------------- Family A
    L += ["## Family A: does player-to-player variation in sensitivity exist? (2022-2024 only)", "",
          "Split-half r = weighted correlation across players of their odd-week and even-week slopes (game level: change "
          "in his production per opportunity per 1 SD of the opponent's pre-game number, within player-season) or gaps "
          "(play level: his production per opportunity against coverage A minus against coverage B), against 2,000 "
          "shuffles of the player labels (one-sided). tau = SD of TRUE slopes across players (from the split-half "
          "covariance; bracket = bootstrap 95% interval of tau^2). Rel. = how much of a player's measured slope is real "
          "with one season (16 games) or three (48). Games = how many games of his own data before his slope is 50% / "
          "70% signal. Smallest detectable tau = 80% power at alpha 0.05 and at Holm's first step (0.05/35). Per-game "
          "columns turn tau into the effect of a 1 SD different opponent for a typical eligible player (median "
          "opportunities per game; for gaps, times the SD of the defenses' pre-game coverage rate).", "",
          "| Item | Unit | Players | Split-half r | p | Holm p | Season-to-season r [95%] (pairs) | Common | tau [tau^2 95%] | tau per game | Rel. 1 / 3 seasons | Games for .5 / .7 | Smallest detectable tau (.05 / Holm) | Same, per game (Holm) | Pass |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in resA:
        sh, ss, pr = x["split_half"], x["season_to_season"], x["power"]
        lab = label(x["pos"], x["name"])
        if "r" not in sh:
            L.append(f"| {lab} | {UNITS[x['pos']]} | {sh.get('n_players', 0)} | too few players at the pre-registered volume | | | | | | | | | | | no |")
            continue
        scale, unit = practical_scale(data, x)
        t2 = sh["tau2"]
        tau = math.sqrt(t2) if t2 > 0 else 0.0
        g50, g70 = pr.get("games_r50", math.inf), pr.get("games_r70", math.inf)
        gtxt = "never (tau^2 <= 0)" if not math.isfinite(g50) else f"{g50:.0f} / {g70:.0f}"
        s2s = f"{_f(ss.get('r'))} [{_f(ss.get('lo'))}, {_f(ss.get('hi'))}] ({ss.get('n_pairs', 0)})" if "r" in ss else "-"
        L.append(f"| {lab} | {UNITS[x['pos']]} | {sh['n_players']} | {_f(sh['r'])} | {sh['p']:.4f} | {x['p_holm']:.3f} | {s2s} | "
                 f"{_f(sh['common'], 4)} | {tau:.4f} [{_f(sh['tau2_lo'], 5)}, {_f(sh['tau2_hi'], 5)}] | {tau * scale:.2f} {unit} | "
                 f"{pr.get('rel_1season', 0):.2f} / {pr.get('rel_3seasons', 0):.2f} | {gtxt} | "
                 f"{pr.get('tau_min_05', float('nan')):.4f} / {pr.get('tau_min_holm', float('nan')):.4f} | "
                 f"{pr.get('tau_min_holm', float('nan')) * scale:.2f} {unit} | {'**yes**' if pass_a(x) else 'no'} |")
    pp = diag.get("perm_precision") or {}
    if pp:
        L += ["", "Precision rerun (diagnostic) for items where none of the 2,000 shuffles beat the observed r:", ""]
        for k, v in pp.items():
            L.append(f"- {k}: r {_f(v['r'])} over {v['n']} players; {v['exceed']} of 20,000 shuffles beat it, p = {v['p_20k']:.5f} "
                     f"(normal approximation {v['p_normal']:.5f}). Holm's first step needs < {0.05 / 35:.5f}; Bonferroni across all 82 "
                     f"needs < {0.05 / 82:.5f}.")
    # ---------------------------------------------------------------- Family B
    L += ["", "## Family B: frozen lists tested on 2025 (2026 where the data exist)", "",
          "Each listed player's projection P0 (his previous 16 games, shrunk to the position mean) is adjusted by his own "
          "shrunk slope x (this opponent's pre-game number - his average opponent's over the same 16 games). Delta = "
          "opportunity-weighted MSE(P0) - MSE(adjusted), positive = the adjustment helped; % = share of MSE(P0). "
          "p = bootstrap over the listed players (one-sided), Holm across the 35. Beat random = share of 1,000 random "
          "sets of non-listed eligible players (same size, matched on 2022-2024 volume quintile, each adjusted by its own "
          "shrunk slope) that the list beat. Common only = Delta when everyone gets the position's common slope. "
          "Adjustment = median (90th percentile) size of the change actually applied, per game.", "",
          "| Item | Listed | 2025 players / games | 2025 Delta (% of MSE) | p | Holm p | p, games (diag.) | Beat random | Common only (%) | Adjustment per game, median (p90) | 2026 players / games | 2026 Delta (%) | Pass |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in resB:
        a, b = x.get("2025") or {}, x.get("2026") or {}
        pos, kind, name = x["item"].split(":")
        lab = label(pos, name)
        if not x["n_listed"]:
            L.append(f"| {lab} | 0 (tau^2 <= 0 or too few players) | - | - | - | - | - | - | - | - | - | - | no |")
            continue
        unit = "EPA" if pos == "QB" else "yds"
        c25 = f"{_f(a.get('delta'), 5)} ({_f(a.get('delta_pct'), 2)}%)" if a.get("n_players") else "-"
        cc = f"{_f(100 * a['delta_common'] / a['mse0'], 2)}%" if a.get("n_players") else "-"
        adj = f"{a['adj_med_game']:.2f} ({a['adj_p90_game']:.2f}) {unit}" if a.get("n_players") else "-"
        c26 = f"{_f(b.get('delta'), 5)} ({_f(b.get('delta_pct'), 2)}%)" if b.get("n_players") else "no 2026 data"
        L.append(f"| {lab} | {x['n_listed']} | {a.get('n_players', 0)} / {a.get('n_rows', 0)} | {c25} | "
                 f"{a.get('p_boot', float('nan')):.3f} | {x['p_holm']:.3f} | {a.get('p_games', float('nan')):.3f} | {_f(a.get('random_pct'), 2, False)} | {cc} | {adj} | "
                 f"{b.get('n_players', 0)} / {b.get('n_rows', 0)} | {c26} | {'**yes**' if pass_b(x) else 'no'} |")
    te = next((x for x in resB if x["item"] == "TE:game:man"), {})
    L += ["", "The pre-registered p bootstraps the listed players. With one or two players in a list it cannot vary "
          "(every draw is the same player), so the TE x man rate item's p = 0.000 is an artifact: its 2025 list is Cole Kmet "
          f"alone (16 games). Bootstrapping his games instead (the 'p, games' column, a diagnostic) gives "
          f"{(te.get('2025') or {}).get('p_games', float('nan')):.3f}, and on 2026 the same adjustment made his projection "
          "worse (-6.2%), so the item fails either way."]
    # ---------------------------------------------------------------- Family C
    L += ["", "## Family C: role groups fixed in advance", "",
          "Interaction = the group's slope minus the rest of the position's, per 1 SD of the opponent's pre-game number "
          "(units as in Family A), from an opportunity-weighted regression with player-season fixed effects. One-sided in "
          "the pre-registered direction; 2,000 bootstrap draws of players; Holm across the 8.", "",
          "| # | Group | Direction | Players (group / rest, 2025) | 2022-2024 [95%] | 2025 [95%] | p | Holm p | 2026 [95%] | Pass |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for x in resC:
        def ci(r):
            return "no data" if not r else f"{_f(r['est'], 4)} [{_f(r['lo'], 4)}, {_f(r['hi'], 4)}]"
        t25 = x.get("2025") or {}
        L.append(f"| {x['id']} | {x['label']} | {x['direction']} | {t25.get('players_group', '-')} / {t25.get('players_rest', '-')} | "
                 f"{ci(x['sel'])} | {ci(x['2025'])} | {t25.get('p', float('nan')):.3f} | {x['p_holm']:.3f} | {ci(x['2026'])} | "
                 f"{'**yes**' if pass_c(x) else 'no'} |")
    # ---------------------------------------------------------------- Family D
    L += ["", "## Family D: individual cornerbacks with real coverage assignments", "", diag.get("familyD_text", "Not run.")]
    # ---------------------------------------------------------------- priced in
    L += ["", "## Priced in?", "", "Not run, by the pre-registered rule: nothing passed Family B or C, and D1 failed, so there is "
          "no adjustment to check against the FantasyPoints projection or the DraftKings closing lines. The two things that "
          "did pass (Family A's WR two-high vs single-high gap, D4's cornerback stability) say variation exists, not that "
          "it can be used to move a projection."]
    # ---------------------------------------------------------------- deviations
    L += ["", "## Deviations from the pre-registration", "",
          "Decided before any outcome was read unless marked otherwise:", "",
          "1. Man and two-high rates come from the Data Suite coverage matrix instead of the team-defense table. Same "
          "charting (the two agree at +1.00 game by game, below) and the coverage matrix also covers 2026 weeks 1-6.",
          "2. EPA per dropback allowed and fantasy points allowed by position are computed from nflverse play-by-play "
          "(PPR: 1 a catch, 0.1 a yard, 6 a touchdown) instead of the team-defense table, so every season including "
          "2026 has them.",
          "3. A play-level gap is turned into a game adjustment with the opponent's pre-game rate of that coverage from "
          "the same source as the gap (Data Suite for WR/TE, nflverse participation for RB/QB).",
          "4. 2026 replication exists only where 2026 data do: man and two-high (coverage matrix through week 6, so for "
          "2026 weeks 8-13 the defense's pre-game rate is its last 16 charted games, i.e. a few weeks stale), EPA and "
          "fantasy points allowed, yards per carry allowed. Blitz, pressure, men in the box and every participation-based "
          "item stop at 2025. WR/TE 2026 weeks 7-12 come from the receiving-advanced table (routes and yards; no "
          "coverage splits). No item that failed 2025 could have been rescued by 2026, so the gaps change no decision.",
          "5. WR/TE rows are keyed by name + position (the older exports have no player id); a name shared by two "
          "players in the same week is dropped as ambiguous.",
          "6. RB rushing x 8+ in the box had only 5 players at the pre-registered volume (60 carries against 8+ boxes "
          "in each half); it is reported as untestable, not dropped.",
          "7. Added after seeing results, as diagnostics only: a 20,000-shuffle rerun for the item at the 2,000-shuffle "
          "floor, and the game-level bootstrap for Family B lists. Neither changes a decision: the first only makes the "
          "Family A pass more certain, and the TE x man rate item fails on 2026 under either bootstrap.",
          "8. Family D definitions (shadow game, CB quality, top CB, eras) were fixed in `cb_shadow_study.py` before its "
          "outcomes were examined; the pre-registration named the tests but not these details. D1, D3 and D4 use "
          "2022-2026 because nothing in them is fitted (every predictor is pre-game); D2 selects on 2022-2024 and tests "
          "on 2025-2026."]
    # ---------------------------------------------------------------- diagnostics
    sa = diag.get("source_agreement") or {}
    L += ["", "## Diagnostics", "", "Source agreement (correlation across 2022-2024 defense-games):", ""]
    for k, v in sa.items():
        if not k.startswith("_"):
            L.append(f"- {k}: {v:+.2f}")
    L += ["", diag.get("extra", ""), ""]
    REPORT.write_text("\n".join(L).rstrip() + "\n", encoding="utf-8")


def run_evaluate() -> None:
    data = build()
    resA_list = json.loads((CACHE / "familyA.json").read_text(encoding="utf-8"))
    resA = {x["item"]: x for x in resA_list}
    frozen = pd.read_csv(FROZEN) if FROZEN.exists() and FROZEN.stat().st_size > 5 else pd.DataFrame(columns=["item", "key"])
    rng = np.random.default_rng(SEED + 1)
    resB = family_b(data, frozen, resA, rng)
    resC = family_c(data, rng)
    tabs_sel = {pos: t[t.season.isin(SEL)] for pos, t in data["tabs"].items()}
    diag = {"perm_precision": perm_precision(tabs_sel, resA_list), "source_agreement": source_agreement(data)}
    dpath = CACHE / "familyD.json"
    if dpath.exists():
        diag.update(json.loads(dpath.read_text(encoding="utf-8")))
    else:
        diag["familyD_text"] = ("Not run. The cornerback and shadow-index pages need the signed-in Data Suite in Claude in "
                                "Chrome, and the extension was not connected on 2026-12-08 (checked three times). The "
                                "four tests are counted in the ledger as not run; nothing here speaks to individual "
                                "cornerbacks beyond `defender_influence_report.md`.")
    (CACHE / "familyB.json").write_text(json.dumps(resB, indent=1, default=float), encoding="utf-8")
    (CACHE / "familyC.json").write_text(json.dumps(resC, indent=1, default=float), encoding="utf-8")
    (CACHE / "diag.json").write_text(json.dumps(diag, indent=1, default=float), encoding="utf-8")
    write_report(resA_list, resB, resC, data, diag)
    print("pass A:", [x["item"] for x in resA_list if pass_a(x)])
    print("pass B:", [x["item"] for x in resB if pass_b(x)])
    print("pass C:", [x["id"] for x in resC if pass_c(x)])
    print("report ->", REPORT)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "select":
        run_select()
    elif mode == "evaluate":
        run_evaluate()
    else:
        print(__doc__)
