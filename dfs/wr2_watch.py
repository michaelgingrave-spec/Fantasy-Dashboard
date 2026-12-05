"""Forward check registered 2026-12-05, before the week-13 Sunday games: defenses against the market's WR2.

Where it comes from: matchup_model/research/defense_wr_rank_study.py (report defense_wr_rank_report.md) found that a defense's record against
its opponents' WR2 lines repeats within a season (not from one season to the next, so it is personnel, not a coordinator's scheme), while its
records against WR1s and WR3s are noise. Re-graded at DraftKings' own line and price (matchup_model/research/defense_wr_dk_check.md): 58.4% of
438 bets, +10.8%; the UNDERs won 59.7% (2025) and 63.0% (2026), the OVERs 53.5% and 54.4% where every WR2 OVER won only 45% (-13%). The study
tried several cuts before settling on this one, so those numbers are optimistic: the live record decides. These picks are NOT recommended bets:
they do not touch the win chances, the singles or the tickets of the Recommended Bets screen.

The rule
  WR2     a team's second-highest DraftKings receiving-yards line among its WRs that game (ties: the higher receptions line, then the name).
  record  per market (rec yds, receptions), the defense's results against WR2 lines in earlier weeks of the same season, graded against the
          closing line (the ten-book consensus where it was bought, our logged closing line otherwise) with the nflverse box scores.
  pick    with 5+ prior games: UNDER when the defense held 65%+ of WR2s under that line, OVER when 35% or fewer went under.
  spot    logged with each pick, not part of the rule: 'slot' when the WR2 ran 50%+ of his routes from the slot in the season's earlier
          weeks (Data Suite receiving-advanced weekly exports), 'outside' otherwise. The alignment check on the history
          (matchup_model/research/defense_wr2_alignment.md) found the effect mostly in slot WR2s (65% of 98 picks at DraftKings, +25%,
          both sides, both seasons) against 57% of 340 (+7%; their OVERs about break-even) for outside WR2s, while what the defense allowed
          on throws to that spot predicted nothing. A subgroup found on the same history, so the live record has to confirm it.
Picks are logged at the lines of the last pull before kickoff (a rebuild keeps the picks of games already started) and graded at DraftKings'
line and price by `python -m dfs.best_bets --grade N`. The defense records need the nflverse box scores and the closing lines of the earlier
weeks, which the weekly job keeps current.

pandas and the nflverse loaders are imported inside the functions; the screen reads the saved picks through dfs.best_bets.wr2_record.
"""
from __future__ import annotations

from datetime import datetime, timezone

from dfs.config import DATA

MARKETS = ("rec yds", "receptions")
STAT = {"rec yds": "receiving_yards", "receptions": "receptions"}
CUT = 0.65
MIN_PRIOR = 5
SLOT_CUT = 0.5
REGISTERED = "2026-12-05"
RULE_TEXT = ("Tracking only, not a recommendation yet. WR2 = a team's second-highest DraftKings receiving-yards line among its WRs. With 5+ "
             "games of the defense's record against WR2s this season: UNDER when 65%+ of them went under, OVER when 35% or fewer did. "
             "History at DraftKings prices: 58% of 438 bets, +11% (UNDERs about 60-63%, OVERs about 54%), with the cut chosen after looking, "
             "so expect less. Slot WR2s did better than outside WR2s in that history (65% vs 57% of picks); the live record checks that too.")
PROPS = DATA / "props"


def _ts(iso: str) -> datetime:
    return datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _no_vig(price_side: float, price_other: float) -> float:
    def imp(p):
        p = float(p)
        return -p / (-p + 100) if p < 0 else 100 / (p + 100)
    a, b = imp(price_side), imp(price_other)
    return a / (a + b)


# ------------------------------------------------------------------ the defense records
def _consensus_lines(path, season: int):
    """Each player's closing line per week from a multi-book file: every book's main line (prices closest to a coin flip), then the median
    across books (if the median falls between two lines, the main line of the most balanced book)."""
    import numpy as np
    import pandas as pd
    if not path.exists():
        return pd.DataFrame(columns=["week", "player", "market", "line"])
    d = pd.read_csv(path)
    d = d[(d["season"] == season) & d["market"].isin(MARKETS)].copy()
    po = np.where(d.over_price < 0, -d.over_price / (-d.over_price + 100), 100 / (d.over_price + 100))
    pu = np.where(d.under_price < 0, -d.under_price / (-d.under_price + 100), 100 / (d.under_price + 100))
    d["dist"] = np.abs(po / (po + pu) - 0.5)
    d = d.sort_values("dist", kind="mergesort").drop_duplicates(["week", "player", "market", "book"])
    g = d.groupby(["week", "player", "market"])
    out = g.agg(med=("point", "median"), best=("point", "first")).reset_index()
    out["line"] = np.where((out.med * 2) % 1 == 0, out.med, out.best)
    return out[["week", "player", "market", "line"]]


def season_lines(season: int):
    """Closing lines of every week on file: the ten-book file's consensus where it exists, our logged closing line (line_history) otherwise."""
    import pandas as pd
    mb = _consensus_lines(PROPS / f"historical_lines_{season}_multibook.csv", season)
    lh = pd.read_csv(PROPS / "line_history.csv")
    lh = lh[(lh["season"] == season) & lh["market"].isin(MARKETS) & ~lh["week"].isin(set(mb["week"]))]
    lh = lh.drop_duplicates(["week", "player", "market"], keep="last")[["week", "player", "market", "line"]]
    return pd.concat([mb, lh], ignore_index=True)


def rank_wrs(lines):
    """Rank each team's WRs within a week by their receiving-yards line (1 = the market's WR1). Ties: the higher receptions line, then the
    name, so the order never depends on how a sort happens to break ties. `lines`: week, team, nk, market, line (WRs only)."""
    yl = lines[lines["market"] == "rec yds"][["week", "team", "nk", "line"]]
    rl = lines[lines["market"] == "receptions"][["week", "nk", "line"]].rename(columns={"line": "rec_line"})
    yl = yl.merge(rl, on=["week", "nk"], how="left").fillna({"rec_line": -1.0})
    yl = yl.sort_values(["line", "rec_line", "nk"], ascending=[False, False, True], kind="mergesort")
    yl["rank"] = yl.groupby(["week", "team"]).cumcount() + 1
    return yl[["week", "team", "nk", "rank"]]


def graded_wr_lines(season: int, before_week: int, lines=None, box=None):
    """Every WR closing line of the season before `before_week` with the market's rank, the box-score result and over / under (pushes out)."""
    import numpy as np
    from dfs.names import normalize_name
    lines = season_lines(season) if lines is None else lines
    if box is None:
        from matchup_model.opp import data as D
        box = D.player_weeks()
    box = box[(box["season"] == season) & (box["position"] == "WR") & (box["week"] < before_week)]
    box = box.assign(nk=box["player_display_name"].map(normalize_name))[["week", "nk", "team", "opponent_team", *STAT.values()]]
    ln = lines[lines["week"] < before_week].assign(nk=lambda x: x["player"].map(normalize_name))
    d = ln.merge(box, on=["week", "nk"], how="inner")
    d = d.merge(rank_wrs(d), on=["week", "team", "nk"], how="inner")
    d["actual"] = np.where(d["market"] == "rec yds", d["receiving_yards"], d["receptions"])
    d = d[d["actual"] != d["line"]].copy()
    d["under"] = (d["actual"] < d["line"]).astype(int)
    return d.rename(columns={"opponent_team": "opp"})


def defense_records(season: int, before_week: int, lines=None, box=None) -> dict:
    """{(defense, market): (WR2 lines faced, how many went under)} over the season's weeks before `before_week`."""
    d = graded_wr_lines(season, before_week, lines, box)
    d = d[d["rank"] == 2]
    g = d.groupby(["opp", "market"])["under"].agg(["size", "sum"])
    return {k: (int(v["size"]), int(v["sum"])) for k, v in g.iterrows()}


def slot_pct(share: float) -> int:
    """The slot share as a whole percent, rounded down so the label agrees with the 50% cut (0.499 -> 49, never 50)."""
    return int(round(share * 1000)) // 10


def slot_shares(season: int, before_week: int) -> dict:
    """{normalized name: share of his routes run from the slot over the season's weeks before `before_week`}, from the Data Suite
    receiving-advanced weekly exports in data/dfs/matchup (empty when none is on file)."""
    import pandas as pd
    from dfs.names import normalize_name
    from matchup_model import config as MC
    cols = ["Name", "WEEK", "RTE", "SLOT RTE %"]
    frames = []
    for path in sorted(MC.DATA.glob(f"receiving-advanced_{season}wk*_week.csv")):
        d = pd.read_csv(path, header=1)                  # two header rows: the column group, then the column name
        if set(cols) <= set(d.columns):
            frames.append(d.loc[d["Name"].notna() & (d["Name"] != "League Avg"), cols])
    if not frames:
        return {}
    d = pd.concat(frames, ignore_index=True)
    for c in cols[1:]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=cols[1:])
    d = d[d["WEEK"] < before_week].assign(nk=lambda x: x["Name"].map(normalize_name)).drop_duplicates(["nk", "WEEK"])
    g = d.assign(slot=d["RTE"] * d["SLOT RTE %"] / 100).groupby("nk")[["slot", "RTE"]].sum()
    g = g[g["RTE"] > 0]
    return (g["slot"] / g["RTE"]).round(3).to_dict()


# ------------------------------------------------------------------ this week's picks
def picks(rows: list[dict], records: dict, now: datetime | None = None, cut: float = CUT, min_prior: int = MIN_PRIOR,
          slots: dict | None = None) -> list[dict]:
    """The rule's picks from a week's scored DraftKings rows (dfs.best_bets.score), for games that have not kicked off. `slots`: each
    player's slot share of routes (slot_shares), logged with the pick as its 'spot'."""
    from dfs.names import normalize_name
    now = now or datetime.now(timezone.utc)
    slots = slots or {}
    rec_line = {(r["player"], r.get("team")): r["line"] for r in rows if r["market"] == "receptions"}
    by_team: dict = {}
    for r in rows:
        if (r["market"] == "rec yds" and (r.get("ctx") or {}).get("pos") == "WR" and r.get("team") and r.get("opp")
                and _ts(r["commence"]) > now):
            by_team.setdefault((r["game"], r["team"]), []).append(r)
    out = []
    for (game, team), wrs in sorted(by_team.items()):
        if len(wrs) < 2:
            continue
        wrs = sorted(wrs, key=lambda r: (-r["line"], -rec_line.get((r["player"], team), -1.0), normalize_name(r["player"])))
        wr1, wr2 = wrs[0], wrs[1]
        for market in MARKETS:
            row = next((r for r in rows if r["player"] == wr2["player"] and r.get("team") == team and r["market"] == market), None)
            n, unders = records.get((wr2["opp"], market), (0, 0))
            if row is None or n < min_prior:
                continue
            rate = unders / n
            side = "under" if rate >= cut else ("over" if rate <= 1 - cut else None)
            if side is None:
                continue
            price = row["price"] if side == "under" else row["over_price"]
            other = row["over_price"] if side == "under" else row["price"]
            fd_price = row.get("fd_under_price") if side == "under" else row.get("fd_over_price")
            share = slots.get(normalize_name(row["player"]))
            out.append({"player": row["player"], "team": team, "opp": wr2["opp"], "game": game, "kickoff": row.get("kickoff"),
                        "commence": row["commence"], "market": market, "side": side, "line": row["line"], "price": int(price),
                        "p_market": round(_no_vig(price, other), 4), "fd_line": row.get("fd_line"),
                        "fd_price": None if fd_price is None else int(fd_price), "wr1": wr1["player"],
                        "def_n": n, "def_unders": unders, "def_rate": round(rate, 3), "slot_share": share,
                        "spot": None if share is None else ("slot" if share >= SLOT_CUT else "outside"),
                        "also_recommended": bool(side == "under" and row.get("in_rule") and row.get("ev", 0) > 0),
                        "against_single": bool(side == "over" and row.get("in_rule") and row.get("ev", 0) > 0)})
    return out


def merge(old: list[dict] | None, new: list[dict], now: datetime | None = None) -> list[dict]:
    """A rebuild's picks: the ones logged before kickoff for games already started stay as they were; the rest come from the new lines."""
    now = now or datetime.now(timezone.utc)
    kept = [p for p in (old or []) if _ts(p["commence"]) <= now]
    started = {p["game"] for p in kept}
    return kept + [p for p in new if p["game"] not in started and _ts(p["commence"]) > now]


def section(season: int, week: int, rows: list[dict], old: dict | None = None, now: datetime | None = None, records: dict | None = None) -> dict:
    """The week file's "wr2" block: the rule, when the picks were logged, and the picks (old picks of started games kept)."""
    now = now or datetime.now(timezone.utc)
    records = defense_records(season, week) if records is None else records
    try:
        slots = slot_shares(season, week)
    except Exception as e:                               # noqa: BLE001 - the spot is a label, not part of the rule
        print(f"WR2 picks logged without the slot / outside label ({type(e).__name__}: {e})")
        slots = {}
    new = picks(rows, records, now, slots=slots)
    return {"rule": RULE_TEXT, "registered": REGISTERED, "logged_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "records_before_week": week, "picks": merge((old or {}).get("wr2", {}).get("picks"), new, now)}
