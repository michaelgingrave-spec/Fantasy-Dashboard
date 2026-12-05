"""Step 2 of the defense-vs-WR study's next steps (2026-12-05): is the WR2 effect the slot / CB2 matchup?

    python -m matchup_model.research.defense_wr2_alignment      # writes matchup_model/research/defense_wr2_alignment.md

defense_wr_rank_study.py found that a defense's record against the market's WR2 (graded against the consensus closing line) repeats
within a season but not from 2025 to 2026, and defense_wr_dk_check.py found it is not passing volume (a defense's WR1 and WR2 under rates
do not move together). What is left is who covers the WR2: the slot corner when the WR2 plays inside, the CB2 when he plays outside.
Questions, fixed before looking at any result:
  A. Does the effect live in slot WR2s, outside WR2s, or both? Alignment = the WR2's share of routes run from the slot in EARLIER weeks
     of the season (Data Suite receiving-advanced weekly exports); slot = 50% or more.
  B. The defense's record against the OTHER WRs with lines (the market's WR1s and WR3s) who line up where this WR2 does: does it predict
     the WR2, and does the WR2 record keep its value once that is known? If the slot corner or the CB2 were the whole story, the record
     against WRs at that spot would carry most of it.
  C. 2025 only (the per-week defense alignment exports stop there): yards and catches the defense allowed per game on throws to slot /
     outside receivers in earlier weeks, against the same question.
Grading as in the study: each WR line against the consensus closing line, pushes out, defense records from earlier weeks of the same
season, 5+ prior games on the record in question. 'Slope' = how many points the under rate moves per point of the defense's prior under
rate (a linear probability fit); ranges are 95% bootstrap ranges that resample whole defense-seasons, because a defense's lines share
its record and are not independent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dfs.names import norm_team, normalize_name
from matchup_model.config import DATA as MATCHUP_DATA
from matchup_model.research import defense_wr_rank_study as W

OUT = Path(__file__).resolve().parent / "defense_wr2_alignment.md"
SEASONS = (2025, 2026)
MARKETS = ("rec yds", "receptions")
SLOT_CUT = 0.5
MIN_PRIOR = 5
CUT = 0.65
N_BOOT = 2000
RNG = np.random.default_rng(11)


def _read_export(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, header=1)
    return d[d["Name"].notna() & (d["Name"] != "League Avg")]


# ------------------------------------------------------------------ data
def slot_share() -> pd.DataFrame:
    """Running totals per player-season by week: routes and routes from the slot (Data Suite receiving-advanced weekly exports)."""
    frames = []
    for s in SEASONS:
        for p in sorted(MATCHUP_DATA.glob(f"receiving-advanced_{s}wk*_week.csv")):
            d = _read_export(p)[["Name", "WEEK", "RTE", "SLOT RTE %"]].copy()
            d["season"] = s
            frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["name_key"] = d["Name"].map(normalize_name)
    for c in ("WEEK", "RTE", "SLOT RTE %"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.dropna(subset=["WEEK", "RTE", "SLOT RTE %"]).rename(columns={"WEEK": "week"})
    d["week"] = d["week"].astype("int64")
    d = d.drop_duplicates(["season", "name_key", "week"]).sort_values(["season", "name_key", "week"])
    d["slot_rte"] = d["RTE"] * d["SLOT RTE %"] / 100
    g = d.groupby(["season", "name_key"])
    d["cum_slot"], d["cum_rte"] = g["slot_rte"].cumsum(), g["RTE"].cumsum()
    return d[["season", "name_key", "week", "cum_slot", "cum_rte"]]


def with_alignment(d: pd.DataFrame, sh: pd.DataFrame) -> pd.DataFrame:
    """Each line with the player's slot share over the season's earlier weeks and grp = 'slot' / 'wide' (None with no earlier week)."""
    left = d.assign(week=d["week"].astype("int64"), season=d["season"].astype("int64"), _row=np.arange(len(d))).sort_values("week")
    m = pd.merge_asof(left, sh.sort_values("week"), on="week", by=["season", "name_key"], allow_exact_matches=False)
    m = m.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    m["slot_share"] = m["cum_slot"] / m["cum_rte"]
    m["grp"] = np.where(m["slot_share"].isna(), None, np.where(m["slot_share"] >= SLOT_CUT, "slot", "wide"))
    return m


def prior(d: pd.DataFrame, src: pd.DataFrame, keys: list[str]) -> tuple[pd.Series, pd.Series]:
    """For each row of `d`: the number of `src` lines with the same keys in earlier weeks of the same season, and the share under."""
    wk = src.groupby(["season", *keys, "week"])["under"].agg(u="sum", n="size").reset_index().sort_values("week")
    wk[["cu", "cn"]] = wk.groupby(["season", *keys])[["u", "n"]].cumsum()
    left = d[["season", *keys, "week"]].assign(_row=np.arange(len(d))).sort_values("week")
    m = pd.merge_asof(left, wk[["season", *keys, "week", "cu", "cn"]], on="week", by=["season", *keys], allow_exact_matches=False)
    m = m.sort_values("_row")
    n = m["cn"].fillna(0).astype(int).to_numpy()
    return pd.Series(n, index=d.index), pd.Series((m["cu"] / m["cn"]).to_numpy(), index=d.index)


def defense_allowed_2025() -> pd.DataFrame:
    """2025 per defense-week: yards and catches allowed on throws to slot / outside receivers, as each defense's average over earlier
    weeks, standardized across defenses within the week (z > 0 = allowed more than most)."""
    out = []
    for a, grp in (("slot", "slot"), ("wide", "wide")):
        d = _read_export(MATCHUP_DATA / f"receiving-targetalign-{a}-defense_2025_week.csv")[["Name", "WEEK", "YDS", "REC"]].copy()
        for c in ("WEEK", "YDS", "REC"):
            d[c] = pd.to_numeric(d[c], errors="coerce")
        d = d.dropna().rename(columns={"WEEK": "week"})
        d["opp"], d["grp"], d["week"] = d["Name"].map(norm_team), grp, d["week"].astype("int64")
        out.append(d[["opp", "grp", "week", "YDS", "REC"]])
    d = pd.concat(out, ignore_index=True)
    rows = []
    for w in range(2, 19):
        h = d[d.week < w].groupby(["opp", "grp"])[["YDS", "REC"]].mean().reset_index()
        for col in ("YDS", "REC"):
            h[f"z_{col}"] = h.groupby("grp")[col].transform(lambda x: (x - x.mean()) / x.std(ddof=0))
        rows.append(h.assign(week=w))
    z = pd.concat(rows, ignore_index=True)
    z["season"] = 2025
    return z[["season", "week", "opp", "grp", "z_YDS", "z_REC"]]


# ------------------------------------------------------------------ statistics
def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0][1:]


def slopes(x: pd.DataFrame, cols: list[str]) -> list[tuple[float, float, float]]:
    """OLS slopes of `under` on the columns, each with a 95% bootstrap range over defense-seasons."""
    x = x.dropna(subset=cols)
    y, X = x["under"].to_numpy(float), x[cols].to_numpy(float)
    est = _ols(y, X)
    cl = (x["season"].astype(str) + x["opp"]).to_numpy()
    ids = {k: np.flatnonzero(cl == k) for k in np.unique(cl)}
    keys = list(ids)
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([ids[keys[i]] for i in RNG.integers(0, len(keys), len(keys))])
        boot.append(_ols(y[idx], X[idx]))
    boot = np.array(boot)
    return [(est[j], np.percentile(boot[:, j], 2.5), np.percentile(boot[:, j], 97.5)) for j in range(len(cols))]


def slope_gap(x: pd.DataFrame, col: str = "x2") -> tuple[float, float, float]:
    """Slope among slot WR2s minus slope among outside WR2s, with a 95% bootstrap range over defense-seasons."""
    x = x.dropna(subset=[col])
    y, v, slot = x["under"].to_numpy(float), x[col].to_numpy(float), (x["grp"] == "slot").to_numpy()
    def gap(i):
        a, b = i[slot[i]], i[~slot[i]]
        return _ols(y[a], v[a, None])[0] - _ols(y[b], v[b, None])[0]
    cl = (x["season"].astype(str) + x["opp"]).to_numpy()
    ids = {k: np.flatnonzero(cl == k) for k in np.unique(cl)}
    keys = list(ids)
    boot = [gap(np.concatenate([ids[keys[i]] for i in RNG.integers(0, len(keys), len(keys))])) for _ in range(N_BOOT)]
    return gap(np.arange(len(y))), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def _s(t: tuple[float, float, float], scale: float = 1.0) -> str:
    e, lo, hi = (scale * v for v in t)
    return f"{e:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def picks(x: pd.DataFrame) -> pd.DataFrame:
    e = x[x.n2 >= MIN_PRIOR]
    p = pd.concat([e[e.u2 >= CUT].assign(side="under"), e[e.u2 <= 1 - CUT].assign(side="over")], ignore_index=True)
    p["win"] = np.where(p.side == "under", p.under, 1 - p.under)
    return p


def _wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


# ------------------------------------------------------------------ report
def main() -> Path:
    d = with_alignment(W.build(), slot_share())
    d = d[d.season.isin(SEASONS) & d.market.isin(MARKETS)].reset_index(drop=True)
    wr2 = d[d["rank"] == 2].copy()
    wr2["n2"], wr2["u2"] = prior(wr2, wr2, ["opp", "market"])
    has = wr2[wr2.grp.notna()].copy()
    others = d[d["rank"].isin([1, 3]) & d.grp.notna()]
    has["na"], has["ua"] = prior(has, others, ["opp", "market", "grp"])
    has["x2"], has["xa"] = has.u2 - 0.5, has.ua - 0.5

    L = ["# Is the WR2-vs-defense effect the slot / CB2 matchup?", "",
         "_Generated by `python -m matchup_model.research.defense_wr2_alignment` (2026-12-05). WR lines graded against the consensus closing "
         "line (2025 and 2026 weeks with lines), defense records from earlier weeks of the same season, 5+ prior games. Slot WR = 50%+ of his "
         "routes from the slot in the season's earlier weeks (Data Suite receiving-advanced). Slope = points of under rate per point of the "
         "defense's prior under rate; ranges resample defense-seasons._", ""]

    # who the WR2s are
    share = d[d.grp.notna() & d.market.eq("rec yds")].groupby("rank")["grp"].apply(lambda g: (g == "slot").mean())
    L += ["## Who lines up where", "",
          f"Slot share among the market's WR1s {share.get(1, np.nan):.0%}, WR2s {share.get(2, np.nan):.0%}, WR3s {share.get(3, np.nan):.0%} "
          f"(rec yds lines with an alignment on file; {wr2.grp.isna().mean():.0%} of WR2 lines have no earlier week to classify and are left "
          "out below).", ""]

    # A
    L += ["## A. Slot WR2s vs outside WR2s", "",
          "| WR2s | Lines (5+ prior) | Under rate | Slope on the WR2 record | Rule picks (65/35) | Picks won | 95% range |", "|---|---|---|---|---|---|---|"]
    e = has[has.n2 >= MIN_PRIOR]
    for label, x in (("all with an alignment", e), ("slot", e[e.grp == "slot"]), ("outside", e[e.grp == "wide"])):
        p = picks(x)
        lo, hi = _wilson(int(p.win.sum()), len(p))
        L.append(f"| {label} | {len(x)} | {x.under.mean():.1%} | {_s(slopes(x, ['x2'])[0])} | {len(p)} | {p.win.mean():.1%} | "
                 f"{lo:.1%}-{hi:.1%} |")
    for mk in MARKETS:
        for g, gl in (("slot", "slot"), ("wide", "outside")):
            x = e[(e.grp == g) & (e.market == mk)]
            p = picks(x)
            L.append(f"| {gl}, {mk} | {len(x)} | {x.under.mean():.1%} | {_s(slopes(x, ['x2'])[0])} | {len(p)} | "
                     f"{p.win.mean():.1%} | |")
    L += ["", f"Slot slope minus outside slope: {_s(slope_gap(e))}.", "",
          "By season:", "", "| Season | WR2s | Lines | Slope on the WR2 record | Rule picks | Picks won |", "|---|---|---|---|---|---|"]
    for season in SEASONS:
        for g, gl in (("slot", "slot"), ("wide", "outside")):
            x = e[(e.season == season) & (e.grp == g)]
            p = picks(x)
            L.append(f"| {season} | {gl} | {len(x)} | {_s(slopes(x, ['x2'])[0])} | {len(p)} | {p.win.mean():.1%} |")
    from matchup_model.research import defense_wr_dk_check as K
    g = K.grade_at_dk(picks(e), K.dk_rows())
    L += ["", "The rule's picks graded at DraftKings' own closing line and price (2025 weeks 5-18, 2026 weeks 6-12):", "",
          "| WR2s | Side | Bets | Won | Return at DK prices |", "|---|---|---|---|---|"]
    for gr, gl in (("slot", "slot"), ("wide", "outside")):
        for side in ("under", "over", None):
            x = g[(g.grp == gr) & ((g.side == side) if side else True)]
            L.append(f"| {gl} | {side.upper() if side else 'both'} | {len(x)} | {x.win.mean():.1%} | {x.pnl.mean():+.1%} |")
    L.append("")

    # B
    b = has[(has.n2 >= MIN_PRIOR) & (has.na >= MIN_PRIOR)]
    L += ["## B. The defense's record against the other WRs at the same spot", "",
          "Same WR2 lines; 'spot record' = the defense's prior under rate against the market's WR1s and WR3s who line up where this WR2 "
          "does (slot or outside), same market. Both records need 5+ prior games.", "",
          "| WR2s | Lines | Slope: WR2 record alone | Spot record alone | Both: WR2 record | Both: spot record |", "|---|---|---|---|---|---|"]
    for label, x in (("all", b), ("slot", b[b.grp == "slot"]), ("outside", b[b.grp == "wide"])):
        one, two, both = slopes(x, ["x2"])[0], slopes(x, ["xa"])[0], slopes(x, ["x2", "xa"])
        L.append(f"| {label} | {len(x)} | {_s(one)} | {_s(two)} | {_s(both[0])} | {_s(both[1])} |")
    L.append("")

    # C
    z = defense_allowed_2025()
    c = has[(has.season == 2025) & (has.n2 >= MIN_PRIOR)].merge(z, on=["season", "week", "opp", "grp"], how="left")
    c["z"] = np.where(c.market == "rec yds", c.z_YDS, c.z_REC)
    miss = c.z.isna().mean()
    c = c.dropna(subset=["z"])
    L += ["## C. 2025: what the defense allowed on throws to that spot", "",
          "z = the defense's yards (rec yds lines) or catches (receptions lines) allowed per game on throws to receivers at the WR2's spot in "
          "earlier weeks, standardized across defenses (+1 = one SD more than most). A slope below 0 would mean more allowed -> fewer unders.",
          f"{len(c)} lines ({miss:.0%} unmatched).", "",
          "| WR2s | Lines | Slope: WR2 record alone | Allowed (z) alone | Both: WR2 record | Both: allowed (z) |", "|---|---|---|---|---|---|"]
    for label, x in (("all", c), ("slot", c[c.grp == "slot"]), ("outside", c[c.grp == "wide"])):
        one, two, both = slopes(x, ["x2"])[0], slopes(x, ["z"])[0], slopes(x, ["x2", "z"])
        L.append(f"| {label} | {len(x)} | {_s(one)} | {_s(two, 100)} pts | {_s(both[0])} | {_s(both[1], 100)} pts |")
    L.append("")
    OUT.write_text("\n".join(L), encoding="utf-8")
    return OUT


if __name__ == "__main__":
    print(main())
