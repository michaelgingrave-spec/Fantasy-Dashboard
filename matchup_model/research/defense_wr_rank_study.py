"""Do some defenses consistently hold a team's WR1 / WR2 under their Vegas line?

    python -m matchup_model.research.defense_wr_rank_study      # writes matchup_model/research/defense_wr_rank_report.md (+ CSV of per-defense records)

The grade is the betting grade only: did the receiver go OVER or UNDER the market's closing line (pushes dropped). Our own
projection is not used anywhere.

Lines
  2025 wk5-18  DraftKings + FanDuel closing snapshot (data/dfs/props/historical_lines_2025.csv)
  2026 wk6-12  ten-book closing snapshot            (data/dfs/props/historical_lines_2026_multibook.csv)
  2026 wk1-5   our logged closing line              (data/dfs/props/line_history.csv)
  Per book the main line is the point whose no-vig prices are closest to 50/50; the consensus line is the median across books;
  the market's P(over) is the mean no-vig P(over) of the books sitting on that line.

WR rank is decided BEFORE the game: within a team's game, WRs with a rec-yds line are ranked by that line (the market's WR1 is the
WR it expects the most yards from). Ranking by who actually led the team would leak the result into the grouping.

Questions
  1. Spread    - do defenses' over/under records vs WR1 / WR2 differ more than coin-flip noise would make them? (permutation test)
  2. Stability - does a defense's record in one half of the sample predict the other half? (odd/even weeks, 2025 -> 2026, same-DC)
  3. Money     - walk-forward: bet the under on WR1 only against defenses whose PRIOR record says they hold WR1s under.
  4. Shift     - when a defense takes away the WR1, does the WR2 go over in the same game? (the "philosophy" version of the idea)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dfs.names import normalize_name
from matchup_model.actuals import actuals
from src.team_utils import FULL_TO_ABBREV

ROOT = Path(__file__).resolve().parents[2]
PROPS = ROOT / "data" / "dfs" / "props"
OUT_DIR = Path(__file__).resolve().parent
REPORT = OUT_DIR / "defense_wr_rank_report.md"
TABLE = OUT_DIR / "defense_wr_rank_records.csv"
MARKETS = {"rec yds": "rec_yds", "receptions": "rec"}
RNG = np.random.default_rng(7)
N_PERM = 5000
JUICE_WIN = 100 / 110            # profit per unit staked on a -110 win


def american_to_prob(p):
    p = pd.to_numeric(p, errors="coerce")
    return np.where(p < 0, -p / (-p + 100), 100 / (p + 100))


def _book_lines(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d = d[d.market.isin(MARKETS)].copy()
    po, pu = american_to_prob(d.over_price), american_to_prob(d.under_price)
    d["p_over"] = po / (po + pu)
    # main line per book: prices closest to a coin flip
    d["dist"] = (d.p_over - 0.5).abs()
    d = d.sort_values("dist").drop_duplicates(["season", "week", "event_id", "player", "market", "book"])
    rows = []
    for (s, w, ev, pl, mk), g in d.groupby(["season", "week", "event_id", "player", "market"]):
        line = float(np.median(g.point))
        if line != round(line * 2) / 2:            # median of two different lines -> take the lower-vig book's line
            line = float(g.sort_values("dist").point.iloc[0])
        on = g[g.point == line]
        rows.append(dict(season=s, week=w, player=pl, market=mk, line=line,
                         p_over=on.p_over.mean() if len(on) else np.nan, n_books=g.book.nunique()))
    return pd.DataFrame(rows)


def _logged_lines(weeks) -> pd.DataFrame:
    lh = pd.read_csv(PROPS / "line_history.csv")
    lh = lh[(lh.season == 2026) & lh.week.isin(weeks) & lh.market.isin(MARKETS)].copy()
    bp = pd.to_numeric(lh["book %"], errors="coerce") / 100
    lh["p_over"] = np.where(lh.lean.eq("OVER"), bp, 1 - bp)
    lh = lh.drop_duplicates(["season", "week", "player", "market"], keep="last")
    return lh.assign(n_books=1)[["season", "week", "player", "market", "line", "p_over", "n_books"]]


def load_lines() -> pd.DataFrame:
    parts = [_book_lines(PROPS / "historical_lines_2025.csv"),
             _book_lines(PROPS / "historical_lines_2026_multibook.csv"),
             _logged_lines(range(1, 6))]
    out = pd.concat(parts, ignore_index=True)
    out["name_key"] = out.player.map(normalize_name)
    return out


def build() -> pd.DataFrame:
    """One row per graded WR line: season, week, team, opp (the defense), rank (1 = market's WR1), market, line, actual, over."""
    lines = load_lines()
    a = actuals()
    a = a[a.pos.eq("WR")][["season", "week", "name_key", "team", "opp", "rec", "rec_yds"]].copy()
    a["week"] = a.week.astype(int)
    d = lines.merge(a, on=["season", "week", "name_key"], how="inner")
    # pregame rank from the rec-yds line
    yl = d[d.market.eq("rec yds")][["season", "week", "team", "name_key", "line"]]
    rl = d[d.market.eq("receptions")][["season", "week", "name_key", "line"]].rename(columns={"line": "rec_line"})
    yl = yl.merge(rl, on=["season", "week", "name_key"], how="left").fillna({"rec_line": -1.0})
    # ties on the rec-yds line: the higher receptions line ranks first, then the name. A plain sort_values("line") leaves tied WRs in
    # an order that changes between platforms, which moved WR2 / WR3 results by about a point (fixed 2026-12-05).
    yl = yl.sort_values(["line", "rec_line", "name_key"], ascending=[False, False, True], kind="mergesort")
    yl["rank"] = yl.groupby(["season", "week", "team"]).cumcount() + 1
    d = d.merge(yl[["season", "week", "team", "name_key", "rank"]], on=["season", "week", "team", "name_key"], how="inner")
    d["actual"] = np.where(d.market.eq("rec yds"), d.rec_yds, d.rec)
    d = d[d.actual != d.line].copy()                       # pushes out
    d["over"] = (d.actual > d.line).astype(int)
    d["under"] = 1 - d.over
    d["miss_pct"] = (d.actual - d.line) / d.line.clip(lower=0.5)
    return d


# ---------------------------------------------------------------- analyses

def defense_table(d: pd.DataFrame) -> pd.DataFrame:
    g = d.groupby(["market", "rank", "opp"])
    t = g.agg(n=("under", "size"), unders=("under", "sum"), mkt_p_under=("p_over", lambda s: 1 - s.mean()),
              avg_miss_pct=("miss_pct", "mean")).reset_index()
    t["under_pct"] = t.unders / t.n
    return t


def spread_test(d: pd.DataFrame, min_n: int = 8) -> dict:
    """SD of per-defense under rates vs the SD you'd get if every defense were the same (outcomes shuffled within season)."""
    def sd_of_rates(x):
        r = x.groupby("opp").under.agg(["mean", "size"])
        r = r[r["size"] >= min_n]
        return r["mean"].std(), len(r)
    obs, n_def = sd_of_rates(d)
    null = np.empty(N_PERM)
    u = d.under.to_numpy().copy()
    seasons = d.season.to_numpy()
    idx = {s: np.where(seasons == s)[0] for s in np.unique(seasons)}
    tmp = d[["opp"]].copy()
    for i in range(N_PERM):
        for s, ix in idx.items():
            u[ix] = RNG.permutation(u[ix])
        tmp["under"] = u
        null[i] = sd_of_rates(tmp)[0]
    p = (null >= obs).mean()
    n_avg = d.groupby("opp").size().mean()
    base = d.under.mean()
    # share of observed variance that is real ("signal share"); rest is noise
    sig = max(obs ** 2 - np.mean(null ** 2), 0) / obs ** 2
    return dict(n=len(d), defenses=n_def, base_under=base, obs_sd=obs, null_sd=null.mean(), p=p, games_per_def=n_avg,
                signal_share=sig)


def _rate(x, by="opp"):
    return x.groupby(by).under.mean()


def stability(d: pd.DataFrame, coords: pd.DataFrame) -> dict:
    out = {}
    # odd vs even weeks, within each season, then pooled across seasons as (season, defense) units
    a = _rate(d[d.week % 2 == 1], ["season", "opp"])
    b = _rate(d[d.week % 2 == 0], ["season", "opp"])
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    out["odd_even_r"], out["odd_even_k"] = j.a.corr(j.b), len(j)
    # 2025 -> 2026
    a, b = _rate(d[d.season == 2025]), _rate(d[d.season == 2026])
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    out["yoy_r"], out["yoy_k"] = j.a.corr(j.b), len(j)
    same = coords[coords.same_dc].opp
    js = j[j.index.isin(same)]
    out["yoy_same_dc_r"], out["yoy_same_dc_k"] = js.a.corr(js.b), len(js)
    # first half vs second half of each season (weeks in time order: the way a bettor would actually use it)
    lo = d.groupby("season").week.transform(lambda w: w <= w.median())
    a, b = _rate(d[lo], ["season", "opp"]), _rate(d[~lo], ["season", "opp"])
    j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
    out["half_r"], out["half_k"] = j.a.corr(j.b), len(j)
    return out


def _r_ci(r, k):
    if not np.isfinite(r) or k < 4:
        return (np.nan, np.nan)
    z, se = np.arctanh(r), 1 / np.sqrt(k - 3)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


def walk_forward(d: pd.DataFrame, min_prior: int = 5, cuts=(0.55, 0.60, 0.65, 0.70), same_season: bool = False) -> pd.DataFrame:
    """For each line, the defense's record vs the same rank/market in EARLIER weeks (2025 history carries into 2026).
    Bet UNDER when the prior under rate >= cut, OVER when it is <= 1 - cut. Flat -110."""
    d = d.sort_values(["season", "week"]).copy()
    d["t"] = d.season * 100 + d.week
    prior_u, prior_n = [], []
    hist = d[["opp", "t", "under"]]
    for opp, t in zip(d.opp, d.t):
        h = hist[(hist.opp == opp) & (hist.t < t) & ((hist.t // 100 == t // 100) if same_season else True)].under
        prior_n.append(len(h)); prior_u.append(h.mean() if len(h) else np.nan)
    d["prior_u"], d["prior_n"] = prior_u, prior_n
    e = d[d.prior_n >= min_prior]
    rows = [dict(rule="bet every UNDER (baseline)", bets=len(e), win=e.under.mean())]
    for c in cuts:
        un = e[e.prior_u >= c]
        ov = e[e.prior_u <= 1 - c]
        wins = pd.concat([un.under, ov.over])
        rows.append(dict(rule=f"UNDER if prior under% >= {c:.0%} / OVER if <= {1-c:.0%}", bets=len(wins), win=wins.mean(),
                         under_bets=len(un), under_win=un.under.mean() if len(un) else np.nan))
    r = pd.DataFrame(rows)
    r["roi"] = r.win * JUICE_WIN - (1 - r.win)
    r["se_win"] = np.sqrt(r.win * (1 - r.win) / r.bets)
    return r


def shift_test(d: pd.DataFrame) -> dict:
    """Same team-game: does WR1 UNDER go with WR2 OVER (defense shifts volume) more than chance?"""
    y = d[d.market.eq("rec yds") & d["rank"].isin([1, 2])]
    p = y.pivot_table(index=["season", "week", "team", "opp"], columns="rank", values="over").dropna()
    p.columns = ["wr1_over", "wr2_over"]
    r = p.wr1_over.corr(p.wr2_over)
    both = p[p.wr1_over == 0]
    return dict(games=len(p), corr=r, p_wr2_over_given_wr1_under=both.wr2_over.mean(),
                p_wr2_over_given_wr1_over=p[p.wr1_over == 1].wr2_over.mean(), p_wr2_over=p.wr2_over.mean())


def dc_continuity() -> pd.DataFrame:
    c = pd.read_csv(ROOT / "Team Stats" / "nfl_coordinators_2021_2026.csv")
    c["opp"] = c.team.map(FULL_TO_ABBREV)
    p = c[c.season.isin([2025, 2026])].pivot_table(index="opp", columns="season", values="defensive_coordinator", aggfunc="first")
    p["same_dc"] = p[2025].str.strip().eq(p[2026].str.strip())
    return p.reset_index()[["opp", "same_dc"]]


# ---------------------------------------------------------------- report

def pct(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def main():
    d = build()
    coords = dc_continuity()
    tab = defense_table(d)
    tab.to_csv(TABLE, index=False)

    L = ["# Do defenses consistently hold WR1 / WR2 under their Vegas line?", "",
         "_Generated by `python -m matchup_model.research.defense_wr_rank_study`. Grade = OVER / UNDER the market's closing line; "
         "our projection is not used. WR1/WR2 = the team's highest / second-highest rec-yds line that game (decided before kickoff)._", "",
         f"Sample: {len(d):,} graded WR lines, {d.season.min()} wk{d[d.season==d.season.min()].week.min()} – "
         f"{d.season.max()} wk{d[d.season==d.season.max()].week.max()}; {d.opp.nunique()} defenses; "
         f"pushes dropped.", "",
         "## Verdict", "",
         "- **WR1: no.** Defenses' records vs the market's WR1 are no more spread out than coin flips would make them, the record "
         "does not repeat (odd/even weeks, half to half, year to year all ~0), and betting it walk-forward loses at every cut. "
         "The book already prices the defense into the WR1 line.",
         "- **WR2: a real but small lead.** The spread between defenses is wider than chance (rec yds p = 0.02), it repeats week to "
         "week within a season, and the walk-forward bet (UNDER vs defenses with a prior WR2 under rate >= 65%, OVER vs <= 35%) "
         "won ~58% in BOTH seasons and on both sides. It does NOT carry from 2025 to 2026, so it is a within-season (personnel) "
         "effect, not a coordinator philosophy. Several cuts and slices were tried; treat the ~+10% ROI as optimistic and "
         "track it live before staking more than small units.",
         "- **WR3: no.** Same null as WR1, so it is specific to the second option, not to every receiver behind WR1.",
         "- **The 'take away the WR1' philosophy shows no trace:** a WR1 under does not make the WR2 more likely to go over in the same game.",
         ""]

    L += ["## 1. League base rates (how often the WR goes UNDER)", "",
          "| Market | Rank | Lines | Under % | Market's implied under % |", "|---|---|---|---|---|"]
    for (mk, rk), g in d[d["rank"] <= 3].groupby(["market", "rank"]):
        L.append(f"| {mk} | WR{rk} | {len(g)} | {pct(g.under.mean())} | {pct(1 - g.p_over.mean())} |")
    L.append("")

    L += ["## 2. Do defenses differ more than coin-flip noise?", "",
          "Permutation test: shuffle the over/under outcomes across games (within season) 5,000 times and see how spread out "
          "the 32 defenses' under rates look when defense truly does not matter. *Signal share* = the part of the observed "
          "spread between defenses that is real; the rest is noise.", "",
          "| Market | Rank | Lines | Games / defense | Base under % | Observed SD of defense under % | SD if defense didn't matter | p | Signal share |",
          "|---|---|---|---|---|---|---|---|---|"]
    spreads = {}
    for mk in MARKETS:
        for rk, lab in [(1, "WR1"), (2, "WR2"), (3, "WR3"), ((1, 2), "WR1+WR2")]:
            sub = d[d.market.eq(mk) & (d["rank"].isin(rk) if isinstance(rk, tuple) else d["rank"].eq(rk))]
            s = spread_test(sub)
            spreads[(mk, lab)] = s
            L.append(f"| {mk} | {lab} | {s['n']} | {s['games_per_def']:.1f} | {pct(s['base_under'])} | {s['obs_sd']:.1%} | "
                     f"{s['null_sd']:.1%} | {s['p']:.2f} | {s['signal_share']:.0%} |")
    L.append("")

    L += ["## 3. Is a defense's record repeatable?", "",
          "Correlation across defenses between their WR under rate in one part of the sample and another. 0 = the record "
          "in one sample says nothing about the next one.", "",
          "| Market | Rank | Odd vs even weeks | 1st half vs 2nd half of season | 2025 → 2026 | 2025 → 2026, same DC only |",
          "|---|---|---|---|---|---|"]
    for mk in MARKETS:
        for rk, lab in [(1, "WR1"), (2, "WR2"), ((1, 2), "WR1+WR2")]:
            sub = d[d.market.eq(mk) & (d["rank"].isin(rk) if isinstance(rk, tuple) else d["rank"].eq(rk))]
            s = stability(sub, coords)
            def f(r, k):
                lo, hi = _r_ci(r, k)
                return f"{r:+.2f} [{lo:+.2f}, {hi:+.2f}] (k={k})"
            L.append(f"| {mk} | {lab} | {f(s['odd_even_r'], s['odd_even_k'])} | {f(s['half_r'], s['half_k'])} | "
                     f"{f(s['yoy_r'], s['yoy_k'])} | {f(s['yoy_same_dc_r'], s['yoy_same_dc_k'])} |")
    L += ["", "_Brackets: 95% interval. k = defenses (or defense-seasons) compared._", ""]

    L += ["## 4. Would betting it have made money? (walk-forward)", "",
          "Each line uses only the defense's record from EARLIER weeks (2025 carries into 2026), at least 5 prior games. "
          "Flat stakes at -110 (break-even 52.4%).", ""]
    for mk in MARKETS:
        for rk, lab in [(1, "WR1"), (2, "WR2")]:
            sub = d[d.market.eq(mk) & d["rank"].eq(rk)]
            r = walk_forward(sub)
            L += [f"**{mk}, {lab}**", "", "| Rule | Bets | Win % | ± 1 SE | ROI |", "|---|---|---|---|---|"]
            for _, x in r.iterrows():
                L.append(f"| {x.rule} | {x.bets} | {pct(x.win)} | {x.se_win:.1%} | {x.roi:+.1%} |")
            L.append("")

    L += ["**Robustness: WR2 at the 65% / 35% cut**, split by season and with the prior record restricted to the same season "
          "(defenses change between years).", "", "| Market | History | Season | Bets | Win % | ROI |", "|---|---|---|---|---|---|"]
    for mk in MARKETS:
        sub = d[d.market.eq(mk) & d["rank"].eq(2)]
        for ss in (False, True):
            for season in (2025, 2026):
                r = walk_forward(sub[sub.season.le(season)], cuts=(0.65,), same_season=ss)
                # keep only bets in the season being reported
                r2 = walk_forward(sub[sub.season.le(season - 1)], cuts=(0.65,), same_season=ss) if season > 2025 else None
                x = r.iloc[1]
                if r2 is not None:      # subtract the earlier season's bets
                    y = r2.iloc[1]
                    bets = x.bets - y.bets
                    win = (x.win * x.bets - y.win * y.bets) / bets if bets else np.nan
                else:
                    bets, win = x.bets, x.win
                roi = win * JUICE_WIN - (1 - win)
                L.append(f"| {mk} | {'same season only' if ss else 'carries over'} | {season} | {bets} | {pct(win)} | {roi:+.1%} |")
    L.append("")

    s = shift_test(d)
    L += ["## 5. Does taking away WR1 push the ball to WR2?", "",
          f"Rec yds, {s['games']} team-games with both a WR1 and WR2 line.", "",
          f"- WR2 goes over: {pct(s['p_wr2_over'])} overall",
          f"- when WR1 went **under**: {pct(s['p_wr2_over_given_wr1_under'])}",
          f"- when WR1 went **over**: {pct(s['p_wr2_over_given_wr1_over'])}",
          f"- correlation of WR1 over and WR2 over in the same game: {s['corr']:+.2f}", ""]

    # leaderboard
    t = tab[tab.market.eq("rec yds") & tab["rank"].eq(1)].sort_values("under_pct", ascending=False)
    t2 = tab[tab.market.eq("rec yds") & tab["rank"].eq(2)].set_index("opp")
    L += ["## 6. Defense records vs WR1 rec yds (all seasons)", "",
          "Shown for reference. Read section 2 and 3 before trusting any row: with ~20 games, a defense at 50% truly will land "
          "anywhere from about 28% to 72% one time in twenty.", "",
          "| Defense | WR1 under (rec yds) | WR1 avg miss vs line | WR2 under (rec yds) | Same DC 2025→26 |", "|---|---|---|---|---|"]
    same = coords.set_index("opp").same_dc
    for _, x in t.iterrows():
        w2 = t2.loc[x.opp] if x.opp in t2.index else None
        w2s = f"{int(w2.unders)}-{int(w2.n - w2.unders)} ({pct(w2.under_pct)})" if w2 is not None else "—"
        L.append(f"| {x.opp} | {int(x.unders)}-{int(x.n - x.unders)} ({pct(x.under_pct)}) | {x.avg_miss_pct:+.0%} | {w2s} | "
                 f"{'yes' if same.get(x.opp, False) else 'no'} |")
    L.append("")
    REPORT.write_text("\n".join(L), encoding="utf-8")      # arrows in the text: Windows' default codepage cannot write them
    print(REPORT)
    return d


if __name__ == "__main__":
    main()
