"""Bet timing: Wednesday prices or closing prices for the Recommended Bets rule's UNDERs? Runs the test pre-registered in
bet_timing_prereg.md on 2026 weeks 6-12 and writes bet_timing_report.md.

    python -m matchup_model.research.bet_timing            # builds the Wednesday rows once (cached), then the tests and the report

Inputs: the best-bets study's closing rows (data/dfs/.cache/best_bets_study_rows.parquet) and the Wednesday 20:00 UTC lines bought with
`python -m dfs.historical_lines 2026 6 12 --wednesday` (raw payloads in data/dfs/.cache/historical_raw_wednesday/). No credits."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dfs import historical_lines as H
from dfs.config import DATA, ROOT
from matchup_model.opp import best_bets_study as S

WED_ROWS = DATA / ".cache" / "bet_timing_wed_rows.parquet"
REPORT = ROOT / "matchup_model" / "research" / "bet_timing_report.md"
SEED, NBOOT = 20261210, 2000
KEY = ["week", "nk", "market"]


def wednesday_rows(rebuild: bool = False) -> pd.DataFrame:
    """The study's row builder run on the Wednesday payloads instead of the closing ones (same context features, same outcomes)."""
    if WED_ROWS.exists() and not rebuild:
        return pd.read_parquet(WED_ROWS)
    old = S.RAW
    try:
        S.RAW = H.WED_RAW_DIR
        rows = S.build_rows(2026)
    finally:
        S.RAW = old
    rows.to_parquet(WED_ROWS)
    return rows


def ret(actual: float, point: float, price: float) -> float:
    """Return of 1 unit on the UNDER: the stake back on a push."""
    if actual == point:
        return 1.0
    return S.dec(price) if actual < point else 0.0


def boot_mean(vals: np.ndarray, games: np.ndarray, rng) -> tuple[float, float]:
    ug = np.unique(games)
    idx = {g: np.where(games == g)[0] for g in ug}
    out = []
    for _ in range(NBOOT):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])
        out.append(vals[ii].mean())
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_diff_unpaired(a: pd.DataFrame, b: pd.DataFrame, rng) -> tuple[float, float]:
    """ROI(a) - ROI(b), resampling games (the same game draw for both sets)."""
    ug = np.unique(np.concatenate([a["event_id"].unique(), b["event_id"].unique()]))
    ga = {g: v for g, v in a.groupby("event_id")["r"]}
    gb = {g: v for g, v in b.groupby("event_id")["r"]}
    out = []
    for _ in range(NBOOT):
        pick = rng.choice(ug, size=len(ug), replace=True)
        ra = np.concatenate([ga[g].to_numpy() for g in pick if g in ga] or [np.array([np.nan])])
        rb = np.concatenate([gb[g].to_numpy() for g in pick if g in gb] or [np.array([np.nan])])
        out.append(np.nanmean(ra) - np.nanmean(rb))
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def no_vig_under(over_price, under_price) -> float:
    io, iu = S.imp(over_price), S.imp(under_price)
    return iu / (io + iu)


def run() -> dict:
    rng = np.random.default_rng(SEED)
    close = pd.read_parquet(S.ROWS_CACHE)
    close = close[(close["season"] == 2026) & close["market"].isin(S.CORE) & close["under_win"].notna() & close["p_under_mkt"].notna()].copy()
    wed = wednesday_rows()
    wed = wed[wed["market"].isin(S.CORE) & wed["p_under_mkt"].notna() & wed["under_price"].notna()].copy()
    res: dict = {"wed_lines": int(len(wed)), "wed_dk_lines": int((wed["book"] == "draftkings").sum()),
                 "close_lines": int(len(close)), "weeks": sorted(int(w) for w in close["week"].unique())}

    # ---------------- primary: the closing rule bets, settled at Wednesday's DK line + price vs the closing one
    xc = S.attach_model(close)
    sel = xc[S.in_rule(xc)].copy()
    res["rule_bets"] = int(len(sel))
    w_dk = wed[wed["book"] == "draftkings"].drop_duplicates(KEY)[KEY + ["point", "over_price", "under_price", "fd_point", "fd_under_price"]]
    m = sel[sel["book"] == "draftkings"].merge(w_dk, on=KEY, how="left", suffixes=("", "_w"))
    res["rule_bets_dk_close"] = int(len(m))
    m = m[m["point_w"].notna() & m["actual"].notna()].copy()
    res["listed_wed"] = int(len(m))
    m["r_close"] = [ret(a, p, u) for a, p, u in zip(m["actual"], m["point"], m["under_price"])]
    m["r_wed"] = [ret(a, p, u) for a, p, u in zip(m["actual"], m["point_w"], m["under_price_w"])]
    diff = (m["r_wed"] - m["r_close"]).to_numpy()
    lo, hi = boot_mean(diff, m["event_id"].to_numpy(), rng)
    res["primary"] = {"n": int(len(m)), "roi_wed": 100 * (m["r_wed"].mean() - 1), "roi_close": 100 * (m["r_close"].mean() - 1),
                      "diff": 100 * diff.mean(), "lo": 100 * lo, "hi": 100 * hi,
                      "verdict": "Wednesday prices better" if lo > 0 else "closing prices better" if hi < 0 else "no detectable difference"}
    mv = np.sign(m["point"] - m["point_w"])                # + = the line went UP by the close (better for an UNDER bet at the close)
    res["moves"] = {"down": float((mv < 0).mean()), "same": float((mv == 0).mean()), "up": float((mv > 0).mean())}
    same = m[m["point"] == m["point_w"]]
    pw = [no_vig_under(o, u) for o, u in zip(same["over_price_w"], same["under_price_w"])]
    res["same_line_shift"] = {"n": int(len(same)), "p_wed": 100 * float(np.mean(pw)), "p_close": 100 * float(same["p_under_mkt"].mean())}
    res["by_week"] = {int(w): 100 * float((g["r_wed"] - g["r_close"]).mean()) for w, g in m.groupby("week")}
    res["by_market"] = {k: {"n": int(len(g)), "diff": 100 * float((g["r_wed"] - g["r_close"]).mean())} for k, g in m.groupby("market")}
    # robustness (descriptive): the price-part rule with no projection, a bigger set of the same kind of bet
    pp = close[S.in_rule(close, need_model=False) & (close["book"] == "draftkings")].merge(w_dk, on=KEY, how="left", suffixes=("", "_w"))
    pp = pp[pp["point_w"].notna() & pp["actual"].notna()].copy()
    pp_d = np.array([ret(a, pw_, uw) - ret(a, p, u) for a, p, u, pw_, uw in zip(pp["actual"], pp["point"], pp["under_price"], pp["point_w"], pp["under_price_w"])])
    lo2, hi2 = boot_mean(pp_d, pp["event_id"].to_numpy(), rng)
    res["price_part_paired"] = {"n": int(len(pp)), "diff": 100 * pp_d.mean(), "lo": 100 * lo2, "hi": 100 * hi2}

    # ---------------- bias checks (added after the primary ran; descriptive). The primary picks bets on CLOSING prices, which favours the close:
    # (a) every DK UNDER listed at both times, no selection at all; (b) the bets the rule picks on WEDNESDAY, at both prices (favours Wednesday).
    allm = close[close["book"] == "draftkings"].merge(w_dk, on=KEY, how="inner", suffixes=("", "_w"))
    allm = allm[allm["actual"].notna()]
    ad = np.array([ret(a, pw_, uw) - ret(a, pc, uc) for a, pc, uc, pw_, uw in zip(allm["actual"], allm["point"], allm["under_price"], allm["point_w"], allm["under_price_w"])])
    lo5, hi5 = boot_mean(ad, allm["event_id"].to_numpy(), rng)
    res["all_lines_paired"] = {"n": int(len(allm)), "diff": 100 * ad.mean(), "lo": 100 * lo5, "hi": 100 * hi5,
                               "up": float((allm["point"] > allm["point_w"]).mean()), "down": float((allm["point"] < allm["point_w"]).mean())}
    xw0 = S.attach_model(wed[wed["book"] == "draftkings"])
    ws = xw0[S.in_rule(xw0, vac_limit=False) & xw0["actual"].notna()]
    cdk = close[close["book"] == "draftkings"][KEY + ["point", "under_price"]].rename(columns={"point": "point_c", "under_price": "under_price_c"})
    ws = ws.merge(cdk, on=KEY, how="inner")
    wd = np.array([ret(a, pw_, uw) - ret(a, pc, uc) for a, pw_, uw, pc, uc in zip(ws["actual"], ws["point"], ws["under_price"], ws["point_c"], ws["under_price_c"])])
    lo6, hi6 = boot_mean(wd, ws["event_id"].to_numpy(), rng)
    res["wed_selected_paired"] = {"n": int(len(ws)), "diff": 100 * wd.mean(), "lo": 100 * lo6, "hi": 100 * hi6}

    # ---------------- secondary: what a Wednesday bettor would pick (no teammates-out limit on either side), DK only
    xw = S.attach_model(wed[wed["book"] == "draftkings"])
    xw = xw[xw["actual"].notna()].copy()
    sw = xw[S.in_rule(xw, vac_limit=False)].copy()
    sw["r"] = [ret(a, p, u) for a, p, u in zip(sw["actual"], sw["point"], sw["under_price"])]
    sc = xc[S.in_rule(xc, vac_limit=False) & (xc["book"] == "draftkings")].copy()
    sc["r"] = [ret(a, p, u) for a, p, u in zip(sc["actual"], sc["point"], sc["under_price"])]
    lo3, hi3 = boot_diff_unpaired(sw, sc, rng)
    res["secondary"] = {"n_wed": int(len(sw)), "roi_wed": 100 * (sw["r"].mean() - 1), "n_close": int(len(sc)), "roi_close": 100 * (sc["r"].mean() - 1),
                        "diff": 100 * (sw["r"].mean() - sc["r"].mean()), "lo": 100 * lo3, "hi": 100 * hi3,
                        "overlap": int(len(sw.merge(sc[KEY], on=KEY)))}

    # ---------------- descriptive: FanDuel shopping at Wednesday, on the primary set
    def shop(row):
        same_pt = row["fd_point_w"] == row["point_w"]
        better = pd.notna(row["fd_under_price_w"]) and S.dec(row["fd_under_price_w"]) > S.dec(row["under_price_w"])
        higher_ok = (pd.notna(row["fd_point_w"]) and row["fd_point_w"] > row["point_w"] and pd.notna(row["fd_under_price_w"])
                     and -149 <= row["fd_under_price_w"] <= -105)
        if (same_pt and better) or higher_ok:
            return ret(row["actual"], row["fd_point_w"], row["fd_under_price_w"])
        return row["r_wed"]
    has_fd = m[m["fd_point_w"].notna()].copy()
    if len(has_fd):
        has_fd["r_shop"] = has_fd.apply(shop, axis=1)
        sd = (has_fd["r_shop"] - has_fd["r_wed"]).to_numpy()
        lo4, hi4 = boot_mean(sd, has_fd["event_id"].to_numpy(), rng)
        res["shop_wed"] = {"n": int(len(has_fd)), "gain": 100 * sd.mean(), "lo": 100 * lo4, "hi": 100 * hi4,
                           "used": float((has_fd["r_shop"] != has_fd["r_wed"]).mean())}
    REPORT.write_text(report(res), encoding="utf-8")
    return res


def report(r: dict) -> str:
    p, s = r["primary"], r["secondary"]
    L = ["# Bet timing: Wednesday prices or closing prices? (2026 weeks 6-12)", "",
         "<!-- verdict -->", "", "<!-- /verdict -->", "",
         "Pre-registered in `bet_timing_prereg.md` (committed 8fa5bd8 before the Wednesday lines were bought). "
         "Script `matchup_model/research/bet_timing.py`; Wednesday lines `data/dfs/props/historical_lines_2026_wednesday.csv` (Wednesday 20:00 UTC).", "",
         "## Primary test: the same bets at Wednesday's price vs the closing price", "",
         f"- Rule bets at the close: {r['rule_bets']} ({r['rule_bets_dk_close']} priced at DraftKings); DraftKings listed {r['listed_wed']} of those on Wednesday "
         f"({100 * r['listed_wed'] / max(r['rule_bets_dk_close'], 1):.0f}%).",
         f"- ROI on those {p['n']}: at Wednesday's line and price {p['roi_wed']:+.1f}%, at the closing line and price {p['roi_close']:+.1f}%.",
         f"- **Paired difference (Wednesday minus close): {p['diff']:+.2f} points of return per bet [{p['lo']:+.2f}, {p['hi']:+.2f}] -> {p['verdict']}.**",
         f"- Line between Wednesday and the close: went down {100 * r['moves']['down']:.0f}%, unchanged {100 * r['moves']['same']:.0f}%, went up {100 * r['moves']['up']:.0f}%.",
         f"- Where the line did not move ({r['same_line_shift']['n']}): no-vig under chance {r['same_line_shift']['p_wed']:.1f}% on Wednesday vs {r['same_line_shift']['p_close']:.1f}% at the close.",
         "- By week (points per bet): " + ", ".join(f"wk{w} {v:+.1f}" for w, v in r["by_week"].items()),
         "- By market: " + ", ".join(f"{k} {v['diff']:+.1f} (n={v['n']})" for k, v in r["by_market"].items()),
         f"- Robustness (descriptive), the price-part rule without the projection: {r['price_part_paired']['diff']:+.2f} [{r['price_part_paired']['lo']:+.2f}, "
         f"{r['price_part_paired']['hi']:+.2f}] over {r['price_part_paired']['n']} bets.", "",
         "## Bias checks (added after the primary ran; descriptive)", "",
         "The primary picks its bets on closing prices, and a line that rose by the close is more likely to be picked, which tilts it toward the close. "
         "Two checks without that tilt:", "",
         f"- Every DraftKings UNDER listed at both times, no selection ({r['all_lines_paired']['n']:,} lines): Wednesday minus close "
         f"{r['all_lines_paired']['diff']:+.2f} points per bet [{r['all_lines_paired']['lo']:+.2f}, {r['all_lines_paired']['hi']:+.2f}]; the line went up by the close "
         f"{100 * r['all_lines_paired']['up']:.0f}% of the time, down {100 * r['all_lines_paired']['down']:.0f}%.",
         f"- The bets the rule picks on Wednesday prices, settled at both prices ({r['wed_selected_paired']['n']} bets; this one tilts toward Wednesday): "
         f"{r['wed_selected_paired']['diff']:+.2f} [{r['wed_selected_paired']['lo']:+.2f}, {r['wed_selected_paired']['hi']:+.2f}].", "",
         "## Secondary (descriptive): what a Wednesday bettor would have picked", "",
         f"- The rule on Wednesday's DraftKings prices (no teammates-out limit): {s['n_wed']} bets, ROI {s['roi_wed']:+.1f}%.",
         f"- The same rule at closing prices: {s['n_close']} bets, ROI {s['roi_close']:+.1f}%; {s['overlap']} bets are in both.",
         f"- Difference {s['diff']:+.1f} points [{s['lo']:+.1f}, {s['hi']:+.1f}] (different bets: does not decide alone).", ""]
    if "shop_wed" in r:
        sh = r["shop_wed"]
        L += ["## FanDuel shopping on Wednesday (descriptive)", "",
              f"- On {sh['n']} of the primary bets with a FanDuel line on Wednesday: FanDuel used on {100 * sh['used']:.0f}%, gain {sh['gain']:+.2f} points per bet "
              f"[{sh['lo']:+.2f}, {sh['hi']:+.2f}].", ""]
    L += ["## Notes", "",
          "- Lines: Wednesday 20:00 UTC (3-4 PM ET) historical snapshot vs 5 minutes before each kickoff. Thursday games are included (Wednesday is before them).",
          "- Outcomes: nflverse box scores; played without a stat = 0 (snap counts), did not play = void (removed).",
          f"- {r['wed_lines']:,} Wednesday lines in the three markets ({r['wed_dk_lines']:,} at DraftKings) vs {r['close_lines']:,} closing lines in the study.",
          ""]
    return "\n".join(L)


if __name__ == "__main__":
    import json
    out = run()
    print(json.dumps(out, indent=1, default=float))
