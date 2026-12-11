"""How to take the Recommended Bets rule's picks: singles vs cross-game parlays, flat vs Kelly stakes, the top picks vs all of them, bonus bets,
and DraftKings vs the better of DraftKings / FanDuel. Writes how_to_bet_report.md. No credits: the best-bets study's row cache (DK + FD closing
lines, 2025 weeks 5-18 and 2026 weeks 6-12).

    python -m matchup_model.research.how_to_bet

First run 2026-12-08 (the user asked 'what is the most profitable way of taking model bets'); the screen's 'How to bet these' box cites it."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dfs.config import ROOT
from matchup_model.opp import best_bets_study as S

REPORT = ROOT / "matchup_model" / "research" / "how_to_bet_report.md"


def load():
    rows = pd.read_parquet(S.ROWS_CACHE)
    d = rows[rows["market"].isin(S.CORE) & rows["under_win"].notna() & rows["p_under_mkt"].notna()].copy()
    d["dec"] = d["under_price"].map(S.dec)
    d["ret"] = np.where(d["under_win"] == 1, d["dec"], 0.0)
    x = S.attach_model(d)
    _, pred = S.fit_calibration(x)
    x["p_cal"] = pred
    x["dec"] = x["under_price"].map(S.dec)
    x["ret"] = np.where(x["under_win"] == 1, x["dec"], 0.0)
    return d, x


def parlay_week(g: pd.DataFrame, k: int) -> tuple[float, float, float]:
    """Exact mean return and hit rate of a k-leg parlay drawn uniformly from all one-leg-per-game combinations of a week's bets: the t^k
    coefficient of prod over games of (1 + sum t), over the same with counts."""
    by = g.groupby("event_id")

    def esym(v):
        c = np.zeros(k + 1)
        c[0] = 1.0
        for a in v:
            c[1:] = c[1:] + a * c[:-1]
        return c[k]
    n = esym(by.size().to_numpy().astype(float))
    if n == 0:
        return np.nan, np.nan, 0.0
    return esym(by["ret"].sum().to_numpy()) / n, esym(by["under_win"].sum().to_numpy()) / n, n


def week_boot(vals: np.ndarray, rng, reps: int = 4000) -> tuple[float, float]:
    b = rng.choice(vals, size=(reps, len(vals)), replace=True).mean(axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def roi(g, w=None) -> float:
    w = np.ones(len(g)) if w is None else np.asarray(w, float)
    return 100 * float((w * (g["ret"] - 1)).sum() / w.sum())


def settle(actual, point, price) -> float:
    if actual == point:
        return 1.0
    return S.dec(price) if actual < point else 0.0


def run() -> dict:
    rng = np.random.default_rng(20261208)
    d, x = load()
    sets = {"2025 price-part rule": d[(d["season"] == 2025) & S.in_rule(d, need_model=False)],
            "2026 price-part rule": d[(d["season"] == 2026) & S.in_rule(d, need_model=False)],
            "2026 full rule (in-sample)": x[S.in_rule(x)]}
    res: dict = {"parlays": {}, "seasons": {}, "bonus": {}, "shop": {}}
    for name, r in sets.items():
        out = {}
        for k in (1, 2, 3, 5, 7):
            rets, hits = [], []
            for _, g in r.groupby("week"):
                m, h, n = parlay_week(g, k)
                if n:
                    rets.append(m - 1)
                    hits.append(h)
            rets = np.array(rets)
            lo, hi = week_boot(rets, rng)
            out[k] = {"roi": 100 * rets.mean(), "lo": 100 * lo, "hi": 100 * hi, "hit": 100 * float(np.mean(hits))}
        res["parlays"][name] = {"n": int(len(r)), "weeks": int(r["week"].nunique()), "k": out}

    # which bets / how much (2026 full rule, leave-one-week-out calibrated chance)
    r = x[S.in_rule(x)].copy()
    r["edge"] = r["p_cal"] * r["dec"] - 1
    r["kelly"] = (r["edge"] / (r["dec"] - 1)).clip(lower=0)
    top_p = r.groupby("week", group_keys=False)[r.columns.tolist()].apply(lambda g: g.nlargest(8, "p_cal"))
    top_e = r.groupby("week", group_keys=False)[r.columns.tolist()].apply(lambda g: g.nlargest(8, "edge"))
    res["staking"] = {"corr_p_win": float(np.corrcoef(r["p_cal"], r["under_win"])[0, 1]), "corr_edge_profit": float(np.corrcoef(r["edge"], r["ret"] - 1)[0, 1]),
                      "flat": roi(r), "kelly": roi(r, r["kelly"]), "top8_p": roi(top_p), "top8_edge": roi(top_e)}

    # 17-week seasons at 10 units a week, real weeks resampled, bets drawn at random inside each week (one leg per game in a parlay)
    plans = [(1, 10, 1.0), (2, 5, 2.0), (3, 2, 5.0), (7, 1, 10.0)]
    for name in ("2025 price-part rule", "2026 full rule (in-sample)"):
        r = sets[name]
        weeks = {w: (g["event_id"].to_numpy(), g["ret"].to_numpy(), g["under_win"].to_numpy(), g["dec"].to_numpy()) for w, g in r.groupby("week")}
        wl = list(weeks)

        def ticket(w, k):
            ev, ret, win, dec = weeks[w]
            games = rng.permutation(np.unique(ev))[:k]
            idx = [rng.choice(np.where(ev == g)[0]) for g in games]
            return float(np.prod(ret[idx])), float(np.prod(win[idx])), float(np.prod(dec[idx]))
        sims = {}
        for k, n, stake in plans:
            prof = np.array([sum(stake * (ticket(w, k)[0] - 1) for w in rng.choice(wl, size=17, replace=True) for _ in range(n)) for _ in range(2000)])
            sims[f"{n} x {k}-leg at {stake:g}u"] = {"mean": float(prof.mean()), "median": float(np.median(prof)), "ahead": 100 * float((prof > 0).mean()),
                                                     "p10": float(np.percentile(prof, 10))}
        res["seasons"][name] = sims
        res["bonus"][name] = {k: float(np.mean([(lambda t: t[1] * (t[2] - 1))(ticket(rng.choice(wl), k)) for _ in range(20000)])) for k in (1, 2, 3, 4, 5, 6, 7, 8)}

    # DraftKings vs the better of DraftKings / FanDuel (dfs.best_bets.bet_at's rule)
    for name, rr in sets.items():
        b = rr[(rr["book"] == "draftkings") & rr["fd_point"].notna() & rr["fd_under_price"].notna() & rr["actual"].notna()].copy()
        dk = np.array([settle(a, p, u) for a, p, u in zip(b["actual"], b["point"], b["under_price"])])
        take = ((b["fd_point"] == b["point"]) & (b["fd_under_price"].map(S.dec) > b["under_price"].map(S.dec))) | \
               ((b["fd_point"] > b["point"]) & b["fd_under_price"].between(S.RULE["price_lo"], S.RULE["price_hi"]))
        sh = np.array([settle(a, fp, fu) if t else v for a, fp, fu, t, v in zip(b["actual"], b["fd_point"], b["fd_under_price"], take, dk)])
        diff = sh - dk
        gm = b["event_id"].to_numpy()
        ug = np.unique(gm)
        idx = {g: np.where(gm == g)[0] for g in ug}
        boots = [diff[np.concatenate([idx[g] for g in rng.choice(ug, size=len(ug), replace=True)])].mean() for _ in range(2000)]
        res["shop"][name] = {"n": int(len(b)), "same": 100 * float((b["fd_point"] == b["point"]).mean()), "higher": 100 * float((b["fd_point"] > b["point"]).mean()),
                             "used": 100 * float(take.mean()), "dk": 100 * (dk.mean() - 1), "shop": 100 * (sh.mean() - 1), "gain": 100 * diff.mean(),
                             "lo": 100 * float(np.percentile(boots, 2.5)), "hi": 100 * float(np.percentile(boots, 97.5))}
    REPORT.write_text(report(res), encoding="utf-8")
    return res


def report(r: dict) -> str:
    st = r["staking"]
    L = ["# How to take the Recommended Bets", "",
         "Source: DraftKings and FanDuel closing lines, 2025 weeks 5-18 and 2026 weeks 6-12; script `matchup_model/research/how_to_bet.py`.",
         "The 2025 rows use the rule's price part, because 2025 has no logged projection; this is the edge that held in both seasons, about +5% a single.",
         "The 2026 full rule (+14%) is in-sample: its projection filter was chosen on 2026.",
         "Timing is in `bet_timing_report.md`.", "",
         "## Verdict", "",
         "1. **Real money: singles, the same stake on each.**",
         f"   - Within the rule, the calibrated chance does not separate winners: corr(chance, win) {st['corr_p_win']:+.3f}, corr(edge, profit) {st['corr_edge_profit']:+.3f}.",
         f"   - Flat stakes returned {st['flat']:+.1f}%; Kelly-weighted {st['kelly']:+.1f}%; the top 8 a week by chance {st['top8_p']:+.1f}%; by edge {st['top8_edge']:+.1f}% (noisy).",
         "2. **Parlays multiply the per-leg edge, and its uncertainty.**",
         "   - The average rises with legs, but a weekly long ticket loses in most seasons.",
         "   - With no edge, a 7-leg loses about 25% per ticket, against 4% for a single.",
         "3. **Bonus bets: long parlays.** The stake is not returned, so conversion rises with the legs.",
         "4. **Shop FanDuel.** Take FanDuel when it has the same number at a better price, or a higher number at a price inside the rule's window.", "",
         "## Singles vs parlays (every one-leg-per-game combination of each week; weeks weighted equally; interval resamples weeks)", ""]
    for name, v in r["parlays"].items():
        L.append(f"**{name}** ({v['n']} bets, {v['weeks']} weeks): " + "; ".join(
            f"{k}-leg {o['roi']:+.1f}% [{o['lo']:+.1f}, {o['hi']:+.1f}], hits {o['hit']:.1f}%" for k, o in v["k"].items()))
        L.append("")
    L += ["## A season of each (17 weeks at 10 units a week, real weeks resampled)", ""]
    for name, sims in r["seasons"].items():
        L += [f"**{name}**", "", "| Each week | Average | Median | Seasons ahead | Worst 10% |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['mean']:+.0f}u | {v['median']:+.0f}u | {v['ahead']:.0f}% | {v['p10']:+.0f}u |" for k, v in sims.items()]
        L.append("")
    L += ["## Bonus bets: cash per bonus unit (the stake is not returned)", ""]
    for name, v in r["bonus"].items():
        L.append(f"- {name}: " + ", ".join(f"{k}-leg {x:.2f}" for k, x in v.items()))
    L += ["- With no edge at all, legs at -120 and a fair 52.2%: 1-leg 0.43, 4-5 legs about 0.76 (the best), 7-leg 0.72.", "",
          "## DraftKings vs the better of DraftKings / FanDuel (`dfs.best_bets.bet_at`)", ""]
    for name, v in r["shop"].items():
        L.append(f"- {name}: {v['n']} bets with both books. FanDuel had the same number {v['same']:.0f}% and a higher number {v['higher']:.0f}%, "
                 f"and was used on {v['used']:.0f}%. ROI {v['dk']:+.1f}% -> {v['shop']:+.1f}%; gain {v['gain']:+.2f} points per bet [{v['lo']:+.2f}, {v['hi']:+.2f}].")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=float)[:3000])
