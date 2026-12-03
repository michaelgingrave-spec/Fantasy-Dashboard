"""Step 1 (2026-12-03): does a consensus of other sportsbooks know something DraftKings' own price does not?

Kaunitz, Zhong & Kreiner (2017, arXiv:1710.02824) bet when one book's price beats the many-book consensus. The user bets only DraftKings, so
the question is whether DraftKings' closing price is off the other books' in a way that predicts the result.

Data: closing lines (5 min before kickoff) from ten books for 2026 weeks 6-12 (`python -m dfs.historical_lines 2026 6 12 --multibook`,
3,000 credits; Caesars returned nothing), joined to the audit's graded rows (results, the rule's price part).
Each book's main line = its most balanced pair; its no-vig P(under) is moved to DraftKings' number with a normal step of the market's outcome
SD (dfs.props._sigma); the consensus = the average log-odds of the other books (DraftKings left out), Pinnacle also on its own.

Fixed before looking:
  gate    leave-one-week-out log loss on ALL DK props: DK's price alone vs + (consensus - DK) vs + (Pinnacle - DK); 95% interval by resampling
          games; ship into the win chances only if the gain's interval excludes 0
  bets    the rule's price-window UNDERs split by whether the consensus says the UNDER is likelier than DK's price does; and a Kaunitz-style
          check: any DK side whose expected value at the consensus chance is +2% or better
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import math
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from dfs.props import _sigma
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 220)
NORM = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))


def probit(p):
    from statistics import NormalDist
    return np.array([NormalDist().inv_cdf(min(max(float(x), 1e-6), 1 - 1e-6)) for x in np.atleast_1d(p)])


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def consensus_rows() -> pd.DataFrame:
    h = pd.read_csv(ROOT / "data" / "dfs" / "props" / "historical_lines_2026_multibook.csv")
    h = h[h.market.isin(S.CORE) & h.over_price.notna() & h.under_price.notna()].copy()
    h["bal"] = (h.over_price.map(S.imp) - h.under_price.map(S.imp)).abs()
    h = h.sort_values("bal").drop_duplicates(["week", "event_id", "player", "market", "book"], keep="first")      # each book's main line
    h["p_u"] = h.under_price.map(S.imp) / (h.under_price.map(S.imp) + h.over_price.map(S.imp))
    dk = h[h.book == "draftkings"][["week", "event_id", "player", "market", "point", "over_price", "under_price", "p_u"]]
    dk = dk.rename(columns={"point": "dk_point", "over_price": "dk_over", "under_price": "dk_under", "p_u": "p_dk"})
    oth = h[h.book != "draftkings"].merge(dk[["week", "event_id", "player", "market", "dk_point"]], on=["week", "event_id", "player", "market"])
    oth["sig"] = [_sigma(S.MARKET_COMP[m], p) for m, p in zip(oth.market, oth.dk_point)]
    oth["p_at_dk"] = NORM(probit(oth.p_u) + (oth.dk_point - oth.point) / oth.sig)                   # moved to DraftKings' number
    oth["lo"] = logit(oth.p_at_dk)
    agg = oth.groupby(["week", "event_id", "player", "market"]).agg(n_books=("book", "size"), lo_cons=("lo", "mean"),
                                                                     cons_point=("point", "median")).reset_index()
    pin = oth[oth.book == "pinnacle"][["week", "event_id", "player", "market", "lo", "point"]].rename(columns={"lo": "lo_pin", "point": "pin_point"})
    out = dk.merge(agg, on=["week", "event_id", "player", "market"], how="left").merge(pin, on=["week", "event_id", "player", "market"], how="left")
    out["p_cons"] = 1 / (1 + np.exp(-out.lo_cons))
    out["p_pin"] = 1 / (1 + np.exp(-out.lo_pin))
    return out


def lowo(d: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Leave-one-week-out predicted P(under) from a logistic fit on the other weeks."""
    pred = np.full(len(d), np.nan)
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy(float) for c in cols])
    y = d.under_win.to_numpy(float)
    wk = d.week.to_numpy()
    for w in np.unique(wk):
        tr = wk != w
        b = np.zeros(X.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-X[tr] @ b))
            H = X[tr].T @ (X[tr] * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
            step = np.linalg.solve(H, X[tr].T @ (y[tr] - p))
            b += step
            if np.abs(step).max() < 1e-10:
                break
        pred[~tr] = 1 / (1 + np.exp(-X[~tr] @ b))
    return pred


def main():
    C = consensus_rows()
    R = pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet")
    R = R[(R.season == 2026) & R.market.isin(S.CORE) & R.under_win.notna() & R.p_under_mkt.notna()].copy()
    D = R.merge(C, on=["week", "event_id", "player", "market"], how="inner")
    D = D[(D.dk_point == D.point)].copy()                     # the same DraftKings number the result was graded on
    print("DK props with a result:", len(R), " joined to the ten-book closing data:", len(D), " with 1+ other book:", int(D.n_books.notna().sum()),
          " with Pinnacle:", int(D.lo_pin.notna().sum()))
    print("other books per prop:", D.n_books.describe()[["mean", "50%", "min", "max"]].round(1).to_dict())
    print("DK's number differs from the other books' median:", round(100 * (D.cons_point != D.dk_point).mean(), 1), "% of props")
    D = D[D.n_books.notna()].copy()
    D["x_dk"] = logit(D.p_dk)
    D["dev_cons"] = D.lo_cons - D.x_dk
    D["dev_pin"] = (D.lo_pin - D.x_dk).fillna(0.0)
    D["has_pin"] = D.lo_pin.notna().astype(float)
    D["m_rec"] = (D.market == "receptions").astype(float)
    D["m_rush"] = (D.market == "rush yds").astype(float)
    print("consensus minus DK (log-odds): mean", round(D.dev_cons.mean(), 3), " sd", round(D.dev_cons.std(), 3),
          " |P difference| mean", round(100 * (D.p_cons - D.p_dk).abs().mean(), 2), "pts")

    y = D.under_win.to_numpy(float)
    games = D.event_id.to_numpy()
    base = lowo(D, ["x_dk", "m_rec", "m_rush"])
    rows = []
    for name, cols in [("+ consensus of the other books", ["x_dk", "m_rec", "m_rush", "dev_cons"]),
                       ("+ Pinnacle", ["x_dk", "m_rec", "m_rush", "dev_pin", "has_pin"]),
                       ("+ both", ["x_dk", "m_rec", "m_rush", "dev_cons", "dev_pin", "has_pin"]),
                       ("consensus instead of DK", ["m_rec", "m_rush", "lo_cons"])]:
        pr = lowo(D, cols)
        diff = 1000 * (S._ll(y, pr) - S._ll(y, base))
        m, lo, hi = S._boot(diff, games)
        rows.append(dict(model=name, ll_change_x1000=m, lo=lo, hi=hi))
    print("\nleave-one-week-out log loss x1000 vs DK's price alone (negative = better), all DK props:")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
    print("DK alone:", round(1000 * S._ll(y, base).mean(), 2), " raw DK no-vig:", round(1000 * S._ll(y, D.p_dk.clip(.01, .99)).mean(), 2))

    # bets: the rule's price-window UNDERs, split by what the other books say
    D["dec_u"] = D.dk_under.map(S.dec)
    D["dec_o"] = D.dk_over.map(S.dec)
    rule = S.in_rule(D.rename(columns={}), need_model=False)
    W = D[rule].copy()
    W["cons_likes_under"] = W.p_cons > W.p_dk
    print("\nrule price-window UNDERs split by the consensus (DK's no-vig vs the other books' at DK's number):")
    for k, g in W.groupby("cons_likes_under"):
        s = S.summ(g)
        print(f"  consensus {'likes the UNDER more than DK' if k else 'likes it less or the same'}: {s['win']:.1f}% of {s['n']} "
              f"[{s['lo']:.1f}, {s['hi']:.1f}], {s['roi']:+.1f}% at DK; mean gap {100 * (g.p_cons - g.p_dk).mean():+.2f} pts")
    for thr in (0.02, 0.04):
        sel = W[W.p_cons * W.dec_u - 1 >= thr]
        s = S.summ(sel)
        print(f"  rule UNDERs worth {100 * thr:.0f}%+ at the consensus chance: {s['win']:.1f}% of {s['n']}, {s['roi']:+.1f}% at DK" if s["n"] else "  none")

    print("\nKaunitz-style, every DK prop, either side, bet when the consensus chance makes it worth +2% or more at DK's price:")
    for side in ("under", "over"):
        if side == "under":
            ev = D.p_cons * D.dec_u - 1
            win, dec = D.under_win, D.dec_u
        else:
            ev = (1 - D.p_cons) * D.dec_o - 1
            win, dec = 1 - D.under_win, D.dec_o
        for thr in (0.02, 0.05):
            m = ev >= thr
            if m.sum():
                roi = (win[m] * dec[m]).mean() - 1
                r = (win[m] * dec[m] - 1).to_numpy()
                mm, lo, hi = S._boot(100 * r, games[m.to_numpy()])
                print(f"  {side.upper():<5} EV >= {100 * thr:.0f}%: {int(m.sum()):>4} bets, win {100 * win[m].mean():.1f}%, ROI {100 * roi:+.1f}% [{lo:+.1f}, {hi:+.1f}]")
    D.to_parquet(ROOT / "data" / "dfs" / ".cache" / "ds_research" / "consensus_rows_2026.parquet")


if __name__ == "__main__":
    main()
