"""Step 2 (2026-12-03): does modelling the whole outcome (matchup_model/opp/outcome_dist.py) beat the bell curve, and does it improve the win
chances of the Recommended Bets?

Fixed before looking:
  standalone  leave-one-week-out log loss of P(under the line) on every graded 2026 line (line_history, weeks 1-12, the logged projection and
              line): the distribution vs the app's own normal-curve chance (p(hit)%) vs the book's no-vig chance
  gate        the 2026 calibration rows (DK closing lines, weeks 6-12): current win-chance model vs the same with the distribution's view
              (logit P_dist - logit P_market) in place of, or on top of, the agree / strong-under dummies; each held-out week's
              distribution re-fitted without that week. Ship only if the gain's 95% interval (games resampled) excludes 0.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S
from matchup_model.opp import outcome_dist as OD

pd.set_option("display.width", 220)


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_logit(X, y, iters=60):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1]), X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def main():
    lh = pd.read_csv(ROOT / "data" / "dfs" / "props" / "line_history.csv", low_memory=False)
    lh = lh[(lh.season == 2026) & lh.market.isin(OD.MARKETS) & lh["our proj"].notna() & lh.actual.notna() & lh.line.notna()].copy()
    lh["proj"] = lh["our proj"].astype(float)
    lh = lh[lh.actual != lh.line].copy()                                   # pushes out
    lh["under_win"] = (lh.actual < lh.line).astype(float)
    # the app's own chances (lean side) turned into P(under)
    lean_under = lh.lean.eq("UNDER")
    lh["p_app"] = np.where(lean_under, lh["p(hit)%"] / 100, 1 - lh["p(hit)%"] / 100)
    lh["p_book"] = np.where(lean_under, lh["book %"] / 100, 1 - lh["book %"] / 100)
    lh["p_dist"] = np.nan
    fits = {}
    for w in sorted(lh.week.unique()):
        tr, te = lh.week != w, lh.week == w
        fits[w] = OD.fit_all(lh[tr])
        for m, prm in fits[w].items():
            idx = te & (lh.market == m)
            lh.loc[idx, "p_dist"] = OD.p_under(prm, lh.loc[idx, "proj"], lh.loc[idx, "line"])
    ok = lh.p_dist.notna() & lh.p_app.notna() & lh.p_book.notna()
    L = lh[ok]
    y = L.under_win.to_numpy(float)
    print("standalone, every graded 2026 line (weeks 1-12), leave-one-week-out; log loss x1000 (lower = better):")
    for m, g in list(L.groupby("market")) + [("all three", L)]:
        yy = g.under_win.to_numpy(float)
        r = {k: 1000 * S._ll(yy, g[k].clip(.01, .99)).mean() for k in ("p_dist", "p_app", "p_book")}
        cal = {k: 100 * (g[k].mean() - yy.mean()) for k in ("p_dist", "p_app")}
        print(f"  {m:<11} n {len(g):>5}: distribution {r['p_dist']:.1f}  app normal curve {r['p_app']:.1f}  book {r['p_book']:.1f}   "
              f"mean P(under) minus actual: distribution {cal['p_dist']:+.1f} pts, app {cal['p_app']:+.1f} pts")
    d = S._boot(1000 * (S._ll(y, L.p_dist.clip(.01, .99)) - S._ll(y, L.p_app.clip(.01, .99))), L.event.to_numpy())
    print("  distribution minus app curve (x1000):", tuple(round(v, 2) for v in d))

    # the gate: the Recommended Bets calibration
    R = pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet")
    d0 = R[R.market.isin(S.CORE) & R.under_win.notna() & R.p_under_mkt.notna()].copy()
    x = S.attach_model(d0).reset_index(drop=True)
    yc = x.under_win.to_numpy(float)
    Xc = S.calib_design(x)
    base_cols = list(Xc.columns)
    pred = {k: np.zeros(len(x)) for k in ("current", "distribution instead of agree", "distribution on top")}
    for w in sorted(x.week.unique()):
        prm = fits[w]                                                       # fitted without week w
        pdist = np.full(len(x), np.nan)
        for m, p in prm.items():
            idx = (x.market == m).to_numpy()
            pdist[idx] = OD.p_under(p, x.loc[idx, "our proj"].astype(float), x.loc[idx, "point"])
        dev = logit(pdist) - Xc["x_mkt"].to_numpy()
        te = (x.week == w).to_numpy()
        designs = {"current": Xc.to_numpy(float),
                   "distribution instead of agree": np.column_stack([Xc[["x_mkt", "m_rec", "m_rush", "big_dog"]].to_numpy(float), dev]),
                   "distribution on top": np.column_stack([Xc.to_numpy(float), dev])}
        for k, M in designs.items():
            M = np.column_stack([np.ones(len(x)), M])
            b = fit_logit(M[~te], yc[~te])
            pred[k][te] = 1 / (1 + np.exp(-M[te] @ b))
    print("\ngate: Recommended Bets calibration rows (2026 weeks 6-12, DK closing lines), leave-one-week-out log loss x1000 vs current:")
    for k in ("distribution instead of agree", "distribution on top"):
        g = S._boot(1000 * (S._ll(yc, pred[k]) - S._ll(yc, pred["current"])), x.event_id.to_numpy())
        print(f"  {k:<32} {g[0]:+.2f} [{g[1]:+.2f}, {g[2]:+.2f}]")
    print("  current:", round(1000 * S._ll(yc, pred["current"]).mean(), 2))
    sel = S.in_rule(x).to_numpy()
    for k, p in pred.items():
        print(f"  {k:<32} rule bets: predicted {100 * p[sel].mean():.1f}% vs won {100 * yc[sel].mean():.1f}% (n {sel.sum()})")
    final = OD.fit_all(lh)
    for m, p in final.items():
        print("final fit", m, np.round(p["theta"], 3), "n", p["n"])


if __name__ == "__main__":
    main()
