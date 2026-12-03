"""Step 3 (2026-12-03): partial pooling of the win chances by position x market (Efron & Morris 1975; Gelman & Hill 2007).

The calibration gives every rushing-yards UNDER the same treatment, so a big-underdog QB rushing UNDER gets ~62% while those went 58.5% (2025)
and 56.4% (2026). Separate fits per group overfit (segment_test.py). Partial pooling gives each position x market cell its own intercept,
shrunk toward zero by a ridge penalty (the same as a random effect with a Gaussian prior), so a cell moves away from the pooled fit only as far
as its data supports.

Fixed before looking:
  stage 1  cell effects on ALL graded DK lines of both seasons, after the price (logit no-vig), market, big-underdog and season terms; the
           penalty chosen by leave-one-week-out log loss over both seasons
  checks   (a) fit on 2025, score 2026 (and the reverse): log loss vs no cells; (b) the 2026 calibration (the app's projection terms) with the
           stage-1 cell effects as a fixed offset, each held-out week's offsets re-fitted without that week, vs the current calibration
  ship     if (b) is not worse (gain <= 0) and (a) is not worse in either direction; the cell effects then go into best_bets_model.json
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 220)
POS = {"FB": "RB", "CB": "WR"}


def cells(d: pd.DataFrame) -> pd.Series:
    pos = d["pos"].map(lambda p: POS.get(p, p) if isinstance(p, str) else "WR")
    pos = pos.where(~((d["market"] != "rush yds") & (pos == "QB")), "WR")
    pos = pos.where(~((d["market"] == "rush yds") & ~pos.isin(["QB", "RB"])), "WR")     # WR / TE runs pooled as one cell
    return pos + "|" + d["market"]


def fit_pen(X, y, pen, lam, off=None, iters=80):
    b = np.zeros(X.shape[1])
    off = np.zeros(len(y)) if off is None else off
    P = lam * np.diag(pen.astype(float)) + 1e-8 * np.eye(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ b + off)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + P, X.T @ (y - p) - P @ b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def stage1_design(d: pd.DataFrame, cell_names: list[str]):
    p = d.p_under_mkt.clip(.02, .98)
    base = np.column_stack([np.ones(len(d)), np.log(p / (1 - p)), (d.market == "receptions"), (d.market == "rush yds"),
                            S.big_dog(d).astype(float), (d.season == 2026)]).astype(float)
    C = np.column_stack([(d.cell == c).to_numpy(float) for c in cell_names])
    pen = np.r_[np.zeros(base.shape[1]), np.ones(C.shape[1])]
    return np.column_stack([base, C]), pen


def main():
    R = pd.read_parquet(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet")
    d = R[R.market.isin(S.CORE) & R.under_win.notna() & R.p_under_mkt.notna()].copy().reset_index(drop=True)
    d["cell"] = cells(d)
    names = sorted(d.cell.unique())
    print("cells:", d.groupby(["cell", "season"]).size().unstack().fillna(0).astype(int).to_dict("index"))
    X, pen = stage1_design(d, names)
    y = d.under_win.to_numpy(float)
    grp = (d.season.astype(str) + "-" + d.week.astype(str)).to_numpy()

    def cv(lam):
        pred = np.zeros(len(d))
        for g in np.unique(grp):
            tr = grp != g
            b = fit_pen(X[tr], y[tr], pen, lam)
            pred[~tr] = 1 / (1 + np.exp(-X[~tr] @ b))
        return pred

    grid = [1, 3, 10, 30, 100, 300, 1000, 1e9]
    res = {lam: S._ll(y, cv(lam)) for lam in grid}
    for lam in grid:
        print(f"  penalty {lam:>10g}: leave-one-week-out log loss x1000 {1000 * res[lam].mean():.3f}  vs no cells {1000 * (res[lam] - res[1e9]).mean():+.3f}")
    lam = min(grid, key=lambda l: res[l].mean())
    print("chosen penalty:", lam, " gain vs no cells", S._boot(1000 * (res[lam] - res[1e9]), d.event_id.to_numpy()))
    b = fit_pen(X, y, pen, lam)
    k = 100 * 0.2475
    eff = dict(zip(names, b[6:]))
    print("cell effects (logit; ~pts of P(under) at 55%):", {c: (round(v, 3), round(k * v, 1)) for c, v in eff.items()})

    # (a) across seasons
    for tr_s, te_s in ((2025, 2026), (2026, 2025)):
        tr, te = (d.season == tr_s).to_numpy(), (d.season == te_s).to_numpy()
        Xs = np.delete(X, 5, axis=1)            # no season term when fitting on one season
        ps = np.delete(pen, 5)
        b1 = fit_pen(Xs[tr], y[tr], ps, lam)
        b0 = fit_pen(Xs[tr], y[tr], ps, 1e9)
        # the held-out season gets its own intercept shift (the UNDER tilt differs by season): refit only the intercept on it
        def ll(bb):
            eta = Xs[te] @ bb
            c = 0.0
            for _ in range(30):
                p = 1 / (1 + np.exp(-(eta + c)))
                c += (y[te] - p).sum() / (p * (1 - p)).sum()
            return S._ll(y[te], 1 / (1 + np.exp(-(eta + c))))
        print(f"(a) fit {tr_s}, score {te_s}: log loss x1000 with cells vs without", S._boot(1000 * (ll(b1) - ll(b0)), d.event_id.to_numpy()[te]))

    # (b) the 2026 calibration with the cell effects as an offset
    x = S.attach_model(d)
    x["cell"] = cells(x)
    Xc = S.calib_design(x)
    cols = list(Xc.columns)
    Xm = np.column_stack([np.ones(len(x)), Xc.to_numpy(float)])
    yc = x.under_win.to_numpy(float)
    pred0, pred1 = np.zeros(len(x)), np.zeros(len(x))
    for w in sorted(x.week.unique()):
        te = (x.week == w).to_numpy()
        keep = ~((d.season == 2026) & (d.week == w)).to_numpy()
        bs = fit_pen(X[keep], y[keep], pen, lam)                      # stage 1 without the held-out week
        e = dict(zip(names, bs[6:]))
        off = x.cell.map(e).fillna(0.0).to_numpy()
        b0 = fit_pen(Xm[~te], yc[~te], np.zeros(Xm.shape[1]), 0.0)
        b1 = fit_pen(Xm[~te], yc[~te], np.zeros(Xm.shape[1]), 0.0, off=off[~te])
        pred0[te] = 1 / (1 + np.exp(-Xm[te] @ b0))
        pred1[te] = 1 / (1 + np.exp(-(Xm[te] @ b1 + off[te])))
    g = S._boot(1000 * (S._ll(yc, pred1) - S._ll(yc, pred0)), x.event_id.to_numpy())
    print("(b) 2026 calibration, leave-one-week-out log loss x1000, with the cell offsets vs the current:", g)
    sel = S.in_rule(x)
    for name, pr in (("current", pred0), ("with cells", pred1)):
        z = x[sel].assign(p=pr[sel.to_numpy()])
        q = z[(z.cell == "QB|rush yds")]
        print(f"   {name:<10} rule bets: mean predicted {100 * z.p.mean():.1f}% vs won {100 * z.under_win.mean():.1f}% (n {len(z)});"
              f"  QB rush: predicted {100 * q.p.mean():.1f}% vs won {100 * q.under_win.mean():.1f}% (n {len(q)})")
    off_all = x.cell.map(eff).fillna(0.0).to_numpy()
    b_final = fit_pen(Xm, yc, np.zeros(Xm.shape[1]), 0.0, off=off_all)
    print("final calibration with offsets:", dict(zip(["const"] + cols, np.round(b_final, 4))))
    pd.Series({"lambda": lam, **{f"cell:{c}": v for c, v in eff.items()}, **{f"coef:{c}": v for c, v in zip(["const"] + cols, b_final)}}).to_csv(
        ROOT / "data" / "dfs" / ".cache" / "ds_research" / "partial_pooling_fit.csv")


if __name__ == "__main__":
    main()
