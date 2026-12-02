"""Boom-or-bust players: does a skewed outcome profile (deep targets, high aDOT, explosive runs, volatile yardage) make the UNDER win more
often than the price says?  Data Suite weekly exports for the profile, nflverse for yardage volatility; only games BEFORE the bet week
(last 10 games, any season).  Rows = the audit's DK lines with outcomes (2025 closing, 2026 logged)."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "dfs" / ".cache" / "ds_research"     # git-ignored: intermediate rows + the Data Suite pull
CACHE.mkdir(parents=True, exist_ok=True)
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S
from matchup_model.opp import data as D
from matchup_model.opp import ds_features as F

pd.set_option("display.width", 220)
R = pd.read_parquet(str(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet"))
R = R[R.market.isin(S.CORE) & R.p_under_mkt.notna() & R.under_win.notna()].copy()
R["win"] = R.under_win.astype(float)
R["key"] = list(zip(R.season, R.week))

# ---------- per-game histories
P = F.receiving_players()[["season", "week", "nk", "tgt", "adot", "deep", "ay", "yds", "yac_rec", "rec", "exp", "rte"]]
U = F.rushing_players()[["season", "week", "nk", "att", "exp", "ypc", "stuff", "yds"]].rename(columns={"exp": "exp_run", "yds": "ryds"})
pw = D.player_weeks()[["season", "week", "name_key", "receiving_yards", "rushing_yards", "receptions", "targets", "carries"]].rename(
    columns={"name_key": "nk"})


def asof(hist: pd.DataFrame, rows: pd.DataFrame, fn) -> pd.DataFrame:
    """fn(last-10-games frame) -> dict, for every (season, week, nk) in rows, from games strictly before."""
    hist = hist.sort_values(["season", "week"])
    by = {nk: g for nk, g in hist.groupby("nk")}
    out = []
    for s, w, nk in rows[["season", "week", "nk"]].drop_duplicates().itertuples(index=False):
        g = by.get(nk)
        if g is None:
            continue
        g = g[(g.season < s) | ((g.season == s) & (g.week < w))].tail(10)
        if len(g) < 4:
            continue
        d = fn(g)
        d.update(season=s, week=w, nk=nk)
        out.append(d)
    return pd.DataFrame(out)


def rec_prof(g):
    t = g.tgt.fillna(0)
    tt = max(float(t.sum()), 1.0)
    return dict(adot=float((g.adot.fillna(0) * t).sum() / tt), deep_share=float(g.deep.fillna(0).sum() / tt),
                yac_share=float((g.yac_rec.fillna(0) * g.rec.fillna(0)).sum() / max(float(g.yds.fillna(0).sum()), 1.0)))


def vol_prof(g):
    y = g.receiving_yards.fillna(0).to_numpy(float)
    r = g.rushing_yards.fillna(0).to_numpy(float)
    rc = g.receptions.fillna(0).to_numpy(float)
    return dict(cv_rec_yds=float(y.std() / max(y.mean(), 1.0)), cv_rush_yds=float(r.std() / max(r.mean(), 1.0)),
                cv_rec=float(rc.std() / max(rc.mean(), 0.5)),
                skew_rec_yds=float(y.mean() - np.median(y)), skew_rush_yds=float(r.mean() - np.median(r)))


def rush_prof(g):
    a = g.att.fillna(0)
    aa = max(float(a.sum()), 1.0)
    return dict(exp_run=float((g.exp_run.fillna(0) * a).sum() / aa), stuff=float((g.stuff.fillna(0) * a).sum() / aa))


A = asof(P, R, rec_prof)
V = asof(pw, R, vol_prof)
B = asof(U, R, rush_prof)
X = R.merge(A, on=["season", "week", "nk"], how="left").merge(V, on=["season", "week", "nk"], how="left").merge(B, on=["season", "week", "nk"], how="left")
# relative skew: mean - median of his recent games, in units of the line's outcome SD
X["rel_skew_rec_yds"] = X.skew_rec_yds / X.sigma
X["rel_skew_rush_yds"] = X.skew_rush_yds / X.sigma


def logit_fit(Xm, y, groups):
    Xm = np.asarray(Xm, float); y = np.asarray(y, float)
    b = np.zeros(Xm.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-Xm @ b))
        H = Xm.T @ (Xm * (p * (1 - p))[:, None])
        st = np.linalg.solve(H, Xm.T @ (y - p))
        b += st
        if np.abs(st).max() < 1e-10:
            break
    p = 1 / (1 + np.exp(-Xm @ b))
    G = pd.DataFrame(Xm * (y - p)[:, None]).groupby(np.asarray(groups)).sum().to_numpy()
    Hi = np.linalg.inv(Xm.T @ (Xm * (p * (1 - p))[:, None]))
    return b, np.sqrt(np.diag(Hi @ (G.T @ G) @ Hi))


TESTS = [("rec yds", ["adot", "deep_share", "yac_share", "cv_rec_yds", "rel_skew_rec_yds"]),
         ("receptions", ["adot", "cv_rec"]),
         ("rush yds", ["exp_run", "stuff", "cv_rush_yds", "rel_skew_rush_yds"])]
rule = S.in_rule(X, need_model=False, vac_limit=False)
print("=== logistic: under_win ~ logit(DK no-vig P(under)) + feature (per SD); game-clustered 95% CI; + = more UNDER wins ===")
for mkt, feats in TESTS:
    for f in feats:
        for lab, sub in (("all lines", X.market == mkt), ("rule", rule & (X.market == mkt))):
            for s in (2025, 2026):
                x = X[sub & (X.season == s) & X[f].notna()]
                if len(x) < 150:
                    continue
                p = x.p_under_mkt.clip(0.02, 0.98)
                z = (x[f] - x[f].mean()) / x[f].std()
                Xm = np.column_stack([np.ones(len(x)), np.log(p / (1 - p)), z])
                b, se = logit_fit(Xm, x.win, x.event_id)
                pts = 100 * 0.25 * b[2]
                print(f"  {mkt:10s} {f:18s} {lab:9s} {s}  n={len(x):5d}  {b[2]:+.3f} [{b[2] - 1.96 * se[2]:+.3f},{b[2] + 1.96 * se[2]:+.3f}]  ~{pts:+.1f} pts/SD")

print("\n=== UNDER rule (price part) by tercile of the feature: win % minus priced % (n) ===")
for mkt, feats in TESTS:
    for f in feats:
        x = X[rule & (X.market == mkt) & X[f].notna()].copy()
        if len(x) < 300:
            continue
        x["t"] = x.groupby("season")[f].transform(lambda v: pd.qcut(v, 3, labels=["low", "mid", "high"]))
        g = x.groupby(["season", "t"], observed=True).apply(lambda d: f"{100 * (d.win.mean() - d.p_under_mkt.mean()):+.1f} ({len(d)})", include_groups=False)
        print(f"  {mkt:10s} {f:18s} " + "  ".join(f"{s}-{t}: {v}" for (s, t), v in g.items()))
X.to_parquet(str(CACHE / "skew_rows.parquet"))
