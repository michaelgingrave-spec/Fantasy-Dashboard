"""Tournament upside: does a player's Data Suite profile predict a ceiling game (DK points >= the screen's ceiling = proj x (1 + position CV))
beyond his FantasyPoints projection?  2026 weeks 4-12, FP-projected RB/WR/TE who played; profile from games BEFORE the week (last 10 games).
Leave-one-week-out logistic, scored by log loss against the projection-only model."""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "dfs" / ".cache" / "ds_research"     # git-ignored: intermediate rows + the Data Suite pull
CACHE.mkdir(parents=True, exist_ok=True)
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from dfs.config import POSITION_CV
from matchup_model.opp import best_bets_study as S
from matchup_model.opp import ds_features as F

pd.set_option("display.width", 200)
d = pd.read_parquet(str(CACHE / "dfs_rows.parquet"))
d = d[d.played & (d.fp_proj >= 3) & d.pos.isin(["RB", "WR", "TE"]) & (d.week >= 4)].copy()
d["ceiling"] = d.fp_proj * (1 + d.pos.map(POSITION_CV).fillna(0.4))
d["boom"] = (d.actual >= d.ceiling).astype(float)
print("rows", len(d), " boom rate by pos:", d.groupby("pos").boom.mean().round(3).to_dict(), " CV:", {p: POSITION_CV.get(p) for p in ("RB", "WR", "TE")})

P = F.receiving_players()
U = F.rushing_players()
P = P[P.season.isin([2025, 2026])]
U = U[U.season.isin([2025, 2026])]


def prof(nk, w, pos):
    if pos in ("WR", "TE"):
        g = P[(P.nk == nk) & ((P.season < 2026) | (P.week < w))].sort_values(["season", "week"]).tail(10)
        if len(g) < 3:
            return None
        t = max(float(g.tgt.fillna(0).sum()), 1.0)
        n = len(g)
        return dict(deep_pg=g.deep.fillna(0).sum() / n, xtd_pg=g.xtd.fillna(0).sum() / n, rz_pg=g.i20tgt.fillna(0).sum() / n,
                    ez_pg=g.eztgt.fillna(0).sum() / n, adot=float((g.adot.fillna(0) * g.tgt.fillna(0)).sum() / t),
                    fp_sd=float(g.fp.fillna(0).std()), fp_max=float(g.fp.fillna(0).max()), xfp_pg=g.xfp.fillna(0).sum() / n)
    g = U[(U.nk == nk) & ((U.season < 2026) | (U.week < w))].sort_values(["season", "week"]).tail(10)
    if len(g) < 3:
        return None
    n = len(g)
    a = max(float(g.att.fillna(0).sum()), 1.0)
    return dict(xtd_pg=g.xtd.fillna(0).sum() / n, rz_pg=float((g.i5.fillna(0) / 100 * g.att.fillna(0)).sum()) / n,
                exp_run=float((g.exp.fillna(0) * g.att.fillna(0)).sum() / a), tgt_pg=g.tgt.fillna(0).sum() / n,
                fp_sd=float(g.fp.fillna(0).std()), fp_max=float(g.fp.fillna(0).max()), xfp_pg=g.xfp.fillna(0).sum() / n)


feats = [prof(nk, w, pos) for nk, w, pos in zip(d.nk, d.week, d.pos)]
d = d.assign(**pd.DataFrame([f or {} for f in feats], index=d.index))
d["gid"] = d.week.astype(str) + d.team


def logit(X, y, l2=1.0):
    X = np.asarray(X, float); y = np.asarray(y, float)
    b = np.zeros(X.shape[1]); pen = np.full(X.shape[1], l2); pen[0] = 0
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        st = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen), X.T @ (y - p) - pen * b)
        b += st
        if np.abs(st).max() < 1e-10:
            break
    return b


for grp, pos, fl in (("WR/TE", ["WR", "TE"], ["deep_pg", "xtd_pg", "rz_pg", "ez_pg", "adot", "fp_sd", "fp_max", "xfp_pg"]),
                     ("RB", ["RB"], ["xtd_pg", "rz_pg", "exp_run", "tgt_pg", "fp_sd", "fp_max", "xfp_pg"])):
    x = d[d.pos.isin(pos)].dropna(subset=fl).copy()
    x["lp"] = np.log(x.fp_proj)
    base_cols = ["lp"] + (["is_te"] if grp == "WR/TE" else [])
    x["is_te"] = (x.pos == "TE").astype(float)
    pr = {k: np.full(len(x), np.nan) for k in ["base", "all"] + fl}
    for w in sorted(x.week.unique()):
        tr, te = x[x.week != w], x[x.week == w]
        mu, sd = tr[fl].mean(), tr[fl].std()
        for key, cols in [("base", [])] + [(f, [f]) for f in fl] + [("all", fl)]:
            Xtr = np.column_stack([np.ones(len(tr))] + [tr[c] for c in base_cols] + [(tr[c] - mu[c]) / sd[c] for c in cols])
            Xte = np.column_stack([np.ones(len(te))] + [te[c] for c in base_cols] + [(te[c] - mu[c]) / sd[c] for c in cols])
            b = logit(Xtr, tr.boom)
            pr[key][(x.week == w).to_numpy()] = 1 / (1 + np.exp(-Xte @ b))
    y = x.boom.to_numpy()
    base_ll = S._ll(y, pr["base"])
    print(f"\n=== {grp}: n={len(x)}, ceiling games {int(y.sum())} ({100 * y.mean():.1f}%); leave-one-week-out log loss x1000 vs projection only ===")
    for k in fl + ["all"]:
        m, lo, hi = S._boot(1000 * (S._ll(y, pr[k]) - base_ll), x.gid.to_numpy(), reps=1500)
        print(f"  + {k:8s} {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}]   (negative = better)")
    # how different are the top-decile boom picks?
    x["p_all"] = pr["all"]
    x["dec"] = x.groupby("pos").p_all.transform(lambda v: pd.qcut(v.rank(method="first"), 5, labels=False))
    print("  ceiling-game rate by quintile of the full model's P(ceiling):", x.groupby("dec").boom.mean().round(3).to_dict())
