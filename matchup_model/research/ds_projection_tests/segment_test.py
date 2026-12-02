"""Would fitting the UNDER calibration separately by position or by market beat the pooled fit?  Fit on 2025 DK closing lines, score on 2026.

Same rows as the audit (data/dfs/.cache/best_bets_study_rows.parquet). The 2025 season has no app projection, so every variant uses the
price only (logit of DK's no-vig P(under)) plus segment terms; that is the part a per-segment tuning would change.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "dfs" / ".cache" / "ds_research"     # git-ignored: intermediate rows + the Data Suite pull
CACHE.mkdir(parents=True, exist_ok=True)
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 200)
R = pd.read_parquet(str(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet"))
R = R[R.market.isin(S.CORE) & R.pos.isin(["WR", "TE", "RB"]) & R.p_under_mkt.notna() & R.under_win.notna()].copy()
R["win"] = R.under_win.astype(float)
R["cell"] = R.pos + " " + R.market
R["x_mkt"] = np.log(R.p_under_mkt.clip(0.02, 0.98) / (1 - R.p_under_mkt.clip(0.02, 0.98)))
R = R[R.cell.map(R.cell.value_counts()) >= 60]          # drop tiny cells (e.g. WR rush yds)
print("cells:", R.groupby(["season", "cell"]).size().unstack(0).to_string())


def fit(X, y, l2=1.0):
    X = np.asarray(X, float); y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], l2); pen[0] = 0.0       # ridge on everything but the intercept
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None]) + np.diag(pen)
        step = np.linalg.solve(H, X.T @ (y - p) - pen * b)
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def design(d, kind, cells):
    cols = {"const": np.ones(len(d)), "x_mkt": d.x_mkt.to_numpy()}
    mk = d.market.to_numpy(); ps = d.pos.to_numpy(); ce = d.cell.to_numpy()
    if kind in ("market", "market+slope"):
        for m in ("receptions", "rush yds"):
            cols["m_" + m] = (mk == m).astype(float)
    if kind == "market+slope":
        for m in ("receptions", "rush yds"):
            cols["xm_" + m] = (mk == m) * d.x_mkt.to_numpy()
    if kind == "position":
        for p in ("TE", "RB"):
            cols["p_" + p] = (ps == p).astype(float)
    if kind in ("cell", "cell+slope"):
        for c in cells[1:]:
            cols["c_" + c] = (ce == c).astype(float)
    if kind == "cell+slope":
        for c in cells[1:]:
            cols["xc_" + c] = (ce == c) * d.x_mkt.to_numpy()
    return pd.DataFrame(cols)


tr, te = R[R.season == 2025], R[R.season == 2026]
cells = sorted(R.cell.unique())
kinds = ["market only (price)", "market", "market+slope", "position", "cell", "cell+slope"]
pred = {}
for k in kinds:
    kk = "pooled" if k.startswith("market only") else k
    if kk == "pooled":
        Xtr, Xte = design(tr, "x", cells)[["const", "x_mkt"]], design(te, "x", cells)[["const", "x_mkt"]]
    else:
        Xtr, Xte = design(tr, kk, cells), design(te, kk, cells)
    b = fit(Xtr, tr.win)
    pred[k] = 1 / (1 + np.exp(-Xte.to_numpy() @ b))
pred["DK price as is"] = te.p_under_mkt.clip(0.02, 0.98).to_numpy()

ll = {k: S._ll(te.win.to_numpy(), v) for k, v in pred.items()}
base = ll["market only (price)"]
games = te.event_id.to_numpy()
print(f"\n=== 2026 log loss (x1000), {len(te)} lines, fitted on {len(tr)} 2025 lines; difference vs the pooled price fit, game-clustered 95% CI ===")
for k in pred:
    m, lo, hi = S._boot(1000 * (ll[k] - base), games)
    print(f"  {k:22s} {1000 * ll[k].mean():7.2f}   diff {m:+6.2f} [{lo:+6.2f},{hi:+6.2f}]   (negative = better)")

# ---- does a cell's edge in 2025 repeat in 2026?  (UNDER win rate minus the price, inside the rule's price window)
w = R[S.in_rule(R, need_model=False, vac_limit=False)].copy()
g = w.groupby(["cell", "season"]).agg(n=("win", "size"), win=("win", "mean"), priced=("p_under_mkt", "mean"))
g["edge"] = 100 * (g.win - g.priced)
t = g["edge"].unstack("season").round(1)
t["n 2025"] = g["n"].unstack("season")[2025]
t["n 2026"] = g["n"].unstack("season")[2026]
print("\n=== UNDER rule (price part): win minus priced, by position x market ===")
print(t.to_string())
ok = t.dropna()
print("correlation of cell edges 2025 vs 2026:", round(float(np.corrcoef(ok[2025], ok[2026])[0, 1]), 2), f"over {len(ok)} cells")

# ---- picking rule: choose cells on 2025 (edge > pooled edge) and bet only those in 2026, vs betting every cell
pooled25 = 100 * (w[w.season == 2025].win.mean() - w[w.season == 2025].p_under_mkt.mean())
keep = ok.index[ok[2025] > pooled25]
w26 = w[w.season == 2026]
for lab, d in (("all cells (pooled rule)", w26), (f"only cells that beat the pool in 2025 ({len(keep)})", w26[w26.cell.isin(keep)]),
               ("the other cells", w26[~w26.cell.isin(keep)])):
    roi = 100 * ((d.win * d.under_price.map(S.dec)).mean() - 1)
    lo, hi = S.wilson(int(d.win.sum()), len(d))
    print(f"  2026 {lab:48s} n={len(d):5d} win {100 * d.win.mean():.1f}% [{100 * lo:.0f},{100 * hi:.0f}]  ROI {roi:+.1f}%")
print("cells kept:", list(keep))
