"""Does a rising route share (Data Suite) hurt the UNDER rule, or bias our projection? And does tuning by position / market beat the pooled fit?

Rows: the audit's DK lines (2025 wks 5-18 closing, 2026 wks 6-12 logged) with outcomes. Route participation from the Data Suite weekly
receiving exports (routes / team dropbacks), using only games BEFORE the bet's week in the same season.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "dfs" / ".cache" / "ds_research"     # git-ignored: intermediate rows + the Data Suite pull
CACHE.mkdir(parents=True, exist_ok=True)
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import ds_features as F
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

P = F.receiving_players()
P = P[P["rte_part"].notna()].copy()
print("route rows by season:", P.groupby("season").size().to_dict())
print(P[P.nk == "eli raridon"][["season", "week", "rte", "rte_part", "tgt", "rec"]].to_string(index=False))

# ---- as-of route features (same season, games before week w)
feat = []
for (s, nk), g in P.sort_values(["season", "week"]).groupby(["season", "nk"]):
    wk = g["week"].to_numpy()
    rp = g["rte_part"].to_numpy(float)
    rt = g["rte"].to_numpy(float)
    tg = g["tgt"].to_numpy(float)
    for w in range(2, 19):
        m = wk < w
        k = int(m.sum())
        if k < 5:
            continue
        r, t, x = rp[m], rt[m], tg[m]
        feat.append(dict(season=s, nk=nk, week=w, n_g=k, rp_L3=r[-3:].mean(), rp_base=r[:-3][-7:].mean(),
                         rte_L3=t[-3:].mean(), rte_base=t[:-3][-7:].mean(), tgt_L3=x[-3:].mean(), tgt_base=x[:-3][-7:].mean()))
Fe = pd.DataFrame(feat)
Fe["rp_trend"] = Fe.rp_L3 - Fe.rp_base          # percentage points of route participation
Fe["rte_trend"] = Fe.rte_L3 - Fe.rte_base
Fe["tgt_trend"] = Fe.tgt_L3 - Fe.tgt_base

R = pd.read_parquet(str(ROOT / "data" / "dfs" / ".cache" / "best_bets_study_rows.parquet"))
R = R[R.pos.isin(["WR", "TE"]) & R.market.isin(["receptions", "rec yds"])].copy()
R = R.merge(Fe, on=["season", "nk", "week"], how="left")
R["win"] = R.under_win.astype(float)
R["dec_u"] = R.under_price.map(S.dec)
print("\nWR/TE receptions + rec yds lines:", len(R), " with route trend:", int(R.rp_trend.notna().sum()))


def table(x, by):
    g = x.groupby(by, observed=True)
    out = pd.DataFrame({"n": g.size(), "win %": 100 * g.win.mean(), "priced %": 100 * g.p_under_mkt.mean(),
                        "ROI %": 100 * g.apply(lambda d: (d.win * d.dec_u).mean() - 1, include_groups=False)})
    out["win - priced"] = out["win %"] - out["priced %"]
    return out.round(1)



def _logit_fit(X, y, groups):
    X = np.asarray(X, float); y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    p = 1 / (1 + np.exp(-X @ b))
    sc = X * (y - p)[:, None]
    G = pd.DataFrame(sc).groupby(np.asarray(groups)).sum().to_numpy()
    Hi = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    return b, np.sqrt(np.diag(Hi @ (G.T @ G) @ Hi))


def _ols_fit(X, y, groups):
    X = np.asarray(X, float); y = np.asarray(y, float)
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    G = pd.DataFrame(X * e[:, None]).groupby(np.asarray(groups)).sum().to_numpy()
    return b, np.sqrt(np.diag(XtXi @ (G.T @ G) @ XtXi))

bins = [-1, -10, 10, 101]
labels = ["falling (<= -10 pts)", "flat", "rising (>= +10 pts)"]
R["trend"] = pd.cut(R.rp_trend, [-200, -10, 10, 200], labels=labels)
price_rule = S.in_rule(R, need_model=False, vac_limit=False)
print("\n=== UNDER rule (price part), by route-share trend (last 3 games vs the 7 before, same season) ===")
for s in (2025, 2026):
    x = R[price_rule & (R.season == s) & R.trend.notna()]
    print(f"\n{s}:\n", table(x, "trend"))
x = R[price_rule & R.trend.notna()]
print("\nboth seasons:\n", table(x, "trend"))
print("\nTEs only, both seasons:\n", table(x[x.pos == "TE"], "trend"))
print("\nrising >= +15 pts, TE receptions:\n", table(x[(x.pos == "TE") & (x.market == "receptions") & (x.rp_trend >= 15)], "season"))

# ---- logistic: does the trend predict the UNDER beyond the price? (all WR/TE lines, and rule rows)
def logit_test(x, cols, label):
    x = x.dropna(subset=['p_under_mkt', 'win'] + cols)
    p = x.p_under_mkt.clip(0.02, 0.98)
    X = pd.DataFrame({"const": 1.0, "x_mkt": np.log(p / (1 - p))}, index=x.index)
    for c in cols:
        X[c] = (x[c] - x[c].mean()) / x[c].std()
    bb, ss = _logit_fit(X, x.win, x.event_id)
    for c in cols:
        j = list(X.columns).index(c)
        b, se = bb[j], ss[j]
        # effect in points of P(under) at p = 0.56 per 1 SD
        d = 0.56 * 0.44 * b
        print(f"  {label:42s} {c:10s} coef {b:+.3f} [{b - 1.96 * se:+.3f},{b + 1.96 * se:+.3f}]  ~{100 * d:+.1f} pts P(under) per SD  n={len(x)}")


print("\n=== logistic, under_win ~ logit(DK no-vig P(under)) + trend (per SD), game-clustered ===")
for s in (2025, 2026, None):
    sub = R[R.rp_trend.notna()] if s is None else R[R.rp_trend.notna() & (R.season == s)]
    tag = "both" if s is None else str(s)
    logit_test(sub, ["rp_trend"], f"all WR/TE lines {tag}")
    logit_test(sub[price_rule.loc[sub.index]], ["rp_trend"], f"rule (price part) {tag}")
print("  SD of route trend (pts):", round(R.rp_trend.std(), 1))

# ---- does the LINE move with the route trend, and is there anything left? (actual - line), in outcome SDs
R["res_line"] = (R.actual - R.point) / R.sigma
print("\n=== does the market move its line with the trend? regress (line - season avg) and (actual - line) on trend, all lines ===")
for s in (2025, 2026):
    x = R[R.rp_trend.notna() & (R.season == s) & R.season_avg.notna()].copy()
    z = (x.rp_trend - x.rp_trend.mean()) / x.rp_trend.std()
    for yname, y in (("line - season avg", (x.point - x.season_avg) / x.sigma), ("actual - season avg", (x.actual - x.season_avg) / x.sigma),
                     ("actual - line (left over)", (x.actual - x.point) / x.sigma)):
        bb, ss = _ols_fit(np.column_stack([np.ones(len(z)), z]), y, x.event_id)
        b, se = bb[1], ss[1]
        print(f"  {s} {yname:28s} {b:+.3f} SD per SD of trend [{b - 1.96 * se:+.3f},{b + 1.96 * se:+.3f}]  n={len(x)}")

# ---- our projection (2026): does it lag the route trend?
A = S.attach_model(R)
A = A[A.rp_trend.notna() & A["our proj"].notna() & A.sigma.notna() & A.actual.notna()].copy()
A["res_model"] = (A.actual - A["our med"].fillna(A["our proj"])) / A.sigma
A["res_mean"] = (A.actual - A["our proj"]) / A.sigma
z = (A.rp_trend - A.rp_trend.mean()) / A.rp_trend.std()
print("\n=== 2026: our projection vs the route trend (all WR/TE rec + rec yds lines with our number) ===")
for yname in ("res_mean", "res_model"):
    bb, ss = _ols_fit(np.column_stack([np.ones(len(z)), z]), A[yname], A.event_id)
    b, se = bb[1], ss[1]
    print(f"  actual - {('our mean' if yname == 'res_mean' else 'our median'):10s}: {b:+.3f} SD per SD of trend [{b - 1.96 * se:+.3f},{b + 1.96 * se:+.3f}]  n={len(A)}")
print(A.groupby("trend", observed=True).agg(n=("win", "size"), actual_minus_mean_SD=("res_mean", "mean"), actual_minus_median_SD=("res_model", "mean")).round(3))
full = S.in_rule(A, need_model=True, vac_limit=False)
print("\n2026 full rule (price + projection agrees), by trend:\n", table(A[full], "trend"))

# ---- the user's framing: 'later half' = the last 5 games played vs everything before them (same season), TE receptions UNDERs
print("=== TE receptions UNDER (price part of the rule), by 'later games vs earlier' route share ===")
G = []
for (ss_, nk), g in P[P.pos == "TE"].sort_values(["season", "week"]).groupby(["season", "nk"]):
    wk = g.week.to_numpy(); rp = g.rte_part.to_numpy(float)
    for w in range(2, 19):
        m = wk < w
        k = int(m.sum())
        if k < 8:
            continue
        r = rp[m]
        G.append(dict(season=ss_, nk=nk, week=w, late=r[-5:].mean(), early=r[:-5].mean()))
G = pd.DataFrame(G)
G["half_trend"] = G.late - G.early
T = R[(R.pos == "TE") & (R.market == "receptions")].merge(G[["season", "nk", "week", "half_trend"]], on=["season", "nk", "week"], how="inner")
T = T[S.in_rule(T, need_model=False, vac_limit=False)]
T["ht"] = pd.cut(T.half_trend, [-200, -10, 10, 20, 200], labels=["falling", "flat", "+10 to +20", "+20 or more"])
print(table(T, "ht"))
for lab, d in T.groupby("ht", observed=True):
    lo, hi = S.wilson(int(d.win.sum()), len(d))
    print(f"  {lab:12s} n={len(d):4d} win {100*d.win.mean():.1f}%  95% CI {100*lo:.0f}-{100*hi:.0f}%")
print("Raridon-like (TE receptions line 2.5-3.5, later-half route share up 15+ pts):")
d = T[(T.half_trend >= 15) & T.point.between(2.5, 3.5)]
lo, hi = S.wilson(int(d.win.sum()), len(d)) if len(d) else (np.nan, np.nan)
print(f"  n={len(d)} win {100*d.win.mean():.1f}% (priced {100*d.p_under_mkt.mean():.1f}%)  95% CI {100*lo:.0f}-{100*hi:.0f}%")
