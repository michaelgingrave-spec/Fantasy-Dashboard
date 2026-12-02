"""Does projecting TDs from Data Suite expected TDs (XTD) beat the model's actual-TD rate?  Reads td_rows.parquet (td_xtd_rows.py).

Every variant keeps the model's structure (opportunities x TD rate, blended 50/50 with the Vegas-implied TD share) and gets its own
multiplicative scale, fitted leave-one-season-out on 2023-25 and on all of 2023-25 for the 2026 holdout, so no variant is scored on
the data its scale came from.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "dfs" / ".cache" / "ds_research"     # git-ignored: intermediate rows + the Data Suite pull
CACHE.mkdir(parents=True, exist_ok=True)
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT))
from matchup_model.opp import model as M
from matchup_model.opp import best_bets_study as S

pd.set_option("display.width", 220)
D = pd.read_parquet(str(CACHE / "td_rows.parquet"))
D["y"] = np.where(D.pos == "RB", D.rushing_tds, D.receiving_tds)
D["grp"] = np.where(D.pos == "RB", "RB rush TD", "WR/TE rec TD")
print(D.groupby(["grp", "season"]).agg(n=("y", "size"), td=("y", "sum"), cur=("cur_td", "sum"), xcov=("h_x_cov", "mean")).round(2).to_string())


def ew_rate(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0, num / den, np.nan)
    return M._ewma(r)


def comps(r, k_x=None):
    opp = np.asarray(r.h_opp, float)
    act = np.asarray(r.h_act, float)
    x = np.asarray(r.h_x, float)
    rate_act = M._shrink(ew_rate(act, opp), r.h_opp_all, r.prior_rate, M.K_TD)
    have = np.isfinite(x)
    n_x = float(opp[have].sum())
    rx = ew_rate(np.where(have, x, np.nan), np.where(have, opp, 0))
    rate_x = M._shrink(rx, n_x, r.prior_rate, M.K_TD if k_x is None else k_x)
    # actual TD rate shrunk toward the player's OWN expected rate instead of the league prior
    rate_ax = M._shrink(ew_rate(act, opp), r.h_opp_all, rate_x, 3 * M.K_TD)
    c = M.TD_FROM_TOTAL_RUSH if r.pos == "RB" else M.TD_FROM_TOTAL_PASS
    vt = c * r.team_total * max(0.0, r.share) if np.isfinite(r.team_total) else np.nan
    q = rate_x / r.prior_rate if r.prior_rate > 0 else 1.0
    return rate_act, rate_x, rate_ax, vt, q


rows = []
for r in D.itertuples(index=False):
    ra, rx, rax, vt, q = comps(r)
    o = r.opp0
    rows.append(dict(
        V0_current=M._td_blend(o * ra, vt),
        V1_xtd_rate=M._td_blend(o * rx, vt),
        V2_xtd_rate_and_share=M._td_blend(o * rx, vt * q if np.isfinite(vt) else vt),
        V3_actual_shrunk_to_xtd=M._td_blend(o * rax, vt * q if np.isfinite(vt) else vt),
        V4_mix_half=M._td_blend(o * (0.5 * ra + 0.5 * rx), vt * (0.5 + 0.5 * q) if np.isfinite(vt) else vt),
    ))
V = pd.DataFrame(rows, index=D.index)
VARS = list(V.columns)
D = pd.concat([D, V], axis=1)
D["tw"] = D.season.astype(str) + "-" + D.week.astype(str) + "-" + D.team

# sanity: V0 x the model's own scale reproduces the shipped number
chk = (D.V0_current * D.scale_td - D.cur_td).abs()
print("\nV0 rebuild max abs error vs shipped:", round(float(chk.max()), 4))


def dev(y, lam):
    lam = np.clip(lam, 1e-6, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(y > 0, y * np.log(y / lam), 0.0)
    return 2 * (t - (y - lam))


def ll1(y, lam):
    p = 1 - np.exp(-np.clip(lam, 1e-6, None))
    return S._ll((y >= 1).astype(float), p)


out = []
for grp in ("WR/TE rec TD", "RB rush TD"):
    G = D[D.grp == grp]
    for test in (2023, 2024, 2025, 2026):
        fit_s = [s for s in (2023, 2024, 2025) if s != test]
        tr, te = G[G.season.isin(fit_s)], G[G.season == test]
        res = {}
        for v in VARS:
            s = tr.y.sum() / tr[v].sum()
            lam = te[v].to_numpy() * s
            res[v] = (dev(te.y.to_numpy(), lam), ll1(te.y.to_numpy(), lam), s, lam)
        b0 = res["V0_current"]
        for v in VARS:
            d_dev = res[v][0] - b0[0]
            d_ll = res[v][1] - b0[1]
            m, lo, hi = S._boot(1000 * d_ll, te.tw.to_numpy(), reps=1000)
            dm, dlo, dhi = S._boot(1000 * d_dev, te.tw.to_numpy(), reps=1000)
            dk_alt = te.dk_fp.to_numpy() + 6 * (res[v][3] - te.cur_td.to_numpy())
            rmse = float(np.sqrt(np.mean((te.dk_act.to_numpy() - dk_alt) ** 2)))
            out.append(dict(group=grp, season=test, variant=v, n=len(te), scale=round(res[v][2], 3), mean_dev=1000 * res[v][0].mean(),
                            d_dev=dm, d_dev_lo=dlo, d_dev_hi=dhi, d_ll1=m, d_ll1_lo=lo, d_ll1_hi=hi, dk_rmse=rmse))
O = pd.DataFrame(out)
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
for grp in O.group.unique():
    print(f"\n=== {grp}: Poisson deviance and anytime-TD log loss (x1000), difference vs the current model (negative = better) ===")
    print(O[O.group == grp].drop(columns="group").to_string(index=False))

# pooled 2023-25 (LOSO) and 2026 holdout
print("\n=== summary: pooled 2023-25 (each season scored with a scale fitted on the other two) and the 2026 holdout ===")
for grp in O.group.unique():
    for per, ss in (("2023-25", [2023, 2024, 2025]), ("2026", [2026])):
        x = O[(O.group == grp) & O.season.isin(ss)]
        w = x.groupby("variant").apply(lambda d: pd.Series({"n": d.n.sum(), "d_dev": np.average(d.d_dev, weights=d.n),
                                                            "d_ll1": np.average(d.d_ll1, weights=d.n),
                                                            "dk_rmse": np.sqrt(np.average(d.dk_rmse ** 2, weights=d.n))}), include_groups=False)
        print(f"\n{grp} {per}\n", w.round(3).to_string())
