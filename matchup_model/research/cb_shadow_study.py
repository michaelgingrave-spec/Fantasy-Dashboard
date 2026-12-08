"""Family D of the player-sensitivity study: individual cornerbacks with real coverage assignments.

    python -m matchup_model.research.cb_shadow_study select     # D2 frozen list (2022-2024 only)
    python -m matchup_model.research.cb_shadow_study evaluate   # D1-D4 -> data/dfs/.cache/player_sensitivity/familyD.json

Data (Data Suite, pulled 2026-12-08 through Claude in Chrome with the user's own sign-in):
  shadow-index_2021-2026wk13.parquet  every receiver x defender pair per game: the receiver's routes with that
      defender aligned across from him pre-snap (the pairs partition his routes), split by LWR / RWR / slot, his
      targets / catches / yards on THOSE routes, and the defender's primary-coverage results. Regular season.
  cornerbacks_2021-2026wk13.parquet   per defender-game coverage snaps, targets, yards allowed (CB, DB, FS, SS).

Definitions fixed before any outcome was examined (see the report's Family D section):
  shadow game     a WR with 15+ routes and a CB/DB aligned across him on 50%+ of his routes (the site's SHADOW %)
  CB quality      yards allowed per coverage snap over his previous 16 games (crossing seasons), shrunk to the
                  league mean with a 3-game prior, z-scored on 2022-2024 (pre-game only)
  top CB          a CB/DB whose pre-game yards per coverage snap is in the best (lowest) third of 2022-2024
                  defender-games with 20+ coverage snaps
  WR baseline P0  his previous 16 games' yards per route, shrunk to the WR mean with a 150-route prior
D1  shadow games 2022-2026: WLS slope of (game YPRR - P0) on the shadow CB's pre-game quality; one-sided (worse CB
    -> more yards), bootstrap over receivers.
D2  each WR's gap = yards per route on routes against top CBs minus on all other routes (2022-2024, odd vs even
    weeks for tau^2, empirical-Bayes shrinkage, list = posterior >= 0.80, max 20: the Family B rule). Frozen, then
    on 2025-2026: does a listed WR's own shrunk gap predict his observed gap better than the common gap does?
    Bootstrap over listed WRs; compared with 1,000 volume-matched random sets.
D3  WR x CB pairs with 2+ shadow meetings (2022-2026): does one meeting's residual predict the next, beyond a random
    other game of the same WR in the same season? One-sided, 2,000 draws.
D4  is CB quality itself stable? Odd vs even weeks within CB-season (150+ coverage snaps a half), 2022-2026,
    shuffled-label null.
Pass: Holm across the 4 (p < 0.05).
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd

from matchup_model.research import player_sensitivity_study as P

SI = P.DSDIR / "shadow-index_2021-2026wk13.parquet"
CBF = P.DSDIR / "cornerbacks_2021-2026wk13.parquet"
FROZEN_CB = P.HERE / "player_sensitivity_frozen_cb.csv"
OUT = P.CACHE / "familyD.json"
SHADOW, MIN_ROUTES, CBPOS = 50.0, 15, ("CB", "DB")
TEST_SEASONS = (2022, 2023, 2024, 2025, 2026)     # D1, D3, D4: nothing is fitted, every predictor is pre-game
MIN_HALF_SNAPS = 150


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    s = pd.read_parquet(SI)
    for c in ("rcv_team", "def_team"):
        s[c] = s[c].map(P._code)
    c = pd.read_parquet(CBF).rename(columns={"split_season": "season", "split_week": "week", "player_id": "def_id"})
    c["week"] = c.week.astype(int)
    return s, c


def _prev(d: pd.DataFrame, key: str, w: pd.Series, wv: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Sums over each key's previous WINDOW rows (d sorted by key, season, week)."""
    g = d[key]
    cw, cwv = w.groupby(g).cumsum() - w, wv.groupby(g).cumsum() - wv
    lw = w.groupby(g).cumsum().groupby(g).shift(P.WINDOW + 1).fillna(0.0)
    lwv = wv.groupby(g).cumsum().groupby(g).shift(P.WINDOW + 1).fillna(0.0)
    return cw - lw, cwv - lwv


def cb_quality(c: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    d = c.groupby(["def_id", "season", "week"], as_index=False).agg(snaps=("charted_snaps", "sum"), yds=("yds", "sum"),
                                                                    pos=("position", "first"), name=("name", "first"))
    d = d.sort_values(["def_id", "season", "week"]).reset_index(drop=True)
    w, wv = d.snaps.astype(float), d.yds.astype(float)
    sel = d.season.isin(P.SEL)
    m = float(wv[sel].sum() / w[sel].sum())
    K = P.PRIOR_GAMES * float(w[sel & (w > 0)].mean())
    Sw, Swv = _prev(d, "def_id", w, wv)
    d["ypcs_pre"] = (Swv + K * m) / (Sw + K)
    d["prev_snaps"] = Sw
    base = sel & d.pos.isin(CBPOS) & (d.snaps >= 20)
    mu, sd = float(d.ypcs_pre[base].mean()), float(d.ypcs_pre[base].std())
    d["q_z"] = (d.ypcs_pre - mu) / sd
    T = float(d.ypcs_pre[base].quantile(1 / 3))
    return d, T


def wr_games(s: pd.DataFrame) -> pd.DataFrame:
    w = s[s.rcv_pos == "WR"]
    g = w.groupby(["rcv_id", "season", "week"], as_index=False).agg(
        name=("rcv_name", "first"), team=("rcv_team", "first"), routes=("total_routes", "first"),
        yds=("rec_yards", "sum"), pair_routes=("routes", "sum"))
    g = g[g.routes > 0].sort_values(["rcv_id", "season", "week"]).reset_index(drop=True)
    g["y"] = g.yds / g.routes
    sel = g.season.isin(P.SEL)
    m = float(g.yds[sel].sum() / g.routes[sel].sum())
    Sw, Swv = _prev(g, "rcv_id", g.routes.astype(float), g.yds.astype(float))
    g["P0"] = (Swv + P.PRIOR_K["WR"] * m) / (Sw + P.PRIOR_K["WR"])
    g["res"] = g.y - g.P0
    return g


def shadow_games(s: pd.DataFrame, q: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    sh = s[(s.rcv_pos == "WR") & s.def_pos.isin(CBPOS) & (s.rte_pct >= SHADOW) & (s.total_routes >= MIN_ROUTES)]
    sh = sh.sort_values("rte_pct", ascending=False).drop_duplicates(["rcv_id", "season", "week"])
    sh = sh.merge(q[["def_id", "season", "week", "q_z", "ypcs_pre", "prev_snaps"]], on=["def_id", "season", "week"], how="inner")
    sh = sh.merge(g[["rcv_id", "season", "week", "res", "y", "P0"]], on=["rcv_id", "season", "week"], how="inner")
    sh["travel"] = (sh[["lwr", "rwr", "slot"]].max(axis=1) / sh.routes) < 0.8
    sh["pair_y"] = sh.rec_yards / sh.routes
    return sh


def wls_slope(y, x, w, X2=None):
    cols = [np.ones_like(x), x] + ([X2] if X2 is not None else [])
    X = np.column_stack(cols)
    XtW = X.T * w
    return float(np.linalg.solve(XtW @ X, XtW @ y)[1])


def cluster_boot(df: pd.DataFrame, fn, rng, cluster: str = "rcv_id", n: int = 2000) -> np.ndarray:
    idx = df.groupby(cluster).indices
    keys = np.array(list(idx))
    out = np.empty(n)
    for k in range(n):
        pick = rng.choice(keys, len(keys))
        out[k] = fn(df.iloc[np.concatenate([idx[i] for i in pick])])
    return out


# ============================================================================= D1
def d1(sh: pd.DataFrame, feats: pd.DataFrame, rng) -> dict:
    d = sh[sh.season.isin(TEST_SEASONS)].copy()
    f = lambda t: wls_slope(t.res.to_numpy(), t.q_z.to_numpy(), t.total_routes.to_numpy(float))  # noqa: E731
    est = f(d)
    boot = cluster_boot(d, f, rng)
    routes = float(d.total_routes.median())
    out = {"n": int(len(d)), "receivers": int(d.rcv_id.nunique()), "cbs": int(d.def_id.nunique()), "est": est,
           "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)),
           "p": float((1 + np.sum(boot <= 0)) / (1 + len(boot))), "routes_med": routes,
           "per_game": est * routes, "per_game_hi": float(np.quantile(boot, 0.975)) * routes}
    # diagnostics (not decision tests)
    for tag, t in (("2022-2024", d[d.season.isin(P.SEL)]), ("2025-2026", d[d.season >= P.TEST]), ("travel shadows", d[d.travel])):
        b = cluster_boot(t, f, rng, n=1000)
        out[f"diag {tag}"] = {"n": int(len(t)), "est": f(t), "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975))}
    e = d.merge(feats[["season", "week", "team", "epa_db"]], left_on=["season", "week", "def_team"],
                right_on=["season", "week", "team"], how="inner")
    fe = lambda t: wls_slope(t.res.to_numpy(), t.q_z.to_numpy(), t.total_routes.to_numpy(float), t.epa_db.to_numpy())  # noqa: E731
    b = cluster_boot(e, fe, rng, n=1000)
    out["diag controlling for the defense's pre-game EPA/dropback allowed"] = {
        "n": int(len(e)), "est": fe(e), "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975))}
    fp = lambda t: wls_slope((t.pair_y - t.P0).to_numpy(), t.q_z.to_numpy(), t.routes.to_numpy(float))  # noqa: E731
    b = cluster_boot(d, fp, rng, n=1000)
    out["diag on the routes against that CB only"] = {"n": int(len(d)), "est": fp(d), "lo": float(np.quantile(b, 0.025)),
                                                       "hi": float(np.quantile(b, 0.975))}
    return out


# ============================================================================= D2
def gap_table(s: pd.DataFrame, q: pd.DataFrame, T: float) -> pd.DataFrame:
    p = s[s.rcv_pos == "WR"].merge(q[["def_id", "season", "week", "ypcs_pre", "pos"]], on=["def_id", "season", "week"], how="left")
    top = p.def_pos.isin(CBPOS) & p.pos.isin(CBPOS) & (p.ypcs_pre <= T)
    p["top_nA"], p["top_yA"] = p.routes.where(top, 0), p.rec_yards.where(top, 0)
    p["top_nB"], p["top_yB"] = p.routes.where(~top, 0), p.rec_yards.where(~top, 0)
    g = p.groupby(["rcv_id", "season", "week"], as_index=False)[["top_nA", "top_yA", "top_nB", "top_yB"]].sum()
    g = g.rename(columns={"rcv_id": "key"})
    g["w"] = g.top_nA + g.top_nB
    return g[g.w > 0]


def d2_select() -> None:
    s, c = load()
    q, T = cb_quality(c)
    gt = gap_table(s, q, T)
    sel = gt[gt.season.isin(P.SEL)]
    rng = np.random.default_rng(P.SEED + 11)
    fn = P.stat_fn("play", "top")
    sh = P.split_half(sel, fn, "WR", P.MIN_SMALL_HALF, rng)
    ss = P.season_to_season(sel, fn, "WR", P.MIN_SMALL_HALF, rng)
    full = P.eligible_full(sel, fn, "WR", "play")
    f = P.shrink(full, sh.get("tau2"))
    lst = f[f.post_p >= 0.80].assign(a=lambda t: t.dev.abs()).sort_values("a", ascending=False).head(20)
    names = s.drop_duplicates("rcv_id").set_index("rcv_id").rcv_name
    rows = [{"item": "WR:play:top_cb", "key": k, "name": names.get(k, k), "pos": "WR", "vol_2022_24": round(float(r.vol), 1),
             "routes_vs_top": round(float(r.small), 1), "games": int(r.n), "raw": round(float(r.est), 5),
             "se": round(math.sqrt(float(r.se2)), 5), "common": round(float(r.common), 5), "shrunk": round(float(r.shrunk), 5),
             "post_p": round(float(r.post_p), 4)} for k, r in lst.iterrows()]
    pd.DataFrame(rows, columns=["item", "key", "name", "pos", "vol_2022_24", "routes_vs_top", "games", "raw", "se", "common",
                                "shrunk", "post_p"]).to_csv(FROZEN_CB, index=False)
    P.CACHE.mkdir(parents=True, exist_ok=True)
    (P.CACHE / "familyD_select.json").write_text(json.dumps({"T": T, "split_half": sh, "season_to_season": ss,
                                                             "n_eligible": int(len(full)), "n_listed": int(len(lst))},
                                                            indent=1, default=float), encoding="utf-8")
    print(f"top-CB threshold {T:.3f} yds/coverage snap; split-half r {sh.get('r', float('nan')):+.3f} p {sh.get('p', float('nan')):.4f} "
          f"tau2 {sh.get('tau2', float('nan')):+.5f}; s2s {ss.get('r', float('nan')):+.3f}; eligible {len(full)}; listed {len(lst)} -> {FROZEN_CB.name}")


def d2_evaluate(s, q, rng) -> dict:
    sel_info = json.loads((P.CACHE / "familyD_select.json").read_text(encoding="utf-8"))
    T = sel_info["T"]
    gt = gap_table(s, q, T)
    fn = P.stat_fn("play", "top")
    full = P.eligible_full(gt[gt.season.isin(P.SEL)], fn, "WR", "play")
    f = P.shrink(full, sel_info["split_half"].get("tau2"))
    frozen = pd.read_csv(FROZEN_CB)
    recomputed = set(f[f.post_p >= 0.80].assign(a=lambda t: t.dev.abs()).sort_values("a", ascending=False).head(20).index)
    assert recomputed == set(frozen.key), "the frozen CB list does not reproduce"
    out = {"T": T, "split_half_2022_24": sel_info["split_half"], "season_to_season_2022_24": sel_info["season_to_season"],
           "n_listed": int(len(frozen)), "n_eligible": int(len(full))}
    if frozen.empty:
        out["p"] = 1.0
        return out
    obs = fn(gt[gt.season >= P.TEST])
    obs = obs[obs.small >= 30]
    common = float(f.common.iloc[0])
    j = obs.join(f[["shrunk"]], how="inner")
    j["w"] = 1 / j.se2.clip(lower=1e-6)
    j["e0"] = j.w * (j.est - common) ** 2
    j["e2"] = j.w * (j.est - j.shrunk) ** 2
    L = j[j.index.isin(frozen.key)]
    pool = j[~j.index.isin(frozen.key)]
    out.update(n_test=int(len(L)), common=common)
    if L.empty:
        out["p"] = 1.0
        return out
    delta = float((L.e0.sum() - L.e2.sum()) / L.w.sum())
    arr = L[["w", "e0", "e2"]].to_numpy()
    boot = np.array([(lambda a: (a[1] - a[2]) / a[0])(arr[rng.integers(0, len(arr), len(arr))].sum(0)) for _ in range(P.NBOOT)])
    q5 = pd.qcut(f.vol.rank(method="first"), 5, labels=False)
    need = q5.reindex(L.index).value_counts().to_dict()
    byq = {k: pool.index[q5.reindex(pool.index).values == k].to_numpy() for k in range(5)}
    rand = []
    if len(pool) >= len(L):
        for _ in range(P.NRAND):
            pick = []
            for k, cnt in need.items():
                src = byq.get(int(k), pool.index.to_numpy())
                src = src if len(src) >= cnt else pool.index.to_numpy()
                pick.extend(rng.choice(src, int(cnt), replace=False))
            a = pool.loc[pick, ["w", "e0", "e2"]].sum()
            rand.append((a.e0 - a.e2) / a.w)
    out.update(delta=delta, delta_pct=float(100 * delta / (L.e0.sum() / L.w.sum())), p=float((1 + np.sum(boot <= 0)) / (1 + len(boot))),
               random_pct=float(np.mean(np.array(rand) < delta)) if rand else None,
               players=[{"name": frozen.set_index("key").name.get(k, k), "frozen_gap": float(r.shrunk), "obs_gap_2025_26": float(r.est),
                         "obs_se": float(math.sqrt(r.se2)), "routes_vs_top": float(r.small)} for k, r in L.iterrows()])
    return out


# ============================================================================= D3
def d3(sh: pd.DataFrame, g: pd.DataFrame, rng) -> dict:
    d = sh[sh.season.isin(TEST_SEASONS)].sort_values(["rcv_id", "def_id", "season", "week"])
    pairs = []
    for (r, c), t in d.groupby(["rcv_id", "def_id"]):
        if len(t) < 2:
            continue
        t = t.reset_index(drop=True)
        for i in range(len(t) - 1):
            pairs.append((r, c, t.season[i], t.week[i], t.res[i], t.total_routes[i], t.season[i + 1], t.week[i + 1],
                          t.res[i + 1], t.total_routes[i + 1]))
    if len(pairs) < 10:
        return {"n_pairs": len(pairs), "p": 1.0}
    m = pd.DataFrame(pairs, columns=["rcv", "cb", "s1", "w1", "r1", "n1", "s2", "w2", "r2", "n2"])
    meet = set(zip(d.rcv_id, d.def_id, d.season, d.week))
    gg = g[g.season.isin(TEST_SEASONS) & (g.routes >= MIN_ROUTES)]
    by = {k: t for k, t in gg.groupby(["rcv_id", "season"])}
    pools, keep = [], []
    for i, x in m.iterrows():
        t = by.get((x.rcv, x.s2))
        if t is None:
            continue
        ok = [(rr, nn) for wk, rr, nn in zip(t.week, t.res, t.routes)
              if (x.rcv, x.cb, x.s2, wk) not in meet and not (x.s1 == x.s2 and wk == x.w1) and wk != x.w2]
        if ok:
            pools.append(np.array(ok, float))
            keep.append(i)
    m = m.loc[keep].reset_index(drop=True)
    w = 2 / (1 / m.n1 + 1 / m.n2)
    r_obs = P._wcorr(m.r1.to_numpy(), m.r2.to_numpy(), w.to_numpy())[0]
    null = np.empty(2000)
    for k in range(2000):
        pick = np.array([pl[rng.integers(0, len(pl))] for pl in pools])
        wn = 2 / (1 / m.n1.to_numpy() + 1 / pick[:, 1])
        null[k] = P._wcorr(m.r1.to_numpy(), pick[:, 0], wn)[0]
    return {"n_pairs": int(len(m)), "n_wr_cb": int(m[["rcv", "cb"]].drop_duplicates().shape[0]), "r": float(r_obs),
            "null_mean": float(null.mean()), "null_sd": float(null.std()), "p": float((1 + np.sum(null >= r_obs)) / 2001)}


# ============================================================================= D4
def d4(q: pd.DataFrame, rng) -> dict:
    d = q[q.season.isin(TEST_SEASONS) & q.pos.isin(CBPOS)]
    d = d.assign(h=np.where(d.week % 2 == 1, "o", "e"))
    a = d.groupby(["def_id", "season", "h"]).agg(n=("snaps", "sum"), y=("yds", "sum"), g=("snaps", "size")).unstack("h")
    a = a.dropna()
    a = a[(a[("n", "o")] >= MIN_HALF_SNAPS) & (a[("n", "e")] >= MIN_HALF_SNAPS)]
    o, e = (a[("y", "o")] / a[("n", "o")]).to_numpy(), (a[("y", "e")] / a[("n", "e")]).to_numpy()
    no, ne = a[("n", "o")].to_numpy(float), a[("n", "e")].to_numpy(float)
    w = 2 / (1 / no + 1 / ne)
    r, cov = P._wcorr(o, e, w)
    null = np.array([P._wcorr(o, e[pi], 2 / (1 / no + 1 / ne[pi]))[0] for pi in (rng.permutation(len(o)) for _ in range(2000))])
    # sampling variance of a half's yards per snap, from the per-game spread (yards per snap per game ~ c / snaps)
    gm = d[d.snaps >= 10]
    c_snap = float(np.average((gm.yds / gm.snaps - (gm.yds.sum() / gm.snaps.sum())) ** 2 * gm.snaps, weights=gm.snaps))
    t2 = float(cov)
    snaps_game = float(gm.snaps.median())
    rel = (lambda n: t2 / (t2 + c_snap / (n * snaps_game))) if t2 > 0 else (lambda n: 0.0)
    return {"n_cb_seasons": int(len(o)), "r": float(r), "p": float((1 + np.sum(null >= r)) / 2001), "tau2": t2,
            "tau": math.sqrt(t2) if t2 > 0 else 0.0, "rel_1season": rel(16), "rel_3seasons": rel(48),
            "games_r50": (c_snap / snaps_game) / t2 if t2 > 0 else math.inf,
            "games_r70": (c_snap / snaps_game) / t2 * (0.7 / 0.3) if t2 > 0 else math.inf, "snaps_per_game": snaps_game}


# ============================================================================= run
def _ci(x: dict, nd=3) -> str:
    return f"{x['est']:+.{nd}f} [{x['lo']:+.{nd}f}, {x['hi']:+.{nd}f}]"


def evaluate() -> None:
    s, c = load()
    q, T = cb_quality(c)
    g = wr_games(s)
    sh = shadow_games(s, q, g)
    feats = P.build()["feats"]
    rng = np.random.default_rng(P.SEED + 21)
    r1, r2, r3, r4 = d1(sh, feats, rng), d2_evaluate(s, q, rng), d3(sh, g, rng), d4(q, rng)
    ps = [r1["p"], r2.get("p", 1.0), r3.get("p", 1.0), r4["p"]]
    holm = P.holm(ps)
    passed = [h < 0.05 and ok for h, ok in zip(holm, [r1["est"] > 0, (r2.get("delta") or -1) > 0, r3.get("r", -1) > r3.get("null_mean", 0), r4["r"] > 0])]
    # agreement of the shadow-index production with the Data Suite weekly WR tables (2022-2024)
    wt = P.wrte_rows()
    wt = wt[(wt.pos == "WR") & wt.season.isin(P.SEL)]
    nm = s[s.rcv_pos == "WR"].drop_duplicates("rcv_id").set_index("rcv_id").rcv_name.map(P.normalize_name)
    gg = g[g.season.isin(P.SEL)].assign(nk=lambda t: t.rcv_id.map(nm))
    agree = gg.merge(wt.assign(nk=wt.name.map(P.normalize_name)), left_on=["nk", "season", "week"], right_on=["nk", "season", "week"])
    agree_r = (float(agree[["routes", "w"]].corr().iloc[0, 1]), float(agree[["yds", "ysum"]].corr().iloc[0, 1]), int(len(agree)))
    L = ["Data: the shadow index (every receiver x defender pair per game, 144,548 rows 2021 - 2026 wk 13; the pairs "
         "partition a receiver's routes by the defender aligned across from him, with his targets and yards on those "
         "routes) and the cornerbacks table (20,296 defender-games: coverage snaps, targets and yards allowed), pulled "
         "2026-12-08 through Claude in Chrome. Checks: per defender-game, primary-coverage targets and yards in the "
         "shadow index correlate +0.96 / +0.94 with the cornerbacks table; per WR-game, routes and yards correlate "
         f"{agree_r[0]:+.2f} / {agree_r[1]:+.2f} with the weekly receiving tables ({agree_r[2]:,} WR-games, 2022-2024).", "",
         "Definitions fixed before any outcome was examined: a **shadow game** = a WR with 15+ routes and a CB/DB "
         "across from him on 50%+ of his routes; **CB quality** = yards allowed per coverage snap over his previous 16 "
         "games, shrunk to the league mean (3-game prior), z-scored on 2022-2024; a **top CB** = best third of that "
         f"pre-game number among 2022-2024 CB/DB games with 20+ coverage snaps (<= {T:.3f} yards per coverage snap); the "
         "WR baseline = his previous 16 games' yards per route, shrunk with a 150-route prior.", "",
         "| # | Test | Result | p | Holm p | Pass |", "|---|---|---|---|---|---|"]
    L.append(f"| D1 | Shadow CB's pre-game quality -> the WR's yards per route vs his baseline, 2022-2026 ({r1['n']:,} shadow games, "
             f"{r1['receivers']} WRs, {r1['cbs']} CBs) | slope {_ci(r1, 4)} YPRR per 1 SD worse CB = {r1['per_game']:+.2f} yards a game "
             f"at {r1['routes_med']:.0f} routes (95% upper end {r1['per_game_hi']:+.2f}) | {r1['p']:.4f} | {holm[0]:.3f} | {'**yes**' if passed[0] else 'no'} |")
    if r2.get("n_test"):
        L.append(f"| D2 | Frozen list of WRs with a gap against top CBs ({r2['n_listed']} listed on 2022-2024, {r2['n_test']} with 30+ "
                 f"routes vs top CBs in 2025-2026): own gap vs the common gap at predicting the 2025-2026 gap | Delta {r2['delta']:+.4f} "
                 f"({r2['delta_pct']:+.1f}% of the common-gap error); beat {100 * (r2.get('random_pct') or 0):.0f}% of random sets | "
                 f"{r2['p']:.4f} | {holm[1]:.3f} | {'**yes**' if passed[1] else 'no'} |")
    else:
        L.append(f"| D2 | Frozen list of WRs with a gap against top CBs | {r2['n_listed']} listed (tau^2 from 2022-2024 split halves "
                 f"{r2['split_half_2022_24'].get('tau2', float('nan')):+.4f}); nothing to test | - | {holm[1]:.3f} | no |")
    L.append(f"| D3 | Repeat shadow meetings ({r3.get('n_pairs', 0)} consecutive meetings, {r3.get('n_wr_cb', 0)} WR x CB pairs): "
             f"residual correlation vs a random other game of the same WR | r {r3.get('r', float('nan')):+.3f} vs null "
             f"{r3.get('null_mean', float('nan')):+.3f} (SD {r3.get('null_sd', float('nan')):.3f}) | {r3.get('p', 1.0):.4f} | {holm[2]:.3f} | "
             f"{'**yes**' if passed[2] else 'no'} |")
    L.append(f"| D4 | CB yards per coverage snap, odd vs even weeks ({r4['n_cb_seasons']} CB-seasons, {MIN_HALF_SNAPS}+ snaps a half) | "
             f"r {r4['r']:+.3f}; tau {r4['tau']:.3f} yds/snap; reliability {r4['rel_1season']:.2f} after a season, "
             f"{r4['rel_3seasons']:.2f} after three; games for .5 / .7: {r4['games_r50']:.0f} / {r4['games_r70']:.0f} | {r4['p']:.4f} | "
             f"{holm[3]:.3f} | {'**yes**' if passed[3] else 'no'} |")
    L += ["", "D1 diagnostics (not decision tests):", ""]
    for k, v in r1.items():
        if k.startswith("diag"):
            L.append(f"- {k[5:]}: {_ci(v, 4)} YPRR per 1 SD ({v['n']:,} games)")
    sh2 = r2.get("split_half_2022_24") or {}
    L += ["", f"D2 selection (2022-2024): split-half r {sh2.get('r', float('nan')):+.3f} (p {sh2.get('p', float('nan')):.3f}) across "
              f"{sh2.get('n_players', 0)} WRs, season-to-season r {(r2.get('season_to_season_2022_24') or {}).get('r', float('nan')):+.3f}; "
              f"{r2.get('n_eligible', 0)} eligible, {r2['n_listed']} listed (`player_sensitivity_frozen_cb.csv`, committed before 2025-2026 "
              "was read)."]
    if r2.get("players"):
        L += ["", "| Listed WR | Frozen gap (YPRR vs top CBs minus others) | 2025-2026 observed gap (SE) | Routes vs top CBs, 2025-2026 |",
              "|---|---|---|---|"]
        for x in sorted(r2["players"], key=lambda z: z["frozen_gap"]):
            L.append(f"| {x['name']} | {x['frozen_gap']:+.2f} | {x['obs_gap_2025_26']:+.2f} ({x['obs_se']:.2f}) | {x['routes_vs_top']:.0f} |")
    res = {"familyD": f"{sum(passed)} of 4", "familyD_text": "\n".join(L), "familyD_raw": {"D1": r1, "D2": r2, "D3": r3, "D4": r4,
                                                                                         "holm": holm, "passed": passed}}
    OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "select":
        d2_select()
    elif mode == "evaluate":
        evaluate()
    else:
        print(__doc__)
