"""Full outcome distributions for player props, given the app's projected mean (step 2 of the 2026-12-02 plan).

The screens treat a prop's outcome as a bell curve around the projection (plus the median rescale of v5). Props are yes/no bets on lumpy,
lopsided outcomes, so this fits the shape directly (distributional regression in the GAMLSS sense: Rigby & Stasinopoulos 2005):

  receptions    negative binomial with variance (1 + delta) x mean (2026: about 1.4 x the mean at every projection level)
  rec / rush yds  a hurdle: P(0 or less) from a logistic in log(projection), then a gamma for positive games whose shape moves with the
                  projection (low projections: more zero games and a longer tail)
  both          mean = exp(a + b log(projection)), so a projection that runs high or low as a whole is corrected

Fitted by maximum likelihood on graded lines (actual outcome vs the logged projection). Local only (needs SciPy).

Tested 2026-12-02 (research/ds_projection_tests/outcome_dist_test.py, README round 5): NOT shipped. Alone it gets the average right but is
overconfident, because it ignores what the line knows (log loss 717.8 vs the app's normal curve 701.2 and the book's 689.7); added to the
Recommended Bets calibration it changes nothing (-0.05 [-1.20, +1.04] x1000).
"""
from __future__ import annotations

import math

import numpy as np

MARKETS = ("receptions", "rec yds", "rush yds")


def _mean(theta, proj):
    return np.exp(theta[0] + theta[1] * np.log(np.clip(proj, 0.05, None)))


def _nll(theta, market, proj, y):
    from scipy import stats
    mu = _mean(theta, proj)
    if market == "receptions":
        delta = math.exp(theta[2])
        n, p = mu / delta, 1 / (1 + delta)
        return -stats.nbinom.logpmf(np.clip(np.round(y), 0, None).astype(int), n, p).sum()
    lp = np.log(np.clip(proj, 0.05, None))
    pi = 1 / (1 + np.exp(-(theta[2] + theta[3] * lp)))
    k = np.exp(theta[4] + theta[5] * lp)
    pos = y > 0
    mplus = mu / (1 - pi)
    ll = np.log(pi[~pos] + 1e-12).sum()
    ll += (np.log(1 - pi[pos] + 1e-12) + stats.gamma.logpdf(y[pos], k[pos], scale=mplus[pos] / k[pos])).sum()
    return -ll


def fit(market: str, proj, y) -> dict:
    """Maximum-likelihood parameters for one market from projections and actual outcomes."""
    from scipy.optimize import minimize
    proj, y = np.asarray(proj, float), np.asarray(y, float)
    ok = np.isfinite(proj) & np.isfinite(y)
    proj, y = proj[ok], y[ok]
    x0 = [0.0, 1.0, math.log(0.4)] if market == "receptions" else [0.0, 1.0, 1.0, -0.8, 0.0, 0.2]
    r = minimize(_nll, x0, args=(market, proj, y), method="Nelder-Mead", options={"maxiter": 6000, "xatol": 1e-6, "fatol": 1e-6})
    return {"market": market, "theta": [float(t) for t in r.x], "n": int(len(y)), "nll": float(r.fun)}


def p_under(params: dict, proj, line):
    """P(outcome < line) for half-point lines, element-wise."""
    from scipy import stats
    theta = params["theta"]
    proj, line = np.asarray(proj, float), np.asarray(line, float)
    mu = _mean(theta, proj)
    if params["market"] == "receptions":
        delta = math.exp(theta[2])
        return stats.nbinom.cdf(np.floor(line), mu / delta, 1 / (1 + delta))
    lp = np.log(np.clip(proj, 0.05, None))
    pi = 1 / (1 + np.exp(-(theta[2] + theta[3] * lp)))
    k = np.exp(theta[4] + theta[5] * lp)
    mplus = mu / (1 - pi)
    return np.where(line <= 0, 0.0, pi + (1 - pi) * stats.gamma.cdf(line, k, scale=mplus / k))


def fit_all(df) -> dict:
    """{market: params} from a frame with columns market, proj, actual."""
    return {m: fit(m, g["proj"], g["actual"]) for m, g in df.groupby("market") if m in MARKETS and len(g) >= 100}
