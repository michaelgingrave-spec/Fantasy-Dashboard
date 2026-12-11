"""Recommended bets: score every DraftKings player prop with the audited rule, keep the ones that clear it, and build the weekend tickets.

    python -m dfs.best_bets                  # the current week: pull ten books' lines (1 credit per market per game), score, pick, save
    python -m dfs.best_bets 13 --no-pull     # re-score the last saved pull without buying anything
    python -m dfs.best_bets 13 --floor=5000  # never let the Odds API balance fall below this (default 5,000)
    python -m dfs.best_bets --grade 13       # after the week: grade the singles, the tickets, the forward-check rows and the WR2 picks
                                             # (re-downloads the season's box scores + snap counts first; --no-refresh skips that)
    python -m dfs.best_bets 13 --wr2         # free: log the WR2-vs-defense tracking picks (dfs/wr2_watch.py) from the saved pull, nothing else

Writes data/dfs/props/best_bets_week{N}.json, which the "Recommended Bets" screen (dfs/best_bets_view.py) reads. The rule and the calibration come from
data/dfs/props/best_bets_model.json, written by `python -m matchup_model.opp.best_bets_study` (the audit; its findings are in
matchup_model/best_bets_report.md). Nothing here needs scikit-learn, and the screen only uses the light helpers at the top (loading saved weeks,
parlay arithmetic, the live record), so the deployed app needs no Odds API key.

The rule (see the report): UNDER only, in receptions / receiving yards / rushing yards, DraftKings under price -149 to -105, and the app's
projection (median) below DraftKings' line by 0 to 0.5 outcome SDs. Recent form, the matchup, the game environment and injuries are shown per bet
as context; none of them improved on the closing price out of sample, so they do not move the probability. Bets are on DraftKings; the other
nine books (same credits) give the consensus shown beside each bet, and the game forecast gives the weather flag. Neither moves the win chance:
both are forward checks registered in FORWARD (the 2026-12-02 research, matchup_model/research/ds_projection_tests/README.md rounds 4-5).
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

from dfs.config import DATA

PROPS_DIR = DATA / "props"
MODEL_PATH = PROPS_DIR / "best_bets_model.json"
PULL_DIR = DATA / ".cache" / "best_bets"            # raw Odds API payloads of each pull (git-ignored), so a re-score never buys twice
DEFAULT_FLOOR = 5_000
PULL_MARKETS = ["player_receptions", "player_reception_yds", "player_rush_yds"]
TIERS = ((0.61, "A"), (0.58, "B"), (0.0, "C"))

# Live tracking and the forward checks, registered 2026-12-02 before any week-13 result (README round 5).
FORWARD_START_WEEK = 13
FORWARD = {
    "live": "Every recommended single from week 13 on, graded, with 95% ranges that stay valid however often they are checked "
            "(confidence sequences). Confirmed if the return's range is above 0; pause the rule and re-audit if it is below 0; "
            "the 55% bar is met when the win rate's range is above 55%.",
    "weather": "Receiving UNDERs (rec yds, receptions) inside the rule's price part, in outdoor games whose last forecast saved before "
               "kickoff (at the pull; re-checked hourly 10 AM-2 PM ET on Sundays) is windy (12.6+ mph average over the game window) or wet "
               "(0.05+ in), against the rest; weeks 13-18. Passes if their edge over the price beats the rest's by 3+ pts with a 95% "
               "interval (games resampled) above 0.",
    "consensus": "Rule price-part UNDERs where the other books (moved to DraftKings' number) give the UNDER a higher chance than DraftKings' "
                 "own price, against the rest; weeks 13-18. Same bar as the weather check.",
    # registered 2026-12-05 (dfs/wr2_watch.py; research matchup_model/research/defense_wr_rank_report.md + defense_wr_dk_check.md)
    "wr2": "Defenses vs the WR2, tracked from the week-13 Sunday games on, separately from the recommended singles: UNDER on a team's WR2 "
           "(its second-highest DraftKings receiving-yards line among WRs) when the defense has held 65%+ of WR2s under that market's line "
           "this season (5+ games), OVER when 35% or fewer. Graded at DraftKings' price with the same always-valid ranges as the live record: "
           "worth adding to the rule (after the usual all-lines log-loss test) only if the return's range clears 0; dropped if it falls "
           "below 0. Secondary, registered the same day from the alignment check (matchup_model/research/defense_wr2_alignment.md): the "
           "picks on slot WR2s (50%+ of routes from the slot this season) should beat those on outside WR2s, whose OVERs were about "
           "break-even; decided after week 18 by the gap in return between the two.",
}
CS_ALPHA = 0.05
CS_PLAN_N = 500             # the bet count the always-valid range is tuned to be tightest at (about a season and a half of singles)
PLAN_DECIMAL = 1.885        # a -113 price, the rule's typical one: a bet's return ranges over 1.885 units (-1 to +0.885)
SAME_GAME_CORR = 0.03       # results of bets in one game after the price: +0.019 same team, +0.009 opposite teams (2025-26), rounded up


def week_path(week: int) -> Path:
    return PROPS_DIR / f"best_bets_week{int(week)}.json"


def load_week(week: int) -> dict | None:
    p = week_path(week)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def saved_weeks() -> list[int]:
    out = []
    for p in PROPS_DIR.glob("best_bets_week*.json"):
        try:
            out.append(int(p.stem.replace("best_bets_week", "")))
        except ValueError:
            continue
    return sorted(out)


# ------------------------------------------------------------------ prices
def american_to_decimal(price: float) -> float:
    price = float(price)
    return 1 + price / 100 if price > 0 else 1 + 100 / -price


def decimal_to_american(dec: float) -> int:
    return int(round((dec - 1) * 100)) if dec >= 2.0 else int(round(-100 / (dec - 1)))


def implied(price: float) -> float:
    return 1 / american_to_decimal(price)


def no_vig_under(over_price: float, under_price: float) -> float:
    po, pu = implied(over_price), implied(under_price)
    return pu / (po + pu)


def tier(p: float) -> str:
    return next(lbl for thr, lbl in TIERS if p >= thr)


# ------------------------------------------------------------------ the model (rule + calibration)
def load_model(path: Path = MODEL_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_big_dog(spread_fav: float | None, rule: dict) -> bool:
    """The player's team is an underdog by at least -rule['dog_spread'] points (spread_fav < 0 = underdog; None = unknown = no)."""
    return ("dog_spread" in rule and spread_fav is not None and spread_fav == spread_fav and float(spread_fav) <= rule["dog_spread"])


def in_price_part(market: str, under_price: float | None, rule: dict, line: float | None = None, vac_tgt: float | None = None) -> bool:
    """The rule without the projection: market, DraftKings' price window, the line limits and the teammates-out limit. This is the
    population of the forward checks (and of the audit's price-only rows)."""
    if market not in rule["markets"] or under_price is None:
        return False
    if line is not None:
        if market in rule.get("min_line", {}) and float(line) < rule["min_line"][market]:
            return False
        if market in rule.get("max_line", {}) and float(line) > rule["max_line"][market]:
            return False
    cap = rule.get("max_vac_tgt", {}).get(market)
    if cap is not None and vac_tgt is not None and vac_tgt == vac_tgt and float(vac_tgt) > cap:
        return False
    return rule["price_lo"] <= float(under_price) <= rule["price_hi"]


def in_rule(market: str, under_price: float, z_model: float | None, rule: dict, line: float | None = None,
            vac_tgt: float | None = None, spread_fav: float | None = None) -> bool:
    """`vac_tgt`: the share of the team's targets that teammates listed Out / Doubtful take with them (None = unknown, treated as nobody out).
    `spread_fav`: the player's team's point spread, positive = favored; a big underdog does not need the projection to agree (it still needs one)."""
    if z_model is None or z_model != z_model or not in_price_part(market, under_price, rule, line=line, vac_tgt=vac_tgt):
        return False
    return rule["z_lo"] <= float(z_model) < rule["z_hi"] or is_big_dog(spread_fav, rule)


def p_under(p_market: float, z_model: float | None, market: str, coef: dict, big_dog: bool = False) -> float:
    """The calibrated chance the UNDER wins: the DraftKings no-vig probability, plus the UNDER tilt, the projection's agreement and the
    big-underdog lift, as fitted in the study."""
    p = min(max(float(p_market), 0.02), 0.98)
    agree = 1.0 if (z_model is not None and z_model == z_model and -0.5 <= z_model < 0) else 0.0
    strong = 1.0 if (z_model is not None and z_model == z_model and z_model < -0.5) else 0.0
    s = (coef["const"] + coef["x_mkt"] * math.log(p / (1 - p)) + coef["agree"] * agree + coef["strong_under"] * strong
         + coef["m_rec"] * (market == "receptions") + coef["m_rush"] * (market == "rush yds") + coef.get("big_dog", 0.0) * float(big_dog))
    return 1 / (1 + math.exp(-s))


def consensus_under(dk_point: float, others: list[tuple[str, float, float, float]], sigma: float) -> dict:
    """What the other books say about DraftKings' UNDER: each book's no-vig chance at its own main line, moved to DraftKings' number with a
    normal step of the outcome SD, averaged on the log-odds scale (Kaunitz, Zhong & Kreiner 2017 bet against such a consensus). `others`:
    (book, point, over price, under price). Pinnacle, the sharpest book, is also given on its own. Context only: at the close it did not
    predict results better than DraftKings' own price (2026 weeks 6-12, README round 5)."""
    from statistics import NormalDist
    nd = NormalDist()
    los, pin = [], None
    for book, point, op, up in others:
        p = min(max(no_vig_under(op, up), 1e-6), 1 - 1e-6)
        q = min(max(nd.cdf(nd.inv_cdf(p) + (float(dk_point) - float(point)) / sigma), 1e-4), 1 - 1e-4)
        los.append(math.log(q / (1 - q)))
        if book == "pinnacle":
            pin = q
    if not los:
        return {"p_cons": None, "n_books": 0, "p_pin": None}
    m = sum(los) / len(los)
    return {"p_cons": 1 / (1 + math.exp(-m)), "n_books": len(los), "p_pin": pin}


# ------------------------------------------------------------------ live tracking (light: reads the saved week files only)
def _rho(plan_v: float, alpha: float) -> float:
    """The normal mixture's tuning constant that makes the range tightest when the summed variance reaches `plan_v` (fixed point of the
    first-order condition; about 0.12 x plan_v at alpha = 0.05)."""
    r = 0.12
    for _ in range(60):
        r = 1 / (math.log((1 + r) / r) - 2 * math.log(alpha))
    return r * plan_v


def confidence_sequence(xs: list[float], ranges: list[float], plan_range: float, groups: list | None = None, corr: float = 0.0,
                        alpha: float = CS_ALPHA, plan_n: int = CS_PLAN_N) -> dict:
    """The mean of bounded outcomes with a range that holds with probability 1 - alpha at every look at once: a confidence sequence
    (Robbins' normal mixture; Howard, Ramdas, McAuliffe & Sekhon 2021, Annals of Statistics). Checking a live record every week with ordinary
    95% intervals finds a 'significant' streak far more than 5% of the time; this range does not, so it can be looked at as often as wanted.

    `ranges`: each outcome's max minus min, known before the game (a bounded outcome is sub-Gaussian with variance range^2 / 4). `groups` and
    `corr`: outcomes in one group (game) move together with this correlation, which widens the range. Tuned to be tightest at `plan_n`
    outcomes of `plan_range` each."""
    n = len(xs)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    sd = [r / 2 for r in ranges]
    v = sum(s * s for s in sd)
    if groups is not None and corr:
        by: dict = {}
        for s, g in zip(sd, groups):
            by.setdefault(g, []).append(s)
        v += corr * sum(sum(b) ** 2 - sum(s * s for s in b) for b in by.values())
    rho = _rho(plan_n * (plan_range / 2) ** 2, alpha)
    half = math.sqrt((v + rho) * math.log((v + rho) / (rho * alpha ** 2))) / n
    mean = sum(xs) / n
    return {"n": n, "mean": mean, "lo": mean - half, "hi": mean + half}


def _graded(weeks: list[int] | None, key: str, start_week: int) -> list[tuple[int, dict]]:
    out = []
    for w in (saved_weeks() if weeks is None else weeks):
        if w < start_week:
            continue
        d = load_week(w)
        for r in (d or {}).get(key) or []:
            if r.get("result") in ("win", "loss") and r.get("price") is not None:
                out.append((w, r))
    return out


def live_record(weeks: list[int] | None = None, start_week: int = FORWARD_START_WEEK) -> dict:
    """The recommended singles from `start_week` on that have been graded (pushes and voids left out): win rate and return per $1 at the DK
    price, each with its always-valid 95% range, the status under the rule registered in FORWARD['live'], and a row per week."""
    bets = _graded(weeks, "singles", start_week)
    if not bets:
        return {"n": 0, "weeks": []}
    win = [1.0 if r["result"] == "win" else 0.0 for _, r in bets]
    dec = [american_to_decimal(r["price"]) for _, r in bets]
    profit = [d - 1 if x else -1.0 for d, x in zip(dec, win)]
    games = [f"{w}|{r.get('game')}" for w, r in bets]
    cs_win = confidence_sequence(win, [1.0] * len(win), 1.0, games, SAME_GAME_CORR)
    cs_roi = confidence_sequence(profit, dec, PLAN_DECIMAL, games, SAME_GAME_CORR)
    if cs_roi["lo"] > 0:
        status = ("confirmed", "Confirmed: the return's always-valid range is above 0, so the rule beats DraftKings' prices.")
    elif cs_roi["hi"] < 0:
        status = ("stop", "Stop: the return's always-valid range is below 0. Pause the rule and re-run the audit.")
    else:
        status = ("open", "Not decided yet: the range still includes both a profit and a loss. Keep stakes flat and small; "
                          "a 10% edge usually takes 800+ bets to confirm.")
    if cs_win["lo"] > 0.55:
        bar = "met (the win rate's range is above 55%)"
    elif cs_win["hi"] < 0.55:
        bar = "missed (the win rate's range is below 55%)"
    else:
        bar = "not decided yet"
    per_week = []
    for w in sorted({w for w, _ in bets}):
        b = [(x, p) for (ww, _), x, p in zip(bets, win, profit) if ww == w]
        per_week.append({"Week": w, "Bets": len(b), "Won": int(sum(x for x, _ in b)), "Win %": round(100 * sum(x for x, _ in b) / len(b), 1),
                         "Units won (1 per bet)": round(sum(p for _, p in b), 2)})
    def at_book(r: dict) -> float:                       # profit of 1 unit at the book shown (FanDuel's number when it was better)
        b = r.get("bet")
        if isinstance(b, dict) and b.get("book") != "DraftKings" and b.get("result") in ("win", "loss", "push"):
            return {"win": american_to_decimal(b["price"]) - 1, "push": 0.0}.get(b["result"], -1.0)
        return american_to_decimal(r["price"]) - 1 if r["result"] == "win" else -1.0
    units_bet = round(sum(at_book(r) for _, r in bets), 2)
    n_fd = sum(1 for _, r in bets if isinstance(r.get("bet"), dict) and r["bet"].get("book") == "FanDuel")
    pm = [r.get("p_model") for _, r in bets if r.get("p_model") is not None]
    pk = [r.get("p_market") for _, r in bets if r.get("p_market") is not None]
    return {"n": len(bets), "wins": int(sum(win)), "units": round(sum(profit), 2), "units_bet": units_bet, "n_fanduel": n_fd,
            "win": cs_win, "roi": cs_roi, "status": status[0],
            "status_text": status[1], "bar55": bar, "expected_win": sum(pm) / len(pm) if pm else None,
            "fair_win": sum(pk) / len(pk) if pk else None, "weeks": per_week}


def forward_checks(weeks: list[int] | None = None, start_week: int = FORWARD_START_WEEK) -> list[dict]:
    """The registered forward checks (FORWARD['weather'], FORWARD['consensus']) on the graded price-part rows of each saved week: bets, win
    rate, the price's fair chance, the edge over it and the return at DraftKings. Descriptive; the pass / fail call is made after week 18
    with games resampled (README round 5)."""
    rows = [r for _, r in _graded(weeks, "tracked", start_week)]
    recv = lambda r: r["market"] in ("rec yds", "receptions")  # noqa: E731
    flagged = lambda r: bool(r.get("windy") or r.get("wet"))  # noqa: E731
    has_cons = lambda r: r.get("p_cons") is not None and r.get("p_market") is not None  # noqa: E731
    groups = [("Weather: receiving UNDERs, forecast windy or wet", lambda r: recv(r) and flagged(r)),
              ("Weather: receiving UNDERs, the rest", lambda r: recv(r) and not flagged(r)),
              ("Consensus: other books like the UNDER more than DK", lambda r: has_cons(r) and r["p_cons"] > r["p_market"]),
              ("Consensus: other books like it less or the same", lambda r: has_cons(r) and r["p_cons"] <= r["p_market"])]
    out = []
    for name, f in groups:
        g = [r for r in rows if f(r)]
        row = {"Check": name, "Bets": len(g)}
        if g:
            w = sum(r["result"] == "win" for r in g) / len(g)
            fair = sum(r["p_market"] for r in g) / len(g)
            roi = sum((american_to_decimal(r["price"]) - 1) if r["result"] == "win" else -1.0 for r in g) / len(g)
            row.update({"Win %": round(100 * w, 1), "Price's fair %": round(100 * fair, 1), "Edge (pts)": round(100 * (w - fair), 1),
                        "Return at DK %": round(100 * roi, 1)})
        out.append(row)
    return out


def wr2_record(weeks: list[int] | None = None, start_week: int = FORWARD_START_WEEK) -> dict:
    """The graded WR2-vs-defense tracking picks (FORWARD['wr2']) of every saved week: record and return at DraftKings' prices with the
    always-valid 95% range, by side, and a row per week. Pushes and voids left out."""
    bets = []
    for w in (saved_weeks() if weeks is None else weeks):
        if w < start_week:
            continue
        for p in ((load_week(w) or {}).get("wr2") or {}).get("picks") or []:
            if p.get("result") in ("win", "loss") and p.get("price") is not None:
                bets.append((w, p))
    if not bets:
        return {"n": 0, "weeks": [], "sides": [], "spots": []}
    win = [1.0 if p["result"] == "win" else 0.0 for _, p in bets]
    dec = [american_to_decimal(p["price"]) for _, p in bets]
    profit = [d - 1 if x else -1.0 for d, x in zip(dec, win)]
    cs = confidence_sequence(profit, dec, PLAN_DECIMAL, [f"{w}|{p.get('game')}" for w, p in bets], SAME_GAME_CORR)
    status = "confirmed" if cs["lo"] > 0 else ("stop" if cs["hi"] < 0 else "open")

    def summ(idx: list[int]) -> dict:
        return {"Bets": len(idx), "Won": int(sum(win[i] for i in idx)), "Win %": round(100 * sum(win[i] for i in idx) / len(idx), 1),
                "Units won (1 per bet)": round(sum(profit[i] for i in idx), 2)}
    sides = [{"Side": s.upper(), **summ([i for i, (_, p) in enumerate(bets) if p["side"] == s])}
             for s in ("under", "over") if any(p["side"] == s for _, p in bets)]
    spots = [{"Lines up": s, **summ([i for i, (_, p) in enumerate(bets) if p.get("spot") == s])}
             for s in ("slot", "outside") if any(p.get("spot") == s for _, p in bets)]
    per_week = [{"Week": w, **summ([i for i, (ww, _) in enumerate(bets) if ww == w])} for w in sorted({w for w, _ in bets})]
    return {"n": len(bets), "wins": int(sum(win)), "units": round(sum(profit), 2), "roi": cs, "status": status, "sides": sides,
            "spots": spots, "weeks": per_week}


# ------------------------------------------------------------------ parlays
def legs_from_records(records: list[dict]) -> list[dict]:
    """Legs usable in a parlay (a price, a model probability and a game), best expected value first."""
    legs = [dict(r) for r in records if r.get("price") is not None and r.get("p_model") is not None and r.get("game")]
    for l in legs:
        l["decimal"] = american_to_decimal(l["price"])
        l["ev"] = l["p_model"] * l["decimal"] - 1
    return sorted(legs, key=lambda l: (-l["ev"], -l["p_model"]))


def ticket(legs: list[dict]) -> dict:
    dec = math.prod(l["decimal"] for l in legs)
    p = math.prod(l["p_model"] for l in legs)
    return {"legs": legs, "decimal": round(dec, 4), "american": decimal_to_american(dec), "p_model": p, "p_implied": 1 / dec, "ev": p * dec - 1}


OBJECTIVES = {
    "chance": "highest hit chance",
    "value": "best expected return (cash bet: the stake comes back on a win)",
    "bonus": "best expected winnings (bonus bet: only the winnings are paid)",
}


def _rank_key(objective: str, tgt: float):
    near = lambda t: abs(math.log(t["decimal"] / tgt))  # noqa: E731
    if objective == "value":
        return lambda t: (-t["ev"], near(t))
    if objective == "bonus":
        return lambda t: (-(t["p_model"] * (t["decimal"] - 1)), near(t))
    return lambda t: (-t["p_model"], near(t))


def build_parlays(pool: list[dict], target_american: int, tol: float = 0.20, max_legs: int = 8, top: int = 3,
                  min_legs: int = 1, objective: str = "chance", step: float = 0.001) -> list[dict]:
    """Combinations of pool legs whose DraftKings price lands within +-`tol` (relative, on the decimal payout) of `target_american`, at most one
    leg per game (so one per player), ranked by `objective` (see OBJECTIVES; the default is the highest model hit chance). Legs on different
    games are priced by the book as a plain product of their prices, which is what this computes.

    Exact search: dynamic programming over the games on the log of the payout (in steps of `step`, 0.1%), keeping for every leg count and payout
    the most likely combination, so the best ticket by any of the three objectives is found, not just a good one (the beam search this replaced
    missed better tickets, 2026-12-02). Fast for any pool the screen allows (80 legs, 12 legs per ticket, +100000)."""
    import numpy as np
    legs = [l for l in pool if l.get("decimal", 0) > 1.0 and (l.get("p_model") or 0) > 0 and l.get("game")]
    if not legs or max_legs < 1:
        return []
    tgt = american_to_decimal(target_american)
    lo, hi = math.log(tgt * (1 - tol)), math.log(tgt * (1 + tol))
    if hi <= 0:
        return []
    K = int(max_legs)
    slack = K * step / 2                              # the most the rounded payouts can drift from the exact one
    B = int(math.ceil((hi + slack) / step)) + 1
    by_game: dict = {}
    for i, l in enumerate(legs):
        by_game.setdefault(l["game"], []).append(i)
    lb = [int(round(math.log(l["decimal"]) / step)) for l in legs]
    lp = [math.log(l["p_model"]) for l in legs]
    best = np.full((K + 1, B), -np.inf)               # best[k, b]: highest log hit chance with k legs and a log payout of b steps
    best[0, 0] = 0.0
    choices = []
    for idx in by_game.values():
        new = best.copy()
        pick = np.full((K + 1, B), -1, dtype=np.int32)
        for i in idx:                                 # each leg of this game extends the states from before this game: one leg per game
            d = lb[i]
            if d >= B:
                continue
            cand = np.full((K + 1, B), -np.inf)
            cand[1:, d:] = best[:-1, :B - d] + lp[i]
            m = cand > new
            new[m] = cand[m]
            pick[m] = i
        best = new
        choices.append(pick)

    def rebuild(k: int, b: int) -> tuple:
        out = []
        for pick in reversed(choices):
            i = int(pick[k, b])
            if i >= 0:
                out.append(i)
                k, b = k - 1, b - lb[i]
        return tuple(sorted(out))

    b_lo = max(0, int(math.floor((lo - slack) / step)))
    found: dict[tuple, dict] = {}
    for k in range(max(1, int(min_legs)), K + 1):
        for b in np.nonzero(np.isfinite(best[k, b_lo:]))[0] + b_lo:
            idx = rebuild(k, int(b))
            if idx in found:
                continue
            t = ticket([legs[i] for i in idx])
            if lo - 1e-9 <= math.log(t["decimal"]) <= hi + 1e-9:
                found[idx] = t
    out = sorted(found.values(), key=_rank_key(objective, tgt))
    kept: list[dict] = []
    for t in out:                                   # options that differ by at least two legs from every better one already kept
        ids = {(l["player"], l["market"]) for l in t["legs"]}
        if all(len(ids ^ {(l["player"], l["market"]) for l in k["legs"]}) >= 2 for k in kept):
            kept.append(t)
        if len(kept) >= top:
            break
    return kept


def _num(x):
    """None for a missing value or a NaN (a row that went through a DataFrame)."""
    return None if x is None or (isinstance(x, float) and x != x) else x


def bet_at(r: dict, rule: dict) -> dict:
    """Where to place a recommended UNDER single: FanDuel when it has DraftKings' number at a better price, or a higher number at a price
    inside the rule's window; DraftKings otherwise. On the rule's bets this added +0.5 to +1.1 points of return per bet at the 2025 and 2026
    closing lines and +1.0 at Wednesday's, every interval above 0 (matchup_model/research/how_to_bet_report.md, bet_timing_report.md)."""
    fl, fu = _num(r.get("fd_line")), _num(r.get("fd_under_price"))
    if fl is not None and fu is not None:
        fl, fu = float(fl), int(fu)
        if (fl == float(r["line"]) and american_to_decimal(fu) > american_to_decimal(r["price"])) or \
                (fl > float(r["line"]) and rule["price_lo"] <= fu <= rule["price_hi"]):
            return {"book": "FanDuel", "line": fl, "price": fu}
    return {"book": "DraftKings", "line": float(r["line"]), "price": int(r["price"])}


def best_single(pool: list[dict]) -> dict | None:
    """The single highest-confidence bet: the highest model probability among legs with a positive expected value at their price."""
    cands = [l for l in pool if l.get("ev", -1) > 0]
    if not cands:
        return None
    return ticket([max(cands, key=lambda l: (l["p_model"], l["ev"]))])


# ------------------------------------------------------------------ the weekly pipeline (local only: needs the Odds API key and nflverse data)
def _week_events(season: int, week: int) -> list[dict]:
    from dfs import props
    from matchup_model.opp import data as D
    from matchup_model.opp.best_bets_study import FULL
    events, _ = props.list_events(days_ahead=10)
    sch = D.schedule()
    sch = sch[(sch["season"] == season) & (sch["week"] == week)]
    games = {(a, h) for a, h in zip(sch["away"], sch["home"])}
    out = []
    for e in events:
        a, h = FULL.get(e["away_team"]), FULL.get(e["home_team"])
        if (D.canon_team(a), D.canon_team(h)) in games:
            out.append(e)
    return out


def _event_weather(season: int, week: int, e: dict) -> dict:
    from dfs import weather as WX
    from matchup_model.opp.best_bets_study import FULL
    return WX.event_weather(season, week, FULL.get(e["away_team"]), FULL.get(e["home_team"]), e["commence_time"])


def pull(season: int, week: int, floor: int = DEFAULT_FLOOR, markets: list[str] | None = None, say=print) -> dict:
    """Buy this week's prop lines from ten books (dfs.props.MULTI_BOOKS; up to ten books cost the same as two: 1 credit per market per game)
    for every game not yet kicked off, and save each game's weather forecast with them (Open-Meteo, free). Refuses to go below `floor`."""
    from dfs import props
    markets = markets or PULL_MARKETS
    events = _week_events(season, week)
    _, balance = props.list_events(days_ahead=1)
    balance = int(balance) if balance is not None else None
    cost = len(events) * len(markets)
    say(f"week {week}: {len(events)} games x {len(markets)} markets = {cost} credits; balance {balance}; floor {floor}")
    if balance is not None and balance - cost < floor:
        raise RuntimeError(f"the pull would take the balance below the floor ({balance} - {cost} < {floor}); nothing bought")
    PULL_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    saved = []
    for e in events:
        raw, rem = props.fetch_event_odds(e["id"], markets, books=props.MULTI_BOOKS)
        f = PULL_DIR / f"{season}_wk{week}_{e['id']}.json"
        f.write_text(json.dumps({"event": e, "pulled_at": stamp, "odds": raw, "weather": _event_weather(season, week, e)}), encoding="utf-8")
        saved.append(f)
        balance = int(rem) if rem is not None else balance
    say(f"bought {len(saved)} games; balance now {balance}")
    return {"pulled_at": stamp, "balance": balance, "spent": cost, "files": [str(p) for p in saved]}


def _kickoff_et(commence: str) -> str:
    from zoneinfo import ZoneInfo
    t = datetime.strptime(commence, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(ZoneInfo("America/New_York"))
    return t.strftime("%a %m/%d %I:%M %p ET").replace(" 0", " ")


def refresh_injuries(season: int, say=print) -> bool:
    """Re-download this season's nflverse injury report and the games file before scoring, so a pull made late in the week knows who is Out or
    Doubtful (the teammates-out limit) and the current point spreads (the big-underdog override; spreads near the 6-point cut move during the
    week). Keeps a cached file whenever its download fails."""
    from matchup_model.opp import data as D
    ok_all = True
    for url, dest, label in ((f"{D._REL}/injuries/injuries_{season}.parquet", D.CACHE / f"injuries_{season}.parquet", "injury report"),
                             (D._GAMES_URL, D.CACHE / "games.csv", "games and spreads")):
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        ok = bool(D._download(url, tmp))
        if ok:
            tmp.replace(dest)
        elif tmp.exists():
            tmp.unlink()
        ok_all &= ok
        say(f"{label} {'refreshed' if ok else 'NOT refreshed, using the cached file'}: {dest.name}")
    return ok_all


def score(season: int, week: int, model: dict, say=print) -> tuple[list[dict], dict]:
    """Every DraftKings prop in the rule's markets from the saved pull, with our projection, the calibrated probability and context."""
    from dfs import historical_lines as HL
    from dfs.names import normalize_name
    from dfs.props import edges_from_raw, _sigma
    from matchup_model.opp.best_bets_study import FULL, MARKET_COMP, Context
    files = sorted(PULL_DIR.glob(f"{season}_wk{week}_*.json"))
    if not files:
        raise RuntimeError(f"no saved pull for week {week}; run without --no-pull")
    ctx = Context(season)
    rows, pulled, pulled_started, books_seen, wx_at = [], [], [], set(), []
    now = datetime.now(timezone.utc)
    for f in files:
        blob = json.loads(f.read_text(encoding="utf-8"))
        e, raw = blob["event"], blob["odds"]
        started = datetime.strptime(e["commence_time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) <= now
        (pulled_started if started else pulled).append(blob["pulled_at"])   # the screen's "lines pulled": games still to play
        wx = blob.get("weather")
        if wx is None and datetime.strptime(e["commence_time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) > now:
            wx = _event_weather(season, week, e)          # a pull saved before the weather flag existed: forecast now, keep it with the pull
            f.write_text(json.dumps({**blob, "weather": wx}), encoding="utf-8")
        if wx and wx.get("fetched_at"):
            wx_at.append(wx["fetched_at"])
        edges = edges_from_raw(raw, week)
        ours = {} if edges.empty else {(r["player"], r["market"]): r for r in edges.to_dict("records")}
        books = HL.parse_event_books(raw)
        by_key: dict = {}
        for b in books:
            if b["market"] not in model["rule"]["markets"] or b["over_price"] is None or b["under_price"] is None:
                continue
            k = (b["player"], b["market"], b["book"])
            bal = abs(implied(b["over_price"]) - implied(b["under_price"]))
            if k not in by_key or bal < by_key[k][0]:      # each book's main line: its most balanced pair
                by_key[k] = (bal, b)
        by_pm: dict = {}
        for (player, market, book), (_, b) in by_key.items():
            by_pm.setdefault((player, market), {})[book] = b
            books_seen.add(book)
        game = f"{e['away_team']} @ {e['home_team']}"
        teams = {FULL.get(e["away_team"]), FULL.get(e["home_team"])}
        for (player, market), bks in by_pm.items():
            b = bks.get("draftkings")
            if b is None:
                continue
            fd = bks.get("fanduel")
            point, op, up = float(b["point"]), int(b["over_price"]), int(b["under_price"])
            o = ours.get((player, market))
            our_med = (o.get("our med") if o is not None and o.get("our med") == o.get("our med") else (o.get("our proj") if o is not None else None))
            sig = _sigma(MARKET_COMP[market], point)
            z = (float(our_med) - point) / sig if our_med is not None else None
            pm = no_vig_under(op, up)
            cons = consensus_under(point, [(bk, float(x["point"]), int(x["over_price"]), int(x["under_price"])) for bk, x in bks.items()
                                           if bk != "draftkings"], sig)
            nk = normalize_name(player)
            team = ctx.player_team(nk, week, teams)
            opp = (next(iter(teams - {team})) if team in teams else None) if team else None
            c = ctx.features(nk, market, point, week, team, opp) if team else {}
            sf = c.get("spread_fav")
            dog = is_big_dog(sf, model["rule"])
            p = p_under(pm, z, market, model["coef"], big_dog=dog)
            rows.append({"player": player, "team": team, "opp": opp, "game": game, "kickoff": _kickoff_et(e["commence_time"]), "commence": e["commence_time"],
                         "market": market, "side": "under", "line": point, "price": up, "over_price": op,
                         "fd_line": float(fd["point"]) if fd else None, "fd_under_price": int(fd["under_price"]) if fd else None,
                         "fd_over_price": int(fd["over_price"]) if fd else None,
                         "p_market": pm, "p_model": p, "ev": p * american_to_decimal(up) - 1, "our_proj": None if o is None else o.get("our proj"),
                         "our_med": our_med, "z_model": z, "big_dog": dog, **cons, "wx": wx,
                         "price_part": in_price_part(market, up, model["rule"], line=point, vac_tgt=c.get("vac_tgt")),
                         "in_rule": in_rule(market, up, z, model["rule"], line=point, vac_tgt=c.get("vac_tgt"), spread_fav=sf),
                         "ctx": _ctx_fields(c)})
    # oldest pull among the games still to play (a game already played keeps its last pre-kickoff pull, which would read as stale)
    pulled = pulled or pulled_started
    meta = {"lines_pulled_at": _fmt_ts(min(pulled)) if pulled else "?", "n_lines": len(rows), "n_games": len(files),
            "books": sorted(books_seen), **({"weather_at": _fmt_ts(max(wx_at))} if wx_at else {})}
    say(f"scored {len(rows)} DraftKings props from {len(files)} games ({len(books_seen)} books quoted); "
        f"{sum(r['in_rule'] for r in rows)} clear the rule, {sum(r['price_part'] for r in rows)} in its price part")
    return rows, meta


def _ctx_fields(c: dict) -> dict:
    keep = ("L3", "season_avg", "n_prior", "hit5", "opp_rank", "opp_allow", "team_total", "spread_fav", "teammates_out", "vac_tgt", "own_status", "pos")
    out = {}
    for k in keep:
        v = c.get(k)
        if v is None or (isinstance(v, float) and v != v):
            continue
        out[k] = round(float(v), 2) if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    return out


def _fmt_ts(iso: str) -> str:
    from zoneinfo import ZoneInfo
    t = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone(ZoneInfo("America/New_York"))
    return t.strftime("%a %b %d, %I:%M %p ET").replace(" 0", " ")


def why(r: dict) -> str:
    """The validated reasons (price and projection) and, separately marked, the context the user asked to see."""
    bits = [f"DK {r['price']:+d} (price says {100 * r['p_market']:.0f}% under)"]
    c = r.get("ctx", {})
    if r.get("our_med") is not None:
        bits.append(f"our projection {float(r['our_med']):.1f} vs line {r['line']:g}")
    if r.get("big_dog"):
        bits.append(f"{r.get('team') or 'his team'} a {abs(float(c['spread_fav'])):g}-pt underdog")
    ctx = []
    if r.get("p_cons") is not None:
        ctx.append(f"{r['n_books']} other book{'s say' if r['n_books'] != 1 else ' says'} {100 * r['p_cons']:.0f}% at this number"
                   + (f" (Pinnacle {100 * r['p_pin']:.0f}%)" if r.get("p_pin") is not None else ""))
    if "L3" in c:
        ctx.append(f"last 3 avg {c['L3']:.1f}" + (f", season {c['season_avg']:.1f}" if "season_avg" in c else ""))
    if "opp_rank" in c and c.get("pos"):
        ctx.append(f"opp #{int(c['opp_rank'])} of 32 vs {c['pos']}s (1 = stingiest)")
    if "team_total" in c:
        ctx.append(f"team total {c['team_total']:.1f}")
    w = r.get("wx") or {}
    if w.get("windy") or w.get("wet") or w.get("freezing"):
        ctx.append("forecast " + ", ".join(t for t, on in ((f"wind {w.get('wind', 0):.0f} mph", w.get("windy")),
                                                        (f"rain {w.get('rain', 0):.2f} in", w.get("wet")),
                                                        (f"{w.get('temp', 0):.0f}°F", w.get("freezing"))) if on))
    if c.get("teammates_out"):
        ctx.append(f"out: {c['teammates_out']}")
    if c.get("own_status"):
        ctx.append(f"listed {c['own_status']}")
    return " · ".join(bits) + (" | context: " + "; ".join(ctx) if ctx else "")


def _tracked(r: dict) -> dict:
    """A compact copy of a price-part row for the forward checks (graded after the week)."""
    w = r.get("wx") or {}
    rnd = lambda v, k=4: None if v is None else round(float(v), k)  # noqa: E731
    return {"player": r["player"], "team": r["team"], "game": r["game"], "commence": r["commence"], "market": r["market"], "line": r["line"],
            "price": r["price"], "p_market": rnd(r["p_market"]), "p_cons": rnd(r.get("p_cons")), "n_books": r.get("n_books", 0),
            "p_pin": rnd(r.get("p_pin")), "z_model": rnd(r.get("z_model"), 2), "in_rule": r["in_rule"],
            "windy": bool(w.get("windy")), "wet": bool(w.get("wet")), "outdoor": w.get("outdoor")}


def build(season: int, week: int, model: dict, rows: list[dict], meta: dict, weekend_only: bool = True) -> dict:
    singles = sorted([r for r in rows if r["in_rule"] and r["ev"] > 0], key=lambda r: (-r["p_model"], -r["ev"]))
    for r in singles:
        r["tier"] = tier(r["p_model"])
        r["why"] = why(r)
        r["bet"] = bet_at(r, model["rule"])
    now = datetime.now(timezone.utc)
    from zoneinfo import ZoneInfo
    eastern = ZoneInfo("America/New_York")

    def live(r):  # legs for the tickets: games not started yet, and (by default) only Saturday / Sunday / Monday games (US Eastern)
        t = datetime.strptime(r["commence"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        return t > now and (not weekend_only or t.astimezone(eastern).weekday() in (5, 6, 0))

    pool = legs_from_records([r for r in singles if live(r)])
    tickets = {"single": best_single(pool)}
    # the weekend tickets are DraftKings bonus bets (only the winnings are paid), so the parlays are ranked by expected winnings
    for key, target, tol, legs in (("p300", 300, 0.15, 4), ("p5000", 5000, 0.20, 10)):
        opts = build_parlays(pool, target, tol=tol, max_legs=legs, top=1, objective="bonus")
        tickets[key] = opts[0] if opts else None
    return {"season": season, "week": week, "meta": {**meta, "generated_at": _fmt_ts(now.strftime("%Y-%m-%dT%H:%M:%SZ"))},
            "rule": {"text": model.get("rule_text", ""), **model["rule"]}, "singles": singles, "pool": [dict(l) for l in pool], "tickets": tickets,
            "record": record_section(model), "forward": FORWARD, "tracked": [_tracked(r) for r in rows if r.get("price_part")]}


def record_section(model: dict) -> dict:
    ev = model.get("evidence", {})
    r = ev.get("rule", {})
    nm = ev.get("rule_no_model", {})
    rows = []
    if r:
        rows.append({"Test": "The rule, 2026 weeks 6-12 (out of sample for the price part)", "Bets": r.get("n"), "Win %": round(r.get("win", 0), 1),
                     "95% range": f"{r.get('lo', 0):.1f}-{r.get('hi', 0):.1f}", "Return at DK price %": round(r.get("roi", 0), 1)})
    for s, v in nm.items():
        rows.append({"Test": f"Price window alone, {s}", "Bets": v.get("n"), "Win %": round(v.get("win", 0), 1),
                     "95% range": f"{v.get('lo', 0):.1f}-{v.get('hi', 0):.1f}", "Return at DK price %": round(v.get("roi", 0), 1)})
    for w in saved_weeks():
        g = load_week(w).get("graded") if load_week(w) else None
        if g:
            rows.append({"Test": f"Live: week {w} recommended singles", "Bets": g["n"], "Win %": g["win"], "95% range": "", "Return at DK price %": g["roi"]})
    md = ("Recent form, the matchup, the game environment and the injury report were each tested on top of the DraftKings price (fit on 2025, scored "
          "on 2026): none improved on it, so they are shown as context only. What held up in both seasons is that UNDERs beat their prices; the rule "
          "bets those in the price window where that paid, when our projection agrees. Full audit: `matchup_model/best_bets_report.md`.")
    return {"summary_md": md, "table": rows}


def grade(week: int, season: int = 2026) -> dict | None:
    """Fill each saved single's result from the box scores (win / loss / push; void if the player did not play) and the tickets' outcomes."""
    from dfs.names import normalize_name
    from matchup_model.opp import data as D
    from matchup_model.opp.best_bets_study import MARKET_STAT
    data = load_week(week)
    if data is None:
        return None
    pw = D.player_weeks()
    pw = pw[(pw["season"] == season) & (pw["week"] == week)].assign(nk=lambda d: d["player_display_name"].map(normalize_name))
    if pw.empty:
        return None
    sn = D.snaps()
    sn = sn[(sn["season"] == season) & (sn["week"] == week)].assign(nk=lambda d: d["player"].map(normalize_name))

    def outcome(r: dict) -> float | None:
        """The stat; 0 for a player who took offensive snaps but has no box-score line (nflverse lists only players with a stat, and
        DraftKings settles his UNDER as a win); None if he did not play (DraftKings voids it). The audit's rows are settled the same way."""
        nk = normalize_name(r["player"])
        hit = pw[(pw["nk"] == nk) & (pw["team"] == r["team"])]
        if not hit.empty:
            return float(hit[MARKET_STAT[r["market"]]].iloc[0] or 0)
        s = sn[(sn["nk"] == nk) & (sn["team"] == r["team"])]
        return 0.0 if not s.empty and float(s["offense_snaps"].fillna(0).max()) > 0 else None

    def result(a: float, line: float, under: bool = True) -> str:
        return "push" if a == line else ("win" if (a < line) == under else "loss")

    def settle(r: dict) -> str:
        a = outcome(r)
        if a is None:
            r["result"] = "void"
        else:
            r["actual"] = a
            r["result"] = result(a, r["line"], r.get("side", "under") == "under")    # everything is an UNDER except some WR2 tracking picks
        if isinstance(r.get("bet"), dict):              # the same bet at the book the screen showed (FanDuel's number when it was better)
            r["bet"]["result"] = "void" if a is None else result(a, r["bet"]["line"])
        return r["result"]

    res_by = {(r["player"], r["market"]): settle(r) for r in data["singles"]}
    for r in data.get("tracked") or []:                 # the forward checks' rows (FORWARD)
        settle(r)
    for r in (data.get("wr2") or {}).get("picks") or []:   # the WR2-vs-defense tracking picks (FORWARD['wr2'])
        settle(r)
    for t in (data.get("tickets") or {}).values():
        if t:
            outs = [res_by.get((l["player"], l["market"]), "void") for l in t["legs"]]
            t["result"] = "loss" if "loss" in outs else ("win" if all(o in ("win", "push", "void") for o in outs) else "open")
    done = [r for r in data["singles"] if r.get("result") in ("win", "loss")]
    if done:
        n = len(done)
        w = sum(r["result"] == "win" for r in done)
        roi = sum((american_to_decimal(r["price"]) if r["result"] == "win" else 0) for r in done) / n - 1
        data["graded"] = {"n": n, "win": round(100 * w / n, 1), "roi": round(100 * roi, 1)}
    week_path(week).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    return data.get("graded")


def refresh_box_scores(season: int, say=print) -> bool:
    """Re-download this season's nflverse box scores and snap counts before grading. The local cache only fills missing files, so a copy
    saved before the week finished would grade everyone after it as void."""
    from matchup_model.opp import data as D
    ok = True
    for sub, name in (("stats_player", f"stats_player_week_{season}.parquet"), ("snap_counts", f"snap_counts_{season}.parquet")):
        ok = D._download(f"{D._REL}/{sub}/{name}", D.CACHE / name) and ok
    D.clear_caches()
    say(f"{season} box scores and snap counts {'re-downloaded' if ok else 'NOT all re-downloaded: grading with the copies on disk'}")
    return ok


def refresh_weather(season: int, week: int, say=print) -> dict:
    """Re-fetch the forecast of this week's games that have not kicked off, into the saved pull files and the week file. Only the weather
    and the 'why' text change: the lines, picks, chances and tickets stay as built (a ticket already bet must not change under the user).
    Free (Open-Meteo); no Odds API credits. Returns {'games': forecasts refreshed, 'changed': games whose screen label changed}."""
    from dfs import weather as WX
    data = load_week(week)
    if data is None:
        raise RuntimeError(f"no saved week {week}: build it first (python -m dfs.best_bets {week})")
    now = datetime.now(timezone.utc)
    fresh, changed = {}, []
    for f in sorted(PULL_DIR.glob(f"{season}_wk{week}_*.json")):
        blob = json.loads(f.read_text(encoding="utf-8"))
        e = blob["event"]
        if datetime.strptime(e["commence_time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) <= now:
            continue                                     # kicked off: its forecast stays the last one saved before kickoff
        game = f"{e['away_team']} @ {e['home_team']}"
        old, wx = blob.get("weather"), _event_weather(season, week, e)
        if wx.get("error") and old and not old.get("error"):
            say(f"  {game}: forecast failed ({wx['error']}); keeping the one from {old.get('fetched_at')}")
            continue
        f.write_text(json.dumps({**blob, "weather": wx}), encoding="utf-8")
        fresh[game] = wx
        if WX.label(old) != WX.label(wx):
            changed.append(f"{game}: {WX.label(old) or 'no flag'} -> {WX.label(wx) or 'no flag'}")
    legs = list(data.get("singles", [])) + list(data.get("pool", [])) + [l for t in (data.get("tickets") or {}).values() if t for l in t["legs"]]
    for r in legs:
        if r.get("game") in fresh:
            r["wx"] = fresh[r["game"]]
            r["why"] = why(r)
    for r in data.get("tracked") or []:
        w = fresh.get(r.get("game"))
        if w is not None:
            r.update(windy=bool(w.get("windy")), wet=bool(w.get("wet")), outdoor=w.get("outdoor"))
    data.setdefault("meta", {})["weather_at"] = _fmt_ts(now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    week_path(week).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
    say(f"week {week}: {len(fresh)} forecasts refreshed; screen changes: {'; '.join(changed) if changed else 'none'}")
    return {"games": len(fresh), "changed": changed}


def _git(args: list[str], check: bool = True):
    import subprocess
    from dfs.config import ROOT
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=check,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))     # no console window from the scheduled (windowless) run


def push_week_file(week: int, message: str) -> str:
    """Commit only this week's file and push it, if that is all that would go out: on main, nothing else staged, no other local commits
    waiting, GitHub not ahead. Anything else is left for the user to sort out (the file stays updated on disk)."""
    from dfs.config import ROOT
    rel = week_path(week).relative_to(ROOT).as_posix()
    if _git(["rev-parse", "--abbrev-ref", "HEAD"]).stdout.strip() != "main":
        return "not on main: left uncommitted"
    if _git(["diff", "--cached", "--name-only"]).stdout.strip():
        return "other files are staged: left uncommitted"
    _git(["fetch", "--quiet", "origin", "main"])
    if _git(["rev-list", "--count", "HEAD..origin/main"]).stdout.strip() != "0":
        return "GitHub has commits this PC does not: left uncommitted (git pull first)"
    if _git(["rev-list", "--count", "origin/main..HEAD"]).stdout.strip() != "0":
        return "other local commits are not pushed yet: left uncommitted rather than push them"
    if _git(["diff", "--quiet", "--", rel], check=False).returncode == 0:
        return "nothing to commit"
    _git(["commit", "--quiet", "-m", message, "--", rel])
    _git(["push", "--quiet", "origin", "HEAD:main"])
    return "committed + pushed"


def _wr2_section(season: int, week: int, rows: list[dict], old: dict | None) -> dict | None:
    """The WR2 tracking block for the week file. A failure here (say the nflverse box scores are missing) must not stop the recommended
    bets from being saved: it keeps whatever block was saved before."""
    from dfs import wr2_watch as W2
    try:
        return W2.section(season, week, rows, old)
    except Exception as e:                               # noqa: BLE001 - reported, and the rest of the build goes on
        print(f"WR2 tracking picks NOT updated ({type(e).__name__}: {e})")
        return (old or {}).get("wr2")


def _print_wr2(block: dict) -> None:
    from dfs import wr2_watch as W2
    ps = block.get("picks") or []
    print(f"WR2 tracking picks (not recommended bets): {len(ps)}")
    for p in ps:
        spot = f", {p['spot']}: {W2.slot_pct(p['slot_share'])}% of routes in the slot" if p.get("spot") else ""
        tag = "  [also a recommended single]" if p.get("also_recommended") else "  [the single is the UNDER]" if p.get("against_single") else ""
        print(f"  {p['player']} ({p['team']}{spot}) {p['side'].upper()} {p['line']:g} {p['market']} {p['price']:+d} vs {p['opp']} "
              f"(held {p['def_unders']} of {p['def_n']} WR2s under)  {p['kickoff']}{tag}")


FLAGS = ("--weather", "--push", "--grade", "--wr2", "--no-pull", "--no-refresh", "--all-games")
FLAG_PREFIXES = ("--log=", "--floor=")


def main(argv: list[str]) -> int:
    # A bare run BUYS lines, so anything unrecognised (including --help, which once bought a pull by falling through) stops here.
    if any(a in ("-h", "--help") for a in argv):
        print(__doc__)
        return 0
    bad = [a for a in argv if a.startswith("-") and a not in FLAGS and not a.startswith(FLAG_PREFIXES)]
    if bad:
        print(f"unknown option(s) {' '.join(bad)}: nothing bought. Options: {', '.join(FLAGS + tuple(p + '...' for p in FLAG_PREFIXES))}")
        return 2
    log = next((a.split("=", 1)[1] for a in argv if a.startswith("--log=")), None)
    if log:                                              # the scheduled run has no console (pythonw): keep a log instead
        sys.stdout = sys.stderr = open(log, "a", encoding="utf-8")
        print(f"\n=== {datetime.now().strftime('%a %Y-%m-%d %H:%M')} {' '.join(argv)}")
    from matchup_model.opp.blend import current_season, current_week
    args = [a for a in argv if not a.startswith("--")]
    week = int(args[0]) if args else current_week()
    season = current_season()
    if "--weather" in argv:                              # free: the forecast only (scheduled hourly 10 AM-2 PM ET on Sundays)
        res = refresh_weather(season, week)
        if "--push" in argv and res["changed"]:
            print(push_week_file(week, f"Week {week} weather refresh: {'; '.join(res['changed'])}"[:400]))
        return 0
    if "--grade" in argv:
        if "--no-refresh" not in argv:                   # free: fresh nflverse box scores + snap counts (a stale copy voids everyone)
            refresh_box_scores(season)
        print(grade(week, season))
        return 0
    model = load_model()
    if "--wr2" in argv:                                  # free: (re)log only the WR2 tracking picks from the saved pull
        data = load_week(week)
        if data is None:
            raise RuntimeError(f"no saved week {week}: build it first (python -m dfs.best_bets {week})")
        rows, _ = score(season, week, model)
        data["wr2"] = _wr2_section(season, week, rows, data)
        week_path(week).write_text(json.dumps(data, indent=1, default=float), encoding="utf-8")
        _print_wr2(data["wr2"])
        return 0
    floor = int(next((a.split("=")[1] for a in argv if a.startswith("--floor=")), DEFAULT_FLOOR))
    meta = {}
    if "--no-pull" not in argv:
        meta = pull(season, week, floor=floor)
        meta = {"credits_spent": meta["spent"], "balance": meta["balance"]}
    if "--no-refresh" not in argv:
        refresh_injuries(season)
    rows, m2 = score(season, week, model)
    out = build(season, week, model, rows, {**meta, **m2}, weekend_only="--all-games" not in argv)
    wr2 = _wr2_section(season, week, rows, load_week(week))
    if wr2 is not None:
        out["wr2"] = wr2
    week_path(week).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"saved {week_path(week)}: {len(out['singles'])} recommended singles")
    if wr2 is not None:
        _print_wr2(wr2)
    for k, t in out["tickets"].items():
        if t:
            print(f"  {k}: {t['american']:+d}, {len(t['legs'])} legs, model hit chance {100 * t['p_model']:.1f}%")
            for l in t["legs"]:
                print(f"      {l['player']} UNDER {l['line']:g} {l['market']} {l['price']:+d}  p={100 * l['p_model']:.1f}%  {l['game']}  {l['kickoff']}")
        else:
            print(f"  {k}: nothing fits")
    return 0


if __name__ == "__main__":
    if sys.stdout is not None:                           # None under pythonw (the scheduled weather refresh)
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
