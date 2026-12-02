"""Recommended bets: score every DraftKings player prop with the audited rule, keep the ones that clear it, and build the weekend tickets.

    python -m dfs.best_bets                  # the current week: pull DraftKings + FanDuel lines (1 credit per market per game), score, pick, save
    python -m dfs.best_bets 13 --no-pull     # re-score the last saved pull without buying anything
    python -m dfs.best_bets 13 --floor=5000  # never let the Odds API balance fall below this (default 5,000)

Writes data/dfs/props/best_bets_week{N}.json, which the "Recommended Bets" screen (dfs/best_bets_view.py) reads. The rule and the calibration come from
data/dfs/props/best_bets_model.json, written by `python -m matchup_model.opp.best_bets_study` (the audit; its findings are in
matchup_model/best_bets_report.md). Nothing here needs scikit-learn, and the screen only uses the light helpers at the top (loading a saved week,
parlay arithmetic), so the deployed app needs no Odds API key.

The rule (see the report): UNDER only, in receptions / receiving yards / rushing yards, DraftKings under price -149 to -105, and the app's
projection (median) below DraftKings' line by 0 to 0.5 outcome SDs. Recent form, the matchup, the game environment and injuries are shown per bet
as context; none of them improved on the closing price out of sample, so they do not move the probability.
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


def in_rule(market: str, under_price: float, z_model: float | None, rule: dict, line: float | None = None,
            vac_tgt: float | None = None, spread_fav: float | None = None) -> bool:
    """`vac_tgt`: the share of the team's targets that teammates listed Out / Doubtful take with them (None = unknown, treated as nobody out).
    `spread_fav`: the player's team's point spread, positive = favored; a big underdog does not need the projection to agree (it still needs one)."""
    if market not in rule["markets"] or under_price is None or z_model is None or z_model != z_model:
        return False
    if line is not None:
        if market in rule.get("min_line", {}) and float(line) < rule["min_line"][market]:
            return False
        if market in rule.get("max_line", {}) and float(line) > rule["max_line"][market]:
            return False
    cap = rule.get("max_vac_tgt", {}).get(market)
    if cap is not None and vac_tgt is not None and vac_tgt == vac_tgt and float(vac_tgt) > cap:
        return False
    agrees = rule["z_lo"] <= float(z_model) < rule["z_hi"] or is_big_dog(spread_fav, rule)
    return rule["price_lo"] <= float(under_price) <= rule["price_hi"] and agrees


def p_under(p_market: float, z_model: float | None, market: str, coef: dict, big_dog: bool = False) -> float:
    """The calibrated chance the UNDER wins: the DraftKings no-vig probability, plus the UNDER tilt, the projection's agreement and the
    big-underdog lift, as fitted in the study."""
    p = min(max(float(p_market), 0.02), 0.98)
    agree = 1.0 if (z_model is not None and z_model == z_model and -0.5 <= z_model < 0) else 0.0
    strong = 1.0 if (z_model is not None and z_model == z_model and z_model < -0.5) else 0.0
    s = (coef["const"] + coef["x_mkt"] * math.log(p / (1 - p)) + coef["agree"] * agree + coef["strong_under"] * strong
         + coef["m_rec"] * (market == "receptions") + coef["m_rush"] * (market == "rush yds") + coef.get("big_dog", 0.0) * float(big_dog))
    return 1 / (1 + math.exp(-s))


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
                  beam: int = 400, min_legs: int = 1, objective: str = "chance") -> list[dict]:
    """Combinations of pool legs whose DraftKings price lands within +-`tol` (relative, on the decimal payout) of `target_american`, at most one
    leg per game and per player, ranked by `objective` (see OBJECTIVES; the default is the highest model hit chance). Legs on different games
    are priced by the book as a plain product of their prices, which is what this computes. Beam search on log price, so it stays fast with a
    pool of 40+ legs and up to ~12 legs."""
    legs = [l for l in pool if l.get("decimal", 0) > 1.0]
    if not legs:
        return []
    tgt = american_to_decimal(target_american)
    lo, hi = math.log(tgt * (1 - tol)), math.log(tgt * (1 + tol))
    states = [(0.0, 0.0, ())]
    found: dict[tuple, dict] = {}
    for _ in range(max_legs):
        nxt = []
        for lp, ld, idx in states:
            start = idx[-1] + 1 if idx else 0
            games = {legs[i]["game"] for i in idx}
            players = {legs[i]["player"] for i in idx}
            for j in range(start, len(legs)):
                l = legs[j]
                if l["game"] in games or l["player"] in players:
                    continue
                nld = ld + math.log(l["decimal"])
                if nld > hi + 1e-9:
                    continue
                nidx = idx + (j,)
                nlp = lp + math.log(max(l["p_model"], 1e-9))
                nxt.append((nlp, nld, nidx))
                if len(nidx) >= min_legs and lo - 1e-9 <= nld <= hi + 1e-9:
                    found[nidx] = ticket([legs[i] for i in nidx])
        if not nxt:
            break
        nxt.sort(key=lambda s: -s[0])
        states = nxt[:beam]
    out = sorted(found.values(), key=_rank_key(objective, tgt))
    kept: list[dict] = []
    for t in out:                                   # options that differ by at least two legs from every better one already kept
        ids = {(l["player"], l["market"]) for l in t["legs"]}
        if all(len(ids ^ {(l["player"], l["market"]) for l in k["legs"]}) >= 2 for k in kept):
            kept.append(t)
        if len(kept) >= top:
            break
    return kept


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


def pull(season: int, week: int, floor: int = DEFAULT_FLOOR, markets: list[str] | None = None, say=print) -> dict:
    """Buy this week's DraftKings + FanDuel prop lines for every game not yet kicked off (1 credit per market per game). Refuses to go below `floor`."""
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
        raw, rem = props.fetch_event_odds(e["id"], markets)
        f = PULL_DIR / f"{season}_wk{week}_{e['id']}.json"
        f.write_text(json.dumps({"event": e, "pulled_at": stamp, "odds": raw}), encoding="utf-8")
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
    rows, pulled = [], []
    for f in files:
        blob = json.loads(f.read_text(encoding="utf-8"))
        e, raw = blob["event"], blob["odds"]
        pulled.append(blob["pulled_at"])
        edges = edges_from_raw(raw, week)
        ours = {} if edges.empty else {(r["player"], r["market"]): r for r in edges.to_dict("records")}
        books = HL.parse_event_books(raw)
        by_key: dict = {}
        for b in books:
            if b["market"] not in model["rule"]["markets"] or b["over_price"] is None or b["under_price"] is None:
                continue
            k = (b["player"], b["market"], b["book"])
            bal = abs(implied(b["over_price"]) - implied(b["under_price"]))
            if k not in by_key or bal < by_key[k][0]:
                by_key[k] = (bal, b)
        game = f"{e['away_team']} @ {e['home_team']}"
        teams = {FULL.get(e["away_team"]), FULL.get(e["home_team"])}
        for (player, market, book), (_, b) in by_key.items():
            if book != "draftkings":
                continue
            fd = by_key.get((player, market, "fanduel"), (None, None))[1]
            point, op, up = float(b["point"]), int(b["over_price"]), int(b["under_price"])
            o = ours.get((player, market))
            our_med = (o.get("our med") if o is not None and o.get("our med") == o.get("our med") else (o.get("our proj") if o is not None else None))
            sig = _sigma(MARKET_COMP[market], point)
            z = (float(our_med) - point) / sig if our_med is not None else None
            pm = no_vig_under(op, up)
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
                         "p_market": pm, "p_model": p, "ev": p * american_to_decimal(up) - 1, "our_proj": None if o is None else o.get("our proj"),
                         "our_med": our_med, "z_model": z, "big_dog": dog,
                         "in_rule": in_rule(market, up, z, model["rule"], line=point, vac_tgt=c.get("vac_tgt"), spread_fav=sf),
                         "ctx": _ctx_fields(c)})
    meta = {"lines_pulled_at": _fmt_ts(min(pulled)) if pulled else "?", "n_lines": len(rows), "n_games": len(files)}
    say(f"scored {len(rows)} DraftKings props from {len(files)} games; {sum(r['in_rule'] for r in rows)} clear the rule")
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
    if "L3" in c:
        ctx.append(f"last 3 avg {c['L3']:.1f}" + (f", season {c['season_avg']:.1f}" if "season_avg" in c else ""))
    if "opp_rank" in c and c.get("pos"):
        ctx.append(f"opp #{int(c['opp_rank'])} of 32 vs {c['pos']}s (1 = stingiest)")
    if "team_total" in c:
        ctx.append(f"team total {c['team_total']:.1f}")
    if c.get("teammates_out"):
        ctx.append(f"out: {c['teammates_out']}")
    if c.get("own_status"):
        ctx.append(f"listed {c['own_status']}")
    return " · ".join(bits) + (" | context: " + "; ".join(ctx) if ctx else "")


def build(season: int, week: int, model: dict, rows: list[dict], meta: dict, weekend_only: bool = True) -> dict:
    singles = sorted([r for r in rows if r["in_rule"] and r["ev"] > 0], key=lambda r: (-r["p_model"], -r["ev"]))
    for r in singles:
        r["tier"] = tier(r["p_model"])
        r["why"] = why(r)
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
            "record": record_section(model)}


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
    res_by = {}
    for r in data["singles"]:
        hit = pw[(pw["nk"] == normalize_name(r["player"])) & (pw["team"] == r["team"])]
        if hit.empty:
            r["result"] = "void"
        else:
            a = float(hit[MARKET_STAT[r["market"]]].iloc[0] or 0)
            r["actual"] = a
            r["result"] = "push" if a == r["line"] else ("win" if a < r["line"] else "loss")
        res_by[(r["player"], r["market"])] = r["result"]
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


def main(argv: list[str]) -> int:
    from matchup_model.opp.blend import current_season, current_week
    args = [a for a in argv if not a.startswith("--")]
    week = int(args[0]) if args else current_week()
    season = current_season()
    floor = int(next((a.split("=")[1] for a in argv if a.startswith("--floor=")), DEFAULT_FLOOR))
    model = load_model()
    meta = {}
    if "--no-pull" not in argv:
        meta = pull(season, week, floor=floor)
        meta = {"credits_spent": meta["spent"], "balance": meta["balance"]}
    if "--no-refresh" not in argv:
        refresh_injuries(season)
    rows, m2 = score(season, week, model)
    out = build(season, week, model, rows, {**meta, **m2}, weekend_only="--all-games" not in argv)
    week_path(week).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"saved {week_path(week)}: {len(out['singles'])} recommended singles")
    for k, t in out["tickets"].items():
        if t:
            print(f"  {k}: {t['american']:+d}, {len(t['legs'])} legs, model hit chance {100 * t['p_model']:.1f}%")
            for l in t["legs"]:
                print(f"      {l['player']} UNDER {l['line']:g} {l['market']} {l['price']:+d}  p={100 * l['p_model']:.1f}%  {l['game']}  {l['kickoff']}")
        else:
            print(f"  {k}: nothing fits")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main(sys.argv[1:]))
