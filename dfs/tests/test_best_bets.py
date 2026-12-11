"""Recommended Bets: price arithmetic, the parlay search, the rule's edges, the calibration's direction, and the screen rendering a saved week."""
from __future__ import annotations

import json
import math

import pytest

from dfs import best_bets as BB

COEF = {"const": 0.05, "x_mkt": 0.93, "agree": 0.23, "strong_under": -0.40, "m_rec": 0.0, "m_rush": 0.03}
RULE = {"markets": ["rec yds", "receptions", "rush yds"], "side": "under", "price_lo": -149, "price_hi": -105, "z_lo": -0.5, "z_hi": 0.0}

_ORIGINAL = {"load_week": BB.load_week, "saved_weeks": BB.saved_weeks}     # captured at collection, before any test runs


@pytest.fixture(autouse=True)
def _real_week_loaders(monkeypatch):
    """The screen tests' app script swaps BB.load_week / BB.saved_weeks for stubs in this process (AppTest runs in-process); put the real
    ones back around every test so the order the tests run in does not matter."""
    for name, f in _ORIGINAL.items():
        monkeypatch.setattr(BB, name, f)


def _leg(i, price=-115, p=0.58, game=None, player=None, market="receptions"):
    return {"player": player or f"P{i}", "market": market, "side": "under", "line": 4.5, "price": price, "p_model": p, "game": game or f"G{i}",
            "kickoff": "Sun 1:00 PM ET"}


def test_price_round_trip():
    for a in (-300, -149, -110, -105, 100, 105, 300, 5000):
        assert BB.decimal_to_american(BB.american_to_decimal(a)) == (a if a != -100 else 100)
    assert math.isclose(BB.american_to_decimal(-110), 1 + 100 / 110)
    assert math.isclose(BB.no_vig_under(-110, -110), 0.5)
    assert BB.no_vig_under(+100, -130) > 0.5


def test_parlay_lands_in_the_window_with_one_leg_per_game_and_player():
    pool = BB.legs_from_records([_leg(i) for i in range(12)] + [_leg(99, game="G1"), _leg(98, player="P2", game="G50")])
    for target in (300, 1000, 5000):
        opts = BB.build_parlays(pool, target, tol=0.2, max_legs=10, top=3)
        assert opts, target
        tgt = BB.american_to_decimal(target)
        for t in opts:
            assert tgt * 0.8 - 1e-9 <= t["decimal"] <= tgt * 1.2 + 1e-9
            games = [l["game"] for l in t["legs"]]
            players = [l["player"] for l in t["legs"]]
            assert len(games) == len(set(games)) and len(players) == len(set(players))
            assert math.isclose(t["p_model"], math.prod(l["p_model"] for l in t["legs"]))


def test_parlay_prefers_the_more_likely_legs_at_the_same_price():
    pool = BB.legs_from_records([_leg(0, p=0.62), _leg(1, p=0.62), _leg(2, p=0.55), _leg(3, p=0.55)])
    best = BB.build_parlays(pool, 250, tol=0.15, max_legs=2, top=1)[0]
    assert {l["player"] for l in best["legs"]} == {"P0", "P1"}


def test_no_parlay_when_nothing_fits():
    pool = BB.legs_from_records([_leg(0, price=-140), _leg(1, price=-140)])
    assert BB.build_parlays(pool, 5000, tol=0.1, max_legs=2) == []


def test_rule_edges():
    assert BB.in_rule("receptions", -105, -0.2, RULE) and BB.in_rule("rush yds", -149, -0.5, RULE)
    assert not BB.in_rule("receptions", -104, -0.2, RULE)          # plus side of the window
    assert not BB.in_rule("receptions", -150, -0.2, RULE)          # too much juice
    assert not BB.in_rule("receptions", -120, 0.0, RULE)           # projection at or over the line
    assert not BB.in_rule("receptions", -120, -0.51, RULE)         # projection far under: those lost in 2026
    assert not BB.in_rule("pass yds", -120, -0.2, RULE)
    assert not BB.in_rule("receptions", -120, None, RULE)
    limited = {**RULE, "min_line": {"rec yds": 16.0}, "max_line": {"rush yds": 50.5}}
    assert not BB.in_rule("rec yds", -120, -0.2, limited, line=15.5) and BB.in_rule("rec yds", -120, -0.2, limited, line=16.5)
    assert not BB.in_rule("rush yds", -120, -0.2, limited, line=55.5) and BB.in_rule("rush yds", -120, -0.2, limited, line=50.5)
    assert BB.in_rule("receptions", -120, -0.2, limited, line=1.5)


def test_rule_skips_receptions_when_teammates_out_free_up_targets():
    rule = {**RULE, "max_vac_tgt": {"receptions": 0.08}}
    assert BB.in_rule("receptions", -120, -0.2, rule, line=2.5, vac_tgt=0.0)
    assert BB.in_rule("receptions", -120, -0.2, rule, line=2.5, vac_tgt=0.08)        # at the cut-off: kept
    assert not BB.in_rule("receptions", -120, -0.2, rule, line=2.5, vac_tgt=0.15)    # a starter out: skipped
    assert BB.in_rule("receptions", -120, -0.2, rule, line=2.5, vac_tgt=None)        # unknown = nobody out
    assert BB.in_rule("rec yds", -120, -0.2, rule, line=40.5, vac_tgt=0.30)          # yards markets are not limited
    assert BB.in_rule("rush yds", -120, -0.2, rule, line=40.5, vac_tgt=0.30)


def test_big_underdogs_skip_the_projection_agreement_but_keep_the_rest():
    rule = {**RULE, "dog_spread": -6.0, "max_vac_tgt": {"receptions": 0.08}}
    assert not BB.in_rule("receptions", -120, 0.4, rule, line=3.5, spread_fav=-3.0)      # projection over the line, small underdog: out
    assert BB.in_rule("receptions", -120, 0.4, rule, line=3.5, spread_fav=-6.0)          # 6-point underdog: in
    assert BB.in_rule("receptions", -120, 0.4, rule, line=3.5, spread_fav=-9.5)
    assert not BB.in_rule("receptions", -120, 0.4, rule, line=3.5, spread_fav=None)      # spread unknown: the projection must agree
    assert not BB.in_rule("receptions", -120, None, rule, line=3.5, spread_fav=-9.5)     # still needs a projection on file
    assert not BB.in_rule("receptions", -160, 0.4, rule, line=3.5, spread_fav=-9.5)      # still inside the price window
    assert not BB.in_rule("receptions", -120, 0.4, rule, line=3.5, spread_fav=-9.5, vac_tgt=0.2)   # and the teammates-out limit
    assert not BB.in_rule("receptions", -120, 0.4, {k: v for k, v in rule.items() if k != "dog_spread"}, line=3.5, spread_fav=-9.5)
    coef = {**COEF, "big_dog": 0.22}
    assert BB.p_under(0.53, 0.4, "receptions", coef, big_dog=True) > BB.p_under(0.53, 0.4, "receptions", coef)


def test_probability_moves_with_the_price_and_the_projection():
    lo = BB.p_under(0.50, -0.2, "receptions", COEF)
    hi = BB.p_under(0.58, -0.2, "receptions", COEF)
    no_agree = BB.p_under(0.50, 0.3, "receptions", COEF)
    assert hi > lo > no_agree
    assert 0.5 < lo < 0.65
    assert BB.tier(0.62) == "A" and BB.tier(0.59) == "B" and BB.tier(0.55) == "C"


def _brute_best(pool, target, tol, max_legs, objective, inner):
    """Every combination with at most one leg per game, by brute force: the best one whose payout sits at least `inner` (log scale) inside
    the price window."""
    import itertools
    tgt = BB.american_to_decimal(target)
    lo, hi = math.log(tgt * (1 - tol)), math.log(tgt * (1 + tol))
    games = sorted({l["game"] for l in pool})
    choices = [[None] + [l for l in pool if l["game"] == g] for g in games]
    score = {"chance": lambda t: t["p_model"], "bonus": lambda t: t["p_model"] * (t["decimal"] - 1)}[objective]
    best_inner = None
    for combo in itertools.product(*choices):
        legs = [l for l in combo if l is not None]
        if not 1 <= len(legs) <= max_legs:
            continue
        t = BB.ticket(legs)
        x = math.log(t["decimal"])
        if lo + inner <= x <= hi - inner and (best_inner is None or score(t) > score(best_inner)):
            best_inner = t
    return best_inner, score


@pytest.mark.parametrize("seed", range(12))
def test_parlay_search_is_exact(seed):
    import random
    rng = random.Random(seed)
    legs = []
    for g in range(9):
        for k in range(1 + (g % 3 == 0)):                              # three games with two legs to choose from
            legs.append(_leg(10 * g + k, price=rng.choice([rng.randint(-160, -101), rng.randint(100, 130)]), p=rng.uniform(0.42, 0.66),
                             game=f"G{g}"))
    pool = BB.legs_from_records(legs)
    for target, tol, k in ((300, 0.15, 4), (1000, 0.2, 6), (2500, 0.2, 6)):
        inner = k * 0.001                                             # payouts this close to the window's edge can round across it
        for objective, slack in (("chance", 1e-12), ("bonus", 2 * k * 0.001)):
            best, score = _brute_best(pool, target, tol, k, objective, inner)
            got = BB.build_parlays(pool, target, tol=tol, max_legs=k, top=1, objective=objective)
            if best is None:
                continue
            assert got, (seed, target, objective)
            tgt = BB.american_to_decimal(target)
            assert tgt * (1 - tol) - 1e-9 <= got[0]["decimal"] <= tgt * (1 + tol) + 1e-9
            assert score(got[0]) >= score(best) * (1 - slack), (seed, target, objective, score(got[0]), score(best))


def test_confidence_sequence_formula_and_coverage():
    np = pytest.importorskip("numpy")
    cs = BB.confidence_sequence([1.0, 0.0] * 50, [1.0] * 100, plan_range=1.0)
    rho = BB._rho(BB.CS_PLAN_N * 0.25, 0.05)
    assert 0.11 * BB.CS_PLAN_N * 0.25 < rho < 0.13 * BB.CS_PLAN_N * 0.25
    half = math.sqrt((25 + rho) * math.log((25 + rho) / (rho * 0.05 ** 2))) / 100
    assert math.isclose(cs["mean"], 0.5) and math.isclose(cs["hi"] - cs["mean"], half) and math.isclose(cs["mean"] - cs["lo"], half)
    wider = BB.confidence_sequence([1.0, 0.0] * 50, [1.0] * 100, plan_range=1.0, groups=[i // 4 for i in range(100)], corr=0.03)
    assert wider["hi"] - wider["lo"] > cs["hi"] - cs["lo"]
    assert BB.confidence_sequence([], [], 1.0)["mean"] is None
    # coverage at every look at once: 400 seasons of 300 bets winning 55%; the range may miss 0.55 at any look in at most ~5% of them
    rng = np.random.default_rng(7)
    t = np.arange(1, 301)
    v = 0.25 * t
    h = np.sqrt((v + rho) * np.log((v + rho) / (rho * 0.05 ** 2))) / t
    misses = 0
    for _ in range(400):
        m = np.cumsum(rng.random(300) < 0.55) / t
        misses += bool(np.any(np.abs(m - 0.55) > h))
    assert misses / 400 <= 0.05
    one = BB.confidence_sequence(list((rng.random(300) < 0.55).astype(float)), [1.0] * 300, 1.0)
    assert math.isclose(one["hi"] - one["mean"], h[-1])


def test_consensus_moves_other_books_to_dk_number():
    same = BB.consensus_under(4.5, [("fanduel", 4.5, -105, -125)], sigma=1.4)
    assert math.isclose(same["p_cons"], BB.no_vig_under(-105, -125), rel_tol=1e-6) and same["n_books"] == 1 and same["p_pin"] is None
    higher = BB.consensus_under(4.5, [("pinnacle", 5.5, -110, -110)], sigma=1.4)     # 50% to stay under 5.5: under 4.5 is less likely
    assert higher["p_cons"] < 0.5 and math.isclose(higher["p_pin"], higher["p_cons"], rel_tol=1e-6)
    lower = BB.consensus_under(4.5, [("betmgm", 3.5, -110, -110)], sigma=1.4)
    assert lower["p_cons"] > 0.5
    two = BB.consensus_under(4.5, [("pinnacle", 5.5, -110, -110), ("betmgm", 3.5, -110, -110)], sigma=1.4)
    assert math.isclose(two["p_cons"], 0.5, abs_tol=1e-6) and two["n_books"] == 2     # symmetric moves cancel on the log-odds scale
    assert BB.consensus_under(4.5, [], sigma=1.4) == {"p_cons": None, "n_books": 0, "p_pin": None}


def test_weather_window_and_flags():
    from datetime import datetime, timezone

    from dfs import weather as WX
    times = [f"2026-12-06T{h:02d}:00" for h in range(15, 24)]
    wind = [5, 6, 7, 10, 12, 14, 16, 30, 30]                       # 18:00-21:00 UTC: 10, 12, 14, 16 -> 13.0
    rain = [0.5, 0.5, 0.5, 0.0, 0.02, 0.03, 0.01, 0.4, 0.4]       # -> 0.06
    temp = [40, 40, 40, 31.6, 33, 34, 35, 36, 37]
    w = WX.window_summary(times, temp, rain, wind, datetime(2026, 12, 6, 18, 25, tzinfo=timezone.utc))
    assert w == {"wind": 13.0, "rain": 0.06, "temp": 32.0}
    assert WX.flags(w) == {"windy": True, "wet": True, "freezing": True}
    assert WX.flags({"wind": 12.5, "rain": 0.04, "temp": 33}) == {"windy": False, "wet": False, "freezing": False}
    assert WX.flags({"wind": 12.6, "rain": None, "temp": None})["windy"]
    assert WX.window_summary(times, temp, rain, wind, datetime(2026, 12, 7, 18, 0, tzinfo=timezone.utc)) is None
    assert WX.label({"outdoor": False, "roof": "dome"}) == "dome" and WX.label(None) == ""
    assert WX.label({"outdoor": True, **w, **WX.flags(w)}) == "\U0001f4a8 13 mph \U0001f327 0.06 in \U0001f976 32°F"
    assert WX.label({"outdoor": True, "wind": 5.0, "rain": 0.0, "temp": 50.0, "windy": False, "wet": False, "freezing": False}) == ""


def _graded_single(i, result, price=-113, game=None):
    return {**_leg(i, price=price, game=game), "team": "KC", "result": result, "p_model": 0.58, "p_market": 0.53}


def test_live_record_status_and_weeks(monkeypatch):
    weeks = {12: {"singles": [_graded_single(0, "win")] * 50},          # before the start week: not counted
             13: {"singles": [_graded_single(i, "win" if i % 5 < 3 else "loss", game=f"G{i // 3}") for i in range(40)]
                  + [_graded_single(99, "push"), _graded_single(98, "void")]},
             14: {"singles": [_graded_single(i, "win" if i % 2 else "loss", game=f"H{i // 3}") for i in range(30)]}}
    monkeypatch.setattr(BB, "load_week", lambda w: weeks.get(w))
    rec = BB.live_record(weeks=[12, 13, 14])
    assert rec["n"] == 70 and rec["wins"] == 24 + 15
    assert [w["Week"] for w in rec["weeks"]] == [13, 14] and rec["weeks"][0]["Bets"] == 40
    assert rec["win"]["lo"] < rec["win"]["mean"] < rec["win"]["hi"] and rec["status"] == "open" and rec["bar55"] == "not decided yet"
    assert math.isclose(rec["units"], 39 * 100 / 113 - 31, abs_tol=0.01)
    lose = {13: {"singles": [_graded_single(i, "loss", game=f"G{i}") for i in range(300)]}}
    monkeypatch.setattr(BB, "load_week", lambda w: lose.get(w))
    assert BB.live_record(weeks=[13])["status"] == "stop" and BB.live_record(weeks=[13])["bar55"].startswith("missed")
    good = {13: {"singles": [_graded_single(i, "win" if i % 10 < 7 else "loss", game=f"G{i}") for i in range(1500)]}}
    monkeypatch.setattr(BB, "load_week", lambda w: good.get(w))
    assert BB.live_record(weeks=[13])["status"] == "confirmed" and BB.live_record(weeks=[13])["bar55"].startswith("met")
    assert BB.live_record(weeks=[]) == {"n": 0, "weeks": []}


def test_forward_checks_split_the_tracked_rows(monkeypatch):
    def row(i, market, result, windy=False, wet=False, p_cons=None):
        return {"player": f"P{i}", "team": "KC", "game": f"G{i}", "market": market, "line": 4.5, "price": -113, "p_market": 0.53,
                "p_cons": p_cons, "windy": windy, "wet": wet, "result": result}
    tracked = ([row(0, "rec yds", "win", windy=True), row(1, "receptions", "loss", wet=True), row(2, "receptions", "win"),
                row(3, "rush yds", "win", windy=True), row(4, "rec yds", "void", windy=True)]
               + [row(10 + i, "rec yds", "win", p_cons=0.56) for i in range(3)] + [row(20, "rec yds", "loss", p_cons=0.50)])
    monkeypatch.setattr(BB, "load_week", lambda w: {"tracked": tracked} if w == 13 else None)
    out = {c["Check"]: c for c in BB.forward_checks(weeks=[13])}
    flagged = out["Weather: receiving UNDERs, forecast windy or wet"]
    assert flagged["Bets"] == 2 and flagged["Win %"] == 50.0 and flagged["Price's fair %"] == 53.0
    assert out["Weather: receiving UNDERs, the rest"]["Bets"] == 5                  # rush yds and the void are left out
    assert out["Consensus: other books like the UNDER more than DK"]["Bets"] == 3
    assert out["Consensus: other books like it less or the same"]["Win %"] == 0.0


def test_refresh_weather_changes_only_the_weather(monkeypatch, tmp_path):
    from datetime import datetime, timedelta, timezone
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")  # noqa: E731
    now = datetime.now(timezone.utc)
    games = {"later": ("Away Team", "Home Team", iso(now + timedelta(hours=5))), "earlier": ("Old Away", "Old Home", iso(now - timedelta(hours=1)))}
    monkeypatch.setattr(BB, "PULL_DIR", tmp_path)
    calm = {"outdoor": True, "wind": 5.0, "rain": 0.0, "temp": 50.0, "windy": False, "wet": False, "freezing": False}
    for gid, (a, h, ct) in games.items():
        (tmp_path / f"2026_wk13_{gid}.json").write_text(json.dumps({"event": {"id": gid, "away_team": a, "home_team": h, "commence_time": ct},
                                                                    "pulled_at": iso(now), "odds": {}, "weather": calm}))
    windy = {"outdoor": True, "roof": "outdoors", "wind": 16.0, "rain": 0.0, "temp": 45.0, "windy": True, "wet": False, "freezing": False}
    monkeypatch.setattr(BB, "_event_weather", lambda s, w, e: dict(windy))
    single = lambda i, g: {**_leg(i, game=g), "team": "KC", "p_market": 0.53, "ctx": {}, "big_dog": False, "our_med": 3.9}  # noqa: E731
    week = {"week": 13, "meta": {}, "singles": [single(0, "Away Team @ Home Team"), single(1, "Old Away @ Old Home")],
            "pool": [single(0, "Away Team @ Home Team")], "tickets": {"single": {"legs": [single(0, "Away Team @ Home Team")]}, "p300": None},
            "tracked": [{"game": "Away Team @ Home Team", "windy": False, "wet": False}, {"game": "Old Away @ Old Home", "windy": False}]}
    path = tmp_path / "best_bets_week13.json"
    path.write_text(json.dumps(week))
    monkeypatch.setattr(BB, "week_path", lambda w: path)
    res = BB.refresh_weather(2026, 13, say=lambda *a: None)
    assert res["games"] == 1 and len(res["changed"]) == 1 and "16 mph" in res["changed"][0]
    out = json.loads(path.read_text())
    assert out["singles"][0]["wx"]["windy"] and "forecast wind 16 mph" in out["singles"][0]["why"]
    assert "wx" not in out["singles"][1]                                             # kicked off: left as it was
    assert out["tickets"]["single"]["legs"][0]["wx"]["windy"] and out["pool"][0]["wx"]["windy"]
    assert out["tracked"][0]["windy"] and not out["tracked"][1]["windy"]
    assert [s["p_model"] for s in out["singles"]] == [0.58, 0.58] and out["meta"].get("weather_at")
    assert BB.refresh_weather(2026, 13, say=lambda *a: None)["changed"] == []         # the same forecast again: nothing to push


def test_in_price_part_is_the_rule_without_the_projection():
    rule = {**RULE, "min_line": {"rec yds": 16.0}, "max_vac_tgt": {"receptions": 0.08}}
    assert BB.in_price_part("receptions", -120, rule, line=3.5) and not BB.in_price_part("receptions", -160, rule, line=3.5)
    assert not BB.in_price_part("rec yds", -120, rule, line=15.5) and not BB.in_price_part("receptions", -120, rule, line=3.5, vac_tgt=0.2)
    for z in (-0.6, -0.2, 0.3):
        assert BB.in_rule("receptions", -120, z, rule, line=3.5) == (BB.in_price_part("receptions", -120, rule, line=3.5) and -0.5 <= z < 0)


def test_best_single_needs_positive_value():
    pool = BB.legs_from_records([_leg(0, price=-200, p=0.6), _leg(1, price=-115, p=0.59)])
    t = BB.best_single(pool)
    assert t and t["legs"][0]["player"] == "P1"                    # the -200 leg has p 0.6 but negative value at that price
    assert BB.best_single(BB.legs_from_records([_leg(0, price=-200, p=0.6)])) is None


AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _week(graded: bool = False) -> dict:
    wx = {"outdoor": True, "wind": 15.0, "rain": 0.0, "temp": 40.0, "windy": True, "wet": False, "freezing": False}
    legs = [dict(_leg(i), team="KC", opp="LA", tier="B", why="DK -115", p_market=0.52, ev=0.08, kickoff="Sun 1:00 PM ET",
                 p_cons=0.55 if i % 2 else None, n_books=6 if i % 2 else 0, wx=wx if i < 4 else {"outdoor": False, "roof": "dome"})
            for i in range(8)]
    if graded:
        for i, l in enumerate(legs):
            l["result"] = "win" if i % 3 else "loss"
    pool = BB.legs_from_records(legs)
    tracked = [{"player": l["player"], "team": "KC", "game": l["game"], "market": "rec yds", "line": 40.5, "price": -113, "p_market": 0.53,
                "p_cons": l["p_cons"], "windy": i < 4, "wet": False, **({"result": l["result"]} if graded else {})} for i, l in enumerate(legs)]
    return json.loads(json.dumps({"season": 2026, "week": 13, "meta": {"lines_pulled_at": "Wed", "generated_at": "Wed", "n_lines": 200,
                                                                     "weather_at": "Sun Dec 6, 11:00 AM ET"},
                                  "rule": {"text": "UNDER only"}, "singles": legs, "pool": pool,
                                  "tickets": {"single": BB.best_single(pool), "p300": BB.build_parlays(pool, 300, top=1)[0], "p5000": None},
                                  "record": {"summary_md": "audit", "table": [{"Test": "x", "Bets": 10, "Win %": 60.0}]},
                                  "forward": BB.FORWARD, "tracked": tracked}))


def _screen():
    import json as _json
    import os

    from dfs import best_bets as _BB
    from dfs import best_bets_view as V
    _BB.load_week = lambda w: _json.loads(os.environ["BB_WEEK"]) if os.environ.get("BB_WEEK") else None
    _BB.saved_weeks = lambda: [int(w) for w in os.environ.get("BB_SAVED", "").split(",") if w]
    V.render(13)


def test_screen_renders_a_saved_week(monkeypatch):
    monkeypatch.setenv("BB_WEEK", json.dumps(_week()))
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Single most likely to win" in text and "Parlay near +300" in text and "Bonus-bet ticket near +5000" in text
    assert any("How to bet these" in i.value for i in at.info)
    assert any("Nothing fits" in i.value for i in at.info)            # the +5000 ticket is empty in this fixture
    assert len(at.dataframe) >= 3


def test_screen_shows_the_new_columns_and_an_empty_live_record(monkeypatch):
    monkeypatch.setenv("BB_WEEK", json.dumps(_week()))
    monkeypatch.delenv("BB_SAVED", raising=False)
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    cols = set().union(*[set(d.value.columns) for d in at.dataframe])
    assert {"Other books %", "Weather"} <= cols
    singles = next(d.value for d in at.dataframe if "Weather" in d.value.columns)
    assert "\U0001f4a8 15 mph" in set(singles["Weather"]) and "dome" in set(singles["Weather"]) and "55% (6)" in set(singles["Other books %"])
    assert any("No graded week since week 13" in i.value for i in at.info)
    assert any("Weather forecast as of Sun Dec 6" in c.value for c in at.caption)


def test_screen_shows_the_live_record_once_graded(monkeypatch):
    monkeypatch.setenv("BB_WEEK", json.dumps(_week(graded=True)))
    monkeypatch.setenv("BB_SAVED", "13")
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Live record since week 13" in text and "8 bets, 5 won" in text and "Forward checks" in text
    assert any("Not decided yet" in i.value for i in at.info)


def test_screen_without_a_saved_week(monkeypatch):
    monkeypatch.delenv("BB_WEEK", raising=False)
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    assert any("No recommendations saved" in i.value for i in at.info)


@pytest.mark.parametrize("argv", [["--help"], ["-h"], ["13", "--help"], ["13", "--bogus"], ["--floor5000"]])
def test_help_and_unknown_options_never_buy_lines(monkeypatch, capsys, argv):
    """`--help` used to fall through to a full pull (39 credits); an unknown flag must not buy either."""
    def no_pull(*a, **k):
        raise AssertionError("pull() must not run")
    monkeypatch.setattr(BB, "pull", no_pull)
    code = BB.main(argv)
    out = capsys.readouterr().out
    if "--help" in argv or "-h" in argv:
        assert code == 0 and "Recommended bets" in out
    else:
        assert code == 2 and "nothing bought" in out


def test_bet_at_takes_fanduel_only_when_its_number_or_price_is_better():
    base = {"line": 45.5, "price": -115}
    assert BB.bet_at({**base, "fd_line": 45.5, "fd_under_price": -108}, RULE) == {"book": "FanDuel", "line": 45.5, "price": -108}
    assert BB.bet_at({**base, "fd_line": 45.5, "fd_under_price": -120}, RULE)["book"] == "DraftKings"          # same number, worse price
    assert BB.bet_at({**base, "fd_line": 46.5, "fd_under_price": -130}, RULE)["book"] == "FanDuel"             # higher number inside the window
    assert BB.bet_at({**base, "fd_line": 46.5, "fd_under_price": -160}, RULE)["book"] == "DraftKings"          # higher number, price outside it
    assert BB.bet_at({**base, "fd_line": 44.5, "fd_under_price": +100}, RULE)["book"] == "DraftKings"          # a lower number is worse for an UNDER
    assert BB.bet_at({**base, "fd_line": float("nan"), "fd_under_price": float("nan")}, RULE) == {"book": "DraftKings", "line": 45.5, "price": -115}
    assert BB.bet_at(base, RULE)["book"] == "DraftKings"


def test_grade_scores_a_player_who_played_without_a_stat_line_as_zero(monkeypatch, tmp_path):
    import pandas as pd
    from matchup_model.opp import data as D
    pw = pd.DataFrame([{"season": 2026, "week": 13, "player_display_name": "Has Line", "team": "KC", "receptions": 3, "receiving_yards": 30.0,
                        "rushing_yards": 0.0}])
    sn = pd.DataFrame([{"season": 2026, "week": 13, "player": "Played Blank", "team": "KC", "offense_snaps": 39.0},
                       {"season": 2026, "week": 13, "player": "Other Team", "team": "LA", "offense_snaps": 20.0}])
    monkeypatch.setattr(D, "player_weeks", lambda: pw)
    monkeypatch.setattr(D, "snaps", lambda: sn)
    leg = lambda player, line=2.5, team="KC", **k: {"player": player, "team": team, "market": "receptions", "side": "under", "line": line,  # noqa: E731
                                                    "price": -115, "game": "LA @ KC", **k}
    week = {"singles": [leg("Has Line"), leg("Played Blank", bet={"book": "FanDuel", "line": 3.5, "price": -120}), leg("Not Active"),
                        leg("Other Team", team="KC"), leg("Has Line", bet={"book": "FanDuel", "line": 3.0, "price": -110})],
            "tickets": {}}
    path = tmp_path / "w.json"
    monkeypatch.setattr(BB, "load_week", lambda w: json.loads(json.dumps(week)))
    monkeypatch.setattr(BB, "week_path", lambda w: path)
    BB.grade(13)
    got = json.loads(path.read_text(encoding="utf-8"))["singles"]
    assert [r["result"] for r in got] == ["loss", "win", "void", "void", "loss"]     # 3 vs 2.5; 0 vs 2.5; never played; snaps were for LA
    assert got[1]["actual"] == 0.0 and got[1]["bet"]["result"] == "win" and got[4]["bet"]["result"] == "push"


def test_live_record_counts_units_at_the_book_shown(monkeypatch):
    singles = [{"player": "A", "game": "G1", "price": -110, "result": "win", "bet": {"book": "FanDuel", "line": 4.5, "price": +100, "result": "win"}},
               {"player": "B", "game": "G2", "price": -110, "result": "loss", "bet": {"book": "FanDuel", "line": 5.5, "price": -120, "result": "push"}},
               {"player": "C", "game": "G3", "price": -110, "result": "win"}]
    monkeypatch.setattr(BB, "load_week", lambda w: {"singles": singles} if w == 13 else None)
    live = BB.live_record(weeks=[13])
    assert live["n"] == 3 and live["n_fanduel"] == 2
    assert live["units"] == round(2 * (100 / 110) - 1, 2) and live["units_bet"] == round(1.0 + 0.0 + 100 / 110, 2)


def test_screen_lists_singles_by_kickoff_with_the_book_to_bet_at(monkeypatch):
    week = _week()
    for i, l in enumerate(week["singles"]):
        l["commence"] = f"2026-12-13T{18 + (7 - i) % 4:02d}:00:00Z"
        l["bet"] = {"book": "FanDuel", "line": 5.5, "price": -110} if i == 0 else {"book": "DraftKings", "line": 4.5, "price": -115}
    monkeypatch.setenv("BB_WEEK", json.dumps(week))
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    singles = next(d.value for d in at.dataframe if "Weather" in d.value.columns)
    assert "Bet at" in singles.columns and "Confidence" not in singles.columns
    assert "FanDuel 5.5 -110" in set(singles["Bet at"])
    kick = [week["singles"][int(b.split()[0][1:])]["commence"] for b in singles["Bet"]]
    assert kick == sorted(kick)
