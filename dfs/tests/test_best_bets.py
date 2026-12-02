"""Recommended Bets: price arithmetic, the parlay search, the rule's edges, the calibration's direction, and the screen rendering a saved week."""
from __future__ import annotations

import json
import math

import pytest

from dfs import best_bets as BB

COEF = {"const": 0.05, "x_mkt": 0.93, "agree": 0.23, "strong_under": -0.40, "m_rec": 0.0, "m_rush": 0.03}
RULE = {"markets": ["rec yds", "receptions", "rush yds"], "side": "under", "price_lo": -149, "price_hi": -105, "z_lo": -0.5, "z_hi": 0.0}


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


def test_best_single_needs_positive_value():
    pool = BB.legs_from_records([_leg(0, price=-200, p=0.6), _leg(1, price=-115, p=0.59)])
    t = BB.best_single(pool)
    assert t and t["legs"][0]["player"] == "P1"                    # the -200 leg has p 0.6 but negative value at that price
    assert BB.best_single(BB.legs_from_records([_leg(0, price=-200, p=0.6)])) is None


AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _week() -> dict:
    legs = [dict(_leg(i), team="KC", opp="LA", tier="B", why="DK -115", p_market=0.52, ev=0.08, kickoff="Sun 1:00 PM ET") for i in range(8)]
    pool = BB.legs_from_records(legs)
    return json.loads(json.dumps({"season": 2026, "week": 13, "meta": {"lines_pulled_at": "Wed", "generated_at": "Wed", "n_lines": 200},
                                  "rule": {"text": "UNDER only"}, "singles": legs, "pool": pool,
                                  "tickets": {"single": BB.best_single(pool), "p300": BB.build_parlays(pool, 300, top=1)[0], "p5000": None},
                                  "record": {"summary_md": "audit", "table": [{"Test": "x", "Bets": 10, "Win %": 60.0}]}}))


def _screen():
    import json as _json
    import os

    from dfs import best_bets as _BB
    from dfs import best_bets_view as V
    _BB.load_week = lambda w: _json.loads(os.environ["BB_WEEK"]) if os.environ.get("BB_WEEK") else None
    _BB.saved_weeks = lambda: []
    V.render(13)


def test_screen_renders_a_saved_week(monkeypatch):
    monkeypatch.setenv("BB_WEEK", json.dumps(_week()))
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Highest-confidence single" in text and "Parlay near +300" in text
    assert any("Nothing fits" in i.value for i in at.info)            # the +5000 ticket is empty in this fixture
    assert len(at.dataframe) >= 3


def test_screen_without_a_saved_week(monkeypatch):
    monkeypatch.delenv("BB_WEEK", raising=False)
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    assert any("No recommendations saved" in i.value for i in at.info)
