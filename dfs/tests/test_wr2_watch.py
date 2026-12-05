"""The WR2-vs-defense tracking picks (dfs/wr2_watch.py) and how the Recommended Bets pipeline logs, grades and reports them."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from dfs import best_bets as BB
from dfs import wr2_watch as W

NOW = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
SUN = "2026-12-06T18:00:00Z"
THU = "2026-12-04T01:15:00Z"


_ORIGINAL = {"load_week": BB.load_week, "saved_weeks": BB.saved_weeks}     # captured at collection, before any test runs


@pytest.fixture(autouse=True)
def _real_week_loaders(monkeypatch):
    """The screen tests' app script swaps BB.load_week / BB.saved_weeks for stubs in this process (AppTest runs in-process); put the real
    ones back around every test so the order the tests run in does not matter."""
    for name, f in _ORIGINAL.items():
        monkeypatch.setattr(BB, name, f)


def test_wrs_are_ranked_by_yards_line_then_receptions_line_then_name():
    lines = pd.DataFrame([
        {"week": 3, "team": "NYJ", "nk": "zed", "market": "rec yds", "line": 40.5},
        {"week": 3, "team": "NYJ", "nk": "amy", "market": "rec yds", "line": 40.5},
        {"week": 3, "team": "NYJ", "nk": "bob", "market": "rec yds", "line": 40.5},
        {"week": 3, "team": "NYJ", "nk": "top", "market": "rec yds", "line": 70.5},
        {"week": 3, "team": "NYJ", "nk": "bob", "market": "receptions", "line": 4.5},
        {"week": 3, "team": "NYJ", "nk": "zed", "market": "receptions", "line": 3.5},
    ])
    r = W.rank_wrs(lines).set_index("nk")["rank"].to_dict()
    assert r == {"top": 1, "bob": 2, "zed": 3, "amy": 4}      # tie at 40.5: the receptions line, then (amy has none) last


def _season():
    """Defense NYG faces a WR2 in weeks 1-6 and holds five of six under; TEN lets five of six go over; one push is dropped."""
    lines, box = [], []
    for wk in range(1, 7):
        for team, opp, under in (("DAL", "NYG", wk != 6), ("WAS", "TEN", wk == 6)):
            for nk, yds_line, actual in ((f"{team}1".lower(), 80.5, 80), (f"{team}2".lower(), 40.5, 30 if under else 55)):
                lines.append({"week": wk, "player": nk, "market": "rec yds", "line": yds_line})
                box.append({"season": 2026, "week": wk, "position": "WR", "player_display_name": nk, "team": team, "opponent_team": opp,
                            "receiving_yards": actual, "receptions": 4})
    lines.append({"week": 7, "player": "dal2", "market": "rec yds", "line": 40.5})       # a later week is never counted
    box.append({"season": 2026, "week": 7, "position": "WR", "player_display_name": "dal2", "team": "DAL", "opponent_team": "NYG",
                "receiving_yards": 90, "receptions": 9})
    lines.append({"week": 2, "player": "dal3", "market": "rec yds", "line": 20.5})       # a WR3: not part of the WR2 record
    box.append({"season": 2026, "week": 2, "position": "WR", "player_display_name": "dal3", "team": "DAL", "opponent_team": "NYG",
                "receiving_yards": 99, "receptions": 9})
    return pd.DataFrame(lines), pd.DataFrame(box)


def test_defense_records_count_only_earlier_wr2_lines():
    lines, box = _season()
    rec = W.defense_records(2026, 7, lines=lines, box=box)
    assert rec[("NYG", "rec yds")] == (6, 5)
    assert rec[("TEN", "rec yds")] == (6, 1)
    d = W.graded_wr_lines(2026, 7, lines=lines, box=box)
    assert set(d[d["nk"] == "dal1"]["under"]) == {1}                                   # 80 vs 80.5
    lines.loc[lines["player"] == "dal1", "line"] = 80.0
    d = W.graded_wr_lines(2026, 7, lines=lines, box=box)
    assert d[d["nk"] == "dal1"].empty                                                   # a push is dropped


def _row(player, team, opp, market, line, price=-115, over=-105, commence=SUN, pos="WR", **kw):
    return {"player": player, "team": team, "opp": opp, "game": f"{team} @ {opp}", "kickoff": "Sun 1:00 PM ET", "commence": commence,
            "market": market, "line": line, "price": price, "over_price": over, "fd_line": line, "fd_under_price": -120, "fd_over_price": 100,
            "ctx": {"pos": pos}, "in_rule": kw.get("in_rule", False), "ev": kw.get("ev", 0.0)}


def test_picks_follow_the_cut_the_minimum_and_kickoff():
    rows = [_row("A1", "DAL", "NYG", "rec yds", 70.5), _row("A2", "DAL", "NYG", "rec yds", 45.5, in_rule=True, ev=0.05),
            _row("A2", "DAL", "NYG", "receptions", 3.5, price=-130, over=110),
            _row("B1", "WAS", "TEN", "rec yds", 60.5), _row("B2", "WAS", "TEN", "rec yds", 35.5, price=-110, over=-110, in_rule=True, ev=0.02),
            _row("C1", "KC", "LA", "rec yds", 60.5, commence=THU), _row("C2", "KC", "LA", "rec yds", 30.5, commence=THU),
            _row("T1", "NE", "BUF", "rec yds", 80.5, pos="TE"), _row("N2", "NE", "BUF", "rec yds", 30.5)]
    rec = {("NYG", "rec yds"): (11, 9), ("NYG", "receptions"): (4, 4), ("TEN", "rec yds"): (11, 1), ("LA", "rec yds"): (10, 9),
           ("BUF", "rec yds"): (10, 9)}
    from dfs.names import normalize_name
    ps = W.picks(rows, rec, NOW, slots={normalize_name("A2"): 0.71})
    got = {(p["player"], p["market"]): p for p in ps}
    assert set(got) == {("A2", "rec yds"), ("B2", "rec yds")}       # receptions: only 4 games; KC @ LA started; NE has one WR line
    a, b = got[("A2", "rec yds")], got[("B2", "rec yds")]
    assert (a["side"], a["price"], a["fd_price"], a["also_recommended"], a["wr1"]) == ("under", -115, -120, True, "A1")
    assert (b["side"], b["price"], b["fd_price"], b["also_recommended"], b["against_single"]) == ("over", -110, 100, False, True)
    assert a["against_single"] is False                           # an UNDER that is also a single agrees with it
    assert abs(a["p_market"] - 0.5108) < 0.001                   # -115 / -105, no vig
    assert (a["spot"], a["slot_share"], b["spot"], b["slot_share"]) == ("slot", 0.71, None, None)
    rec[("NYG", "rec yds")] = (10, 6)                             # 60%: neither side
    assert {p["player"] for p in W.picks(rows, rec, NOW)} == {"B2"}


def test_slot_share_counts_routes_from_earlier_weeks_only(monkeypatch, tmp_path):
    from matchup_model import config as MC
    head = [",Player Details,Player Details,Splits,Receiving,Alignment", "Season,Name,Team,WEEK,RTE,SLOT RTE %"]
    (tmp_path / "receiving-advanced_2026wk1-6_week.csv").write_text("\n".join(head + [
        "2026,League Avg,,,,",
        "2026,Amy Slot,NYJ,1,30,80",
        "2026,Amy Slot,NYJ,2,10,40",
        "2026,Bob Wide,NYJ,1,20,10",
        "2026,Amy Slot,NYJ,3,50,0"]) + "\n", encoding="utf-8")
    (tmp_path / "receiving-advanced_2025wk1-6_week.csv").write_text(        # another season is never mixed in
        "\n".join(head + ["2025,Bob Wide,NYJ,1,90,100"]) + "\n", encoding="utf-8")
    monkeypatch.setattr(MC, "DATA", tmp_path)
    from dfs.names import normalize_name
    got = W.slot_shares(2026, 3)
    assert got == {normalize_name("Amy Slot"): 0.7, normalize_name("Bob Wide"): 0.1}     # (24 + 4) / 40; week 3 is not earlier
    monkeypatch.setattr(MC, "DATA", tmp_path / "none")
    assert W.slot_shares(2026, 3) == {}
    assert [W.slot_pct(x) for x in (0.499, 0.5, 0.29, 0.72)] == [49, 50, 29, 72]      # never "outside (50%)"


def test_a_rebuild_keeps_the_picks_of_started_games():
    old = [{"game": "KC @ LA", "commence": THU, "player": "old", "market": "rec yds"},
           {"game": "DAL @ NYG", "commence": SUN, "player": "stale", "market": "rec yds"}]
    new = [{"game": "DAL @ NYG", "commence": SUN, "player": "fresh", "market": "rec yds"},
           {"game": "KC @ LA", "commence": THU, "player": "late", "market": "rec yds"}]
    assert [p["player"] for p in W.merge(old, new, NOW)] == ["old", "fresh"]


def test_grade_settles_overs_and_unders(monkeypatch, tmp_path):
    from matchup_model.opp import data as D
    path = tmp_path / "w.json"
    week = {"week": 13, "singles": [], "tracked": [], "tickets": {},
            "wr2": {"picks": [{"player": "Over Guy", "team": "WAS", "market": "rec yds", "side": "over", "line": 35.5, "price": -110},
                              {"player": "Under Guy", "team": "DAL", "market": "receptions", "side": "under", "line": 3.5, "price": -115},
                              {"player": "Push Guy", "team": "DAL", "market": "receptions", "side": "under", "line": 3.0, "price": -115},
                              {"player": "Gone Guy", "team": "DAL", "market": "receptions", "side": "over", "line": 2.5, "price": -115}]}}
    path.write_text(json.dumps(week), encoding="utf-8")
    box = pd.DataFrame([{"season": 2026, "week": 13, "player_display_name": n, "team": t, "receiving_yards": y, "receptions": r}
                        for n, t, y, r in (("Over Guy", "WAS", 60, 5), ("Under Guy", "DAL", 20, 2), ("Push Guy", "DAL", 30, 3))])
    monkeypatch.setattr(D, "player_weeks", lambda *a, **k: box)
    monkeypatch.setattr(BB, "load_week", lambda w: json.loads(path.read_text(encoding="utf-8")))
    monkeypatch.setattr(BB, "week_path", lambda w: path)
    BB.grade(13)
    res = {p["player"]: p["result"] for p in json.loads(path.read_text(encoding="utf-8"))["wr2"]["picks"]}
    assert res == {"Over Guy": "win", "Under Guy": "win", "Push Guy": "push", "Gone Guy": "void"}


def test_wr2_record_counts_graded_picks_by_side(monkeypatch):
    picks = [{"game": f"g{i}", "side": "under" if i % 2 else "over", "price": -110, "result": "win" if i % 3 else "loss",
              "spot": "slot" if i < 3 else ("outside" if i < 8 else None)} for i in range(9)]
    picks.append({"game": "g9", "side": "under", "price": -110, "result": "push"})
    monkeypatch.setattr(BB, "saved_weeks", lambda: [12, 13])
    monkeypatch.setattr(BB, "load_week", lambda w: {"wr2": {"picks": picks}} if w == 13 else {"wr2": {"picks": picks}})
    rec = BB.wr2_record()
    assert rec["n"] == 9 and rec["wins"] == 6                     # week 12 is before tracking started; the push is left out
    assert {s["Side"]: s["Bets"] for s in rec["sides"]} == {"UNDER": 4, "OVER": 5}
    assert {s["Lines up"]: (s["Bets"], s["Won"]) for s in rec["spots"]} == {"slot": (3, 2), "outside": (5, 3)}    # i = 0 and 3, 6 lost
    assert rec["status"] == "open" and rec["roi"]["lo"] < 0 < rec["roi"]["hi"]
    monkeypatch.setattr(BB, "load_week", lambda w: None)
    assert BB.wr2_record()["n"] == 0


AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _screen():
    import json as _json
    import os

    from dfs import best_bets as _BB
    from dfs import best_bets_view as V
    _BB.load_week = lambda w: _json.loads(os.environ["BB_WEEK"])
    _BB.saved_weeks = lambda: [13] if os.environ.get("BB_GRADED") else []
    V.render(13)


def _week(graded: bool) -> dict:
    p = {"player": "A2", "team": "DAL", "opp": "NYG", "game": "DAL @ NYG", "kickoff": "Sun 1:00 PM ET", "commence": SUN, "market": "rec yds",
         "side": "under", "line": 45.5, "price": -115, "p_market": 0.5, "fd_line": 45.5, "fd_price": -120, "wr1": "A1", "def_n": 11,
         "def_unders": 9, "def_rate": 0.818, "also_recommended": True, "slot_share": 0.72, "spot": "slot"}
    q = dict(p, player="B2", team="WAS", opp="TEN", game="WAS @ TEN", side="over", line=35.5, price=-110, fd_price=None, def_unders=1,
             also_recommended=False, against_single=True, slot_share=None, spot=None)
    if graded:
        p["result"], q["result"] = "win", "loss"
    return {"season": 2026, "week": 13, "meta": {}, "singles": [], "pool": [], "tickets": {},
            "wr2": {"rule": W.RULE_TEXT, "logged_at": "2026-12-05T12:00:00Z", "picks": [p, q]}}


@pytest.mark.parametrize("graded", [False, True])
def test_screen_shows_the_wr2_tracking_picks(monkeypatch, graded):
    monkeypatch.setenv("BB_WEEK", json.dumps(_week(graded)))
    if graded:
        monkeypatch.setenv("BB_GRADED", "1")
    else:
        monkeypatch.delenv("BB_GRADED", raising=False)
    at = AppTest.from_function(_screen).run(timeout=30)
    assert not at.exception
    assert any("defenses vs the WR2" in s.value for s in at.subheader)
    table = next(df.value for df in at.dataframe if "Defense vs WR2s this season" in df.value.columns)
    assert list(table["Bet"]) == ["A2 UNDER 45.5 rec yds", "B2 OVER 35.5 rec yds"]
    assert list(table["FanDuel"]) == ["45.5 at -120", ""]
    assert list(table["Lines up"]) == ["slot (72% slot)", ""]
    assert list(table["Recommended single"]) == ["same bet", "opposite (UNDER)"]
    assert ("Result" in table.columns) == graded
    assert any("1 won" in m.value for m in at.markdown) == graded
