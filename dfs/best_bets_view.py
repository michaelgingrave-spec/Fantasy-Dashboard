"""Recommended Bets screen: only the bets the audited model recommends this week, the weekend's three tickets, and a parlay builder.

Everything shown is read from data/dfs/props/best_bets_week{N}.json, written by `python -m dfs.best_bets` (pull ten books' lines, score every
DraftKings prop, pick, build the tickets; the weather is re-checked hourly 10 AM-2 PM ET on Sundays). The screen does no betting and no paid
pulls; it only reads those files and does parlay arithmetic, so it runs on the deployed app without the Odds API key or any heavy library. How the
model was chosen, and its out-of-sample record, is in matchup_model/best_bets_report.md and in the "Track record" section at the bottom of the
screen, which also follows the live record since week 13 with ranges that stay valid however often they are checked.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dfs import best_bets as BB
from dfs import weather as WX
from dfs import wr2_watch as W2


def _pct(x) -> str:
    return "" if x is None else f"{100 * x:.1f}%"


def _cons(r: dict) -> str:
    p, n = r.get("p_cons"), r.get("n_books")
    if p is None or p != p:                      # missing, or NaN after a round trip through a DataFrame
        return ""
    return f"{100 * p:.0f}% ({int(n) if n == n and n is not None else '?'})"


def _fmt_price(p) -> str:
    try:
        p = int(p)
    except (TypeError, ValueError):
        return ""
    return f"+{p}" if p > 0 else str(p)


HOW_TO_BET = (
    "**How to bet these** (tested on the 2025 and 2026 closing lines: `matchup_model/research/how_to_bet_report.md` and "
    "`bet_timing_report.md`)\n\n"
    "1. **Real money: bet the singles, the same stake on each.** The win chance does not pick better bets inside this list (2026: the "
    "singles at 61%+ earned +1.9%, the rest +12% to +23%; staking more on the higher chances earned less than flat stakes), so any 6-8 of "
    "them are as good as the top 6-8.\n"
    "2. **Bonus bets: the long parlay.** A bonus bet pays only the winnings: about \\$0.49 per bonus dollar on a single, about "
    "\\$1.30 on a 5-7 leg ticket of these UNDERs. With real money, parlays raise the average but lose most seasons.\n"
    "3. **Bet at the book shown.** FanDuel when it has a higher number, or the same number at a better price: about +0.5 to +1 point of "
    "return per bet.\n"
    "4. **Place them close to kickoff.** Closing prices beat Wednesday's by about 1-4 points per bet, and a late bet knows who is out: "
    "re-pull Saturday night or Sunday morning, then bet.")


def _bet_text(r: dict) -> str:
    """Where to place it: DraftKings, or FanDuel's number and price when FanDuel is better (BB.bet_at)."""
    b = r.get("bet")
    if not isinstance(b, dict) or b.get("book", "DraftKings") == "DraftKings":
        return "DraftKings"
    return f"{b['book']} {float(b['line']):g} {_fmt_price(b['price'])}"


def _leg_text(leg: dict) -> str:
    return f"{leg['player']} {leg['side'].upper()} {leg['line']:g} {leg['market']}"


def _ticket_card(title: str, t: dict | None, stake: float, bonus: bool = False) -> None:
    st.markdown(f"#### {title}")
    if not t:
        st.info("Nothing fits this ticket from this week's recommended pool yet (lines may not be posted). Re-run after the next pull.")
        return
    price = t["american"]
    # "\$": Streamlit markdown reads text between two plain dollar signs as LaTeX math
    pays = (f"a \\${stake:,.0f} bonus bet wins \\${stake * (t['decimal'] - 1):,.0f}" if bonus
            else f"\\${stake:,.0f} returns \\${stake * t['decimal']:,.0f}")
    better = _bet_text(t["legs"][0]) if len(t["legs"]) == 1 else "DraftKings"
    st.markdown(f"**{_fmt_price(price)}** at DraftKings · {len(t['legs'])} leg{'s' if len(t['legs']) != 1 else ''} · "
                f"model hit chance **{100 * t['p_model']:.1f}%** (the price implies {100 * t['p_implied']:.1f}%) · {pays}"
                + (f" · **better at {better}**" if better != "DraftKings" else ""))
    rows = [{"Leg": _leg_text(l), "Game": l["game"], "DK price": _fmt_price(l["price"]), "Model %": round(100 * l["p_model"], 1),
             "Why": l.get("why", "")} for l in t["legs"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render(week: int) -> None:
    st.header("✅ Recommended Bets")
    data = BB.load_week(week)
    if data is None:
        st.info(f"No recommendations saved for week {week} yet. They are built offline with `python -m dfs.best_bets {week}` "
                "(pulls DraftKings + FanDuel lines and scores every prop), then pushed.")
        weeks = BB.saved_weeks()
        if weeks:
            st.caption("Saved weeks: " + ", ".join(str(w) for w in weeks))
        return

    meta = data.get("meta", {})
    st.caption(f"Week {data['week']} · lines pulled {meta.get('lines_pulled_at', '?')} · built {meta.get('generated_at', '?')} · "
               f"{meta.get('n_lines', 0)} DraftKings props scored, {len(data.get('singles', []))} recommended. "
               "Bets are on DraftKings; injury news after the pull is not in these numbers."
               + (f" Weather forecast as of {meta['weather_at']} (re-checked hourly 10 AM-2 PM ET on Sundays)." if meta.get("weather_at") else ""))
    rule = data.get("rule", {})
    if rule:
        st.caption(f"Rule: {rule.get('text', '')}")
    st.info(HOW_TO_BET)

    s1, s2 = st.columns([1, 2])
    stake = float(s1.number_input("Stake per ticket ($)", 1.0, 10_000.0, 50.0, 5.0, key="bb_stake"))
    bonus = s2.checkbox("DraftKings bonus bets (a win pays only the winnings, not the stake)", value=True, key="bb_bonus")
    tickets = data.get("tickets", {})
    c1, c2, c3 = st.columns(3)
    with c1:
        _ticket_card("1 · Single most likely to win", tickets.get("single"), stake, bonus)
    with c2:
        _ticket_card("2 · Parlay near +300", tickets.get("p300"), stake, bonus)
    with c3:
        _ticket_card("3 · Bonus-bet ticket near +5000", tickets.get("p5000"), stake, bonus)
    st.caption("Model hit chance multiplies the legs' probabilities (legs are on different games, so they are close to independent). The two "
               "parlays are picked for the most expected winnings on a bonus bet and are priced at DraftKings (a parlay cannot mix books). "
               "A +5000 ticket is a long shot by design: expect it to miss most weeks. The single is the one most likely to win, not a better "
               "bet than the other singles: with real money, bet the singles at the same stake.")

    st.subheader("All recommended singles")
    singles = pd.DataFrame(data.get("singles", []))
    if singles.empty:
        st.info("No prop clears the rule this week (yet).")
    else:
        if "commence" in singles:                          # by kickoff: the win chance does not rank them (see How to bet these)
            singles = singles.sort_values(["commence", "game", "player"], kind="stable").reset_index(drop=True)
        recs = singles.to_dict("records")
        show = pd.DataFrame({
            "Bet": singles.apply(_leg_text, axis=1), "Bet at": [_bet_text(r) for r in recs], "Game": singles["game"],
            "Kickoff": singles.get("kickoff", ""),
            "DK price": singles["price"].map(_fmt_price), "Model %": (100 * singles["p_model"]).round(1),
            "Market %": (100 * singles["p_market"]).round(1), "Other books %": [_cons(r) for r in recs],
            "Weather": [WX.label(r.get("wx") if isinstance(r.get("wx"), dict) else None) for r in recs],
            "Edge (EV %)": (100 * singles["ev"]).round(1), "Why": singles.get("why", ""),
        })
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Listed by kickoff. Bet at = DraftKings, or FanDuel's number and price when FanDuel has a higher number or a better price. "
                   "Model % = this model's chance the bet wins; Market % = DraftKings' own no-vig chance; Other books % = the other books' "
                   "average chance at DraftKings' number (how many books); Weather = the game's forecast when windy (12.6+ mph), wet "
                   "(0.05+ in) or freezing; Edge = expected return per $1 at the DK price. The other books and the weather are context and "
                   "forward checks only: neither has earned a place in Model % yet.")

    st.subheader("Build a parlay to a target price")
    a, b, c, d, e = st.columns(5)
    target = int(a.number_input("Target odds (American)", 100, 100_000, 300, 50, key="bb_target"))
    tol = float(b.slider("Allowed miss on the price (%)", 5, 50, 20, 5, key="bb_tol")) / 100
    max_legs = int(c.number_input("Most legs", 1, 12, 8, 1, key="bb_maxlegs"))
    pool_n = int(d.number_input("Pool (top N singles)", 5, 80, 40, 5, key="bb_pool"))
    objective = e.selectbox("Rank by", list(BB.OBJECTIVES), index=2 if bonus else 0, format_func=lambda k: BB.OBJECTIVES[k].split(" (")[0],
                            key="bb_objective")
    pool = BB.legs_from_records(data.get("pool", data.get("singles", [])))[:pool_n]
    found = BB.build_parlays(pool, target, tol=tol, max_legs=max_legs, top=3, objective=objective)
    if not found:
        st.info("No combination of recommended legs (one per game) lands in that price window. Widen the window or the pool.")
    for i, t in enumerate(found, 1):
        _ticket_card(f"Option {i}", t, stake, bonus)

    _wr2_section(data)

    rec = data.get("record")
    if rec:
        st.subheader("Track record")
        st.markdown(rec.get("summary_md", ""))
        tbl = rec.get("table")
        if tbl:
            st.dataframe(pd.DataFrame(tbl), hide_index=True, width="stretch")
    _live_section()


def _wr2_section(data: dict) -> None:
    """The WR2-vs-defense forward check (dfs/wr2_watch.py): this week's picks and their live record, kept apart from the recommended bets."""
    block = data.get("wr2") or {}
    live = BB.wr2_record()
    if not block and not live.get("n"):
        return
    st.subheader("Tracking: defenses vs the WR2 (not recommended yet)")
    logged = block.get("logged_at")
    st.caption((block.get("rule") or BB.FORWARD["wr2"]) + (f" Logged {BB._fmt_ts(logged)}." if logged else ""))
    picks = block.get("picks") or []
    if picks:
        graded = any(p.get("result") for p in picks)
        rows = [{"Bet": _leg_text(p), "Game": p["game"], "Kickoff": p.get("kickoff") or "", "DK price": _fmt_price(p["price"]),
                 "FanDuel": (f"{p['fd_line']:g} at {_fmt_price(p['fd_price'])}" if p.get("fd_line") is not None and p.get("fd_price") is not None
                             else ""),
                 "Defense vs WR2s this season": f"{p['opp']}: {p['def_unders']} of {p['def_n']} went under",
                 "Lines up": f"{p['spot']} ({W2.slot_pct(p['slot_share'])}% slot)" if p.get("spot") else "",
                 "Recommended single": ("same bet" if p.get("also_recommended") else "opposite (UNDER)" if p.get("against_single") else ""),
                 **({"Result": p.get("result") or ""} if graded else {})} for p in picks]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if any(p.get("spot") for p in picks):
            st.caption("Lines up = where the WR2 has run his routes this season (in brackets, the share from the slot). Not part of the rule: "
                       "the live record is split by it to check whether slot WR2s keep beating outside WR2s. 'opposite (UNDER)' = the "
                       "recommended singles hold the UNDER of the same line: the single has the audited record, and outside WR2 OVERs were "
                       "about break-even in the history.")
    else:
        st.info("No team's WR2 faces a qualifying defense this week (or the lines are not posted yet).")
    if live.get("n"):
        r = live["roi"]
        st.markdown(f"Since week {BB.FORWARD_START_WEEK}: **{live['n']} bets, {live['wins']} won, {live['units']:+.2f} units** at 1 unit per "
                    f"bet ({100 * r['mean']:+.1f}% per bet; range that holds however often it is checked {100 * r['lo']:+.1f}% to "
                    f"{100 * r['hi']:+.1f}%).")
        st.dataframe(pd.DataFrame(live["sides"]), hide_index=True, width="stretch")
        if live.get("spots"):
            st.dataframe(pd.DataFrame(live["spots"]), hide_index=True, width="stretch")


def _live_section() -> None:
    st.markdown(f"#### Live record since week {BB.FORWARD_START_WEEK}")
    live = BB.live_record()
    if not live.get("n"):
        st.info(f"No graded week since week {BB.FORWARD_START_WEEK} yet. After each week: `python -m dfs.best_bets --grade <week>`.")
    else:
        w, r = live["win"], live["roi"]
        st.markdown(f"**{live['n']} bets, {live['wins']} won ({_pct(w['mean'])}), {live['units']:+.2f} units** at 1 unit per bet "
                    f"({100 * r['mean']:+.1f}% per bet). The model expected {_pct(live.get('expected_win'))}; DraftKings' prices "
                    f"{_pct(live.get('fair_win'))}.")
        st.markdown(f"95% range that holds however often it is checked: win rate {_pct(max(0.0, w['lo']))} to {_pct(min(1.0, w['hi']))}, "
                    f"return {100 * r['lo']:+.1f}% to {100 * r['hi']:+.1f}% per bet. The 55% bar: {live['bar55']}.")
        if live.get("n_fanduel"):
            st.markdown(f"At the book shown (FanDuel's number on {live['n_fanduel']} of them): **{live['units_bet']:+.2f} units**.")
        (st.success if live["status"] == "confirmed" else st.error if live["status"] == "stop" else st.info)(live["status_text"])
        st.dataframe(pd.DataFrame(live["weeks"]), hide_index=True, width="stretch")
    checks = BB.forward_checks()
    if any(c.get("Bets") for c in checks):
        st.markdown("**Forward checks (registered 2026-12-02, decided after week 18)**")
        st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
    st.caption("Why these ranges are wide: a bet that wins 58% of the time at -113 returns about +9% on average, but each bet swings -100% "
               "to +88%, so a few hundred bets cannot yet tell +9% from 0. The range is a confidence sequence (Howard, Ramdas, McAuliffe & "
               "Sekhon 2021): unlike an ordinary 95% interval, checking it every week does not raise the false-alarm rate. Rules: "
               + BB.FORWARD["live"] + " Weather check: " + BB.FORWARD["weather"] + " Consensus check: " + BB.FORWARD["consensus"])
