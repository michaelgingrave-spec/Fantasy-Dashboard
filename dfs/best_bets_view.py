"""Recommended Bets screen: only the bets the audited model recommends this week, the weekend's three tickets, and a parlay builder.

Everything shown is read from data/dfs/props/best_bets_week{N}.json, written by `python -m dfs.best_bets` (pull DraftKings + FanDuel lines, score every
prop, pick, build the tickets). The screen does no betting and no paid pulls; it only reads that file and does parlay arithmetic, so it runs on the
deployed app without the Odds API key or any heavy library. How the model was chosen, and its out-of-sample record, is in
matchup_model/best_bets_report.md and in the "Track record" section at the bottom of the screen.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from dfs import best_bets as BB


def _fmt_price(p) -> str:
    try:
        p = int(p)
    except (TypeError, ValueError):
        return ""
    return f"+{p}" if p > 0 else str(p)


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
    st.markdown(f"**{_fmt_price(price)}** at DraftKings · {len(t['legs'])} leg{'s' if len(t['legs']) != 1 else ''} · "
                f"model hit chance **{100 * t['p_model']:.1f}%** (the price implies {100 * t['p_implied']:.1f}%) · {pays}")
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
               "Bets are on DraftKings; injury news after the pull is not in these numbers.")
    rule = data.get("rule", {})
    if rule:
        st.caption(f"Rule: {rule.get('text', '')}")

    s1, s2 = st.columns([1, 2])
    stake = float(s1.number_input("Stake per ticket ($)", 1.0, 10_000.0, 50.0, 5.0, key="bb_stake"))
    bonus = s2.checkbox("DraftKings bonus bets (a win pays only the winnings, not the stake)", value=True, key="bb_bonus")
    tickets = data.get("tickets", {})
    c1, c2, c3 = st.columns(3)
    with c1:
        _ticket_card("1 · Highest-confidence single", tickets.get("single"), stake, bonus)
    with c2:
        _ticket_card("2 · Parlay near +300", tickets.get("p300"), stake, bonus)
    with c3:
        _ticket_card("3 · Big ticket near +5000", tickets.get("p5000"), stake, bonus)
    st.caption("Model hit chance multiplies the legs' probabilities (legs are on different games, so they are close to independent). The two "
               "parlays are picked for the most expected winnings on a bonus bet. A +5000 ticket is a long shot by design: expect it to miss most weeks.")

    st.subheader("All recommended singles")
    singles = pd.DataFrame(data.get("singles", []))
    if singles.empty:
        st.info("No prop clears the rule this week (yet).")
    else:
        show = pd.DataFrame({
            "Bet": singles.apply(_leg_text, axis=1), "Game": singles["game"], "Kickoff": singles.get("kickoff", ""),
            "DK price": singles["price"].map(_fmt_price), "Model %": (100 * singles["p_model"]).round(1),
            "Market %": (100 * singles["p_market"]).round(1), "Edge (EV %)": (100 * singles["ev"]).round(1),
            "Confidence": singles.get("tier", ""), "Why": singles.get("why", ""),
        })
        st.dataframe(show, hide_index=True, width="stretch")
        st.caption("Model % = this model's chance the bet wins; Market % = DraftKings' own no-vig chance; Edge = expected return per $1 at the DK price.")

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

    rec = data.get("record")
    if rec:
        st.subheader("Track record")
        st.markdown(rec.get("summary_md", ""))
        tbl = rec.get("table")
        if tbl:
            st.dataframe(pd.DataFrame(tbl), hide_index=True, width="stretch")
