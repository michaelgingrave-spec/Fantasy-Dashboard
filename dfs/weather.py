"""Game-time weather forecast for the Recommended Bets pipeline (Open-Meteo, free, no key).

The 2026-12-02 weather study (matchup_model/research/ds_projection_tests/weather_test.py, README round 4) found rain and wind in the
game window lining up with receiving UNDERs beating their price, but the day-before forecast only partly captures it, so nothing in the
win chances uses weather. This module flags each outdoor game the way that study measured it, so the screen can show it and the registered
forward test (dfs.best_bets.FORWARD, weeks 13-18) can be graded:

  windy     average 10 m wind over the kickoff hour to +3 h >= 12.6 mph (the same share of outdoor games as nflverse's 15+ mph readings)
  wet       0.05+ inches of precipitation over the same hours
  freezing  kickoff temperature <= 32 F (context only; no 2026 games to test yet)

Only games nflverse lists as outdoors (or roof open) get a forecast; domes, closed and retractable roofs (status unknown before the game)
get none. Local only (the pipeline saves the result into the week file; the deployed app never calls the API).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache

WINDY_MPH = 12.6
WET_IN = 0.05
FREEZING_F = 32.0
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

COORD = {  # nflverse stadium_id -> (lat, lon); outdoor and retractable venues
    "BAL00": (39.2780, -76.6227), "BOS00": (42.0909, -71.2643), "BUF00": (42.7738, -78.7870), "CAR00": (35.2258, -80.8528),
    "CHI98": (41.8623, -87.6167), "CIN00": (39.0955, -84.5161), "CLE00": (41.5061, -81.6995), "DEN00": (39.7439, -105.0201),
    "GNB00": (44.5013, -88.0622), "JAX00": (30.3239, -81.6373), "KAN00": (39.0489, -94.4839), "MIA00": (25.9580, -80.2389),
    "NAS00": (36.1665, -86.7713), "NYC01": (40.8135, -74.0745), "PHI00": (39.9008, -75.1675), "PIT00": (40.4468, -80.0158),
    "SEA00": (47.5952, -122.3316), "SFO01": (37.4030, -121.9700), "TAM00": (27.9759, -82.5033), "WAS00": (38.9076, -76.8645),
    "ATL97": (33.7554, -84.4008), "HOU00": (29.6847, -95.4107), "IND00": (39.7601, -86.1639), "PHO00": (33.5276, -112.2626),
    "DAL00": (32.7473, -97.0945), "LON00": (51.5560, -0.2795), "LON02": (51.6043, -0.0664), "MEX00": (19.3029, -99.1505),
    "RIO00": (-22.9122, -43.2302)}
BY_NAME = {"Tottenham Hotspur Stadium": (51.6043, -0.0664), "Wembley Stadium": (51.5560, -0.2795), "Croke Park": (53.3607, -6.2512),
           "Olympiastadion": (52.5147, 13.2395), "Neo Quimica Arena": (-23.5453, -46.4742), "Arena Corinthians": (-23.5453, -46.4742)}


def window_summary(times: list[str], temp: list, precip: list, wind: list, kickoff: datetime) -> dict | None:
    """Wind (mean), precipitation (sum) and kickoff temperature over the kickoff hour to +3 h (four hourly readings, as in the study) from
    Open-Meteo's hourly lists (times in UTC, 'YYYY-MM-DDTHH:MM')."""
    k = kickoff.astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    want = {k + timedelta(hours=h) for h in range(4)}
    idx = [i for i, t in enumerate(times) if datetime.strptime(t, "%Y-%m-%dT%H:%M") in want]
    ws = [float(wind[i]) for i in idx if wind[i] is not None]
    if not ws:
        return None
    ps = [float(precip[i]) for i in idx if precip[i] is not None]
    first = min(idx, key=lambda i: times[i])
    return {"wind": round(sum(ws) / len(ws), 1), "rain": round(sum(ps), 2) if ps else None,
            "temp": round(float(temp[first]), 0) if temp[first] is not None else None}


def flags(w: dict) -> dict:
    return {"windy": w.get("wind") is not None and w["wind"] >= WINDY_MPH,
            "wet": w.get("rain") is not None and w["rain"] >= WET_IN,
            "freezing": w.get("temp") is not None and w["temp"] <= FREEZING_F}


def forecast(lat: float, lon: float, kickoff: datetime) -> dict | None:
    import requests                                    # certifi's certificates (urllib's fail on this PC)
    d0 = kickoff.astimezone(timezone.utc).date()
    r = requests.get(FORECAST_URL, timeout=30, params=dict(
        latitude=f"{lat:.4f}", longitude=f"{lon:.4f}", hourly="temperature_2m,precipitation,wind_speed_10m", timezone="GMT",
        start_date=str(d0), end_date=str(d0 + timedelta(days=1)), wind_speed_unit="mph", precipitation_unit="inch", temperature_unit="fahrenheit"))
    r.raise_for_status()
    h = r.json()["hourly"]
    return window_summary(h["time"], h["temperature_2m"], h["precipitation"], h["wind_speed_10m"], kickoff)


@lru_cache(maxsize=4)
def _games(season: int):
    import pandas as pd
    from matchup_model.opp import data as D
    g = pd.read_csv(D.CACHE / "games.csv")
    g = g[g["season"] == season].copy()
    g["away"] = g["away_team"].map(D.canon_team)
    g["home"] = g["home_team"].map(D.canon_team)
    return g


def event_weather(season: int, week: int, away: str | None, home: str | None, commence: str) -> dict:
    """The forecast for one game (teams as canonical abbreviations, kickoff as the Odds API's UTC time) with its flags, or the roof type
    when the game is not outdoors. Never raises: a failed lookup comes back with an 'error'."""
    kickoff = datetime.strptime(commence, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    out = {"fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    try:
        g = _games(season)
        row = g[(g["week"] == week) & (g["away"] == away) & (g["home"] == home)]
        if row.empty:
            return {**out, "outdoor": False, "error": "game not in the nflverse schedule"}
        r = row.iloc[0]
        roof = r["roof"] if isinstance(r["roof"], str) else "retractable"
        out["roof"] = roof
        if roof not in ("outdoors", "open"):
            return {**out, "outdoor": False}
        neutral = r.get("location") == "Neutral" and r.get("stadium") in BY_NAME
        ll = BY_NAME.get(r.get("stadium")) if neutral else COORD.get(r.get("stadium_id"))
        if ll is None:
            return {**out, "outdoor": True, "error": f"no coordinates for {r.get('stadium')}"}
        w = forecast(ll[0], ll[1], kickoff)
        if w is None:
            return {**out, "outdoor": True, "error": "no forecast hours for the game window"}
        return {**out, "outdoor": True, **w, **flags(w)}
    except Exception as exc:  # noqa: BLE001
        return {**out, "outdoor": None, "error": str(exc)[:200]}


def label(w: dict | None) -> str:
    """Short text for the screen: '💨 14 mph', '🌧 0.12 in', 'dome', '' (outdoors, nothing flagged)."""
    if not w:
        return ""
    if w.get("outdoor") is False:
        return {"dome": "dome", "closed": "roof closed", "retractable": "retractable roof"}.get(w.get("roof", ""), "indoors")
    bits = []
    if w.get("windy"):
        bits.append(f"💨 {w['wind']:.0f} mph")
    if w.get("wet"):
        bits.append(f"🌧 {w['rain']:.2f} in")
    if w.get("freezing"):
        bits.append(f"🥶 {w['temp']:.0f}°F")
    return " ".join(bits)
