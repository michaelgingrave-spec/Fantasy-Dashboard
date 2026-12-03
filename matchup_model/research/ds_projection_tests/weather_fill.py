"""Game-time weather for every 2025-2026 regular-season game played outdoors (or with the roof open), from the free Open-Meteo archive
(reanalysis, hourly, no key).  Method after Tom Bliss's NFL weather archive (datawithbliss.com/weather-data; that archive stops in 2021):
hourly readings at the stadium over the game window (kickoff hour to +3 h).  nflverse games.csv has 2026 weather for only ~17% of games.

Writes data/dfs/.cache/ds_research/game_weather_2025_2026.csv: season, week, game_id, home_team, kickoff_utc, wind_ko, wind_avg, gust_max,
temp_ko, precip_sum (mph, F, inches) plus nflverse's own temp / wind for comparison.
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
import time

import requests
from zoneinfo import ZoneInfo

import pandas as pd

COORD = {  # stadium_id -> (lat, lon); outdoor and retractable venues only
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
ET = ZoneInfo("America/New_York")


def fetch(lat, lon, start, end):
    url = ("https://archive-api.open-meteo.com/v1/archive?latitude={:.4f}&longitude={:.4f}&start_date={}&end_date={}"
           "&hourly=temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m&temperature_unit=fahrenheit&wind_speed_unit=mph"
           "&precipitation_unit=inch&timezone=GMT").format(lat, lon, start, end)
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            h = r.json()["hourly"]
            d = pd.DataFrame(h)
            d["time"] = pd.to_datetime(d["time"], utc=True)
            return d.set_index("time")
        except Exception as e:  # noqa: BLE001
            time.sleep(3 * (attempt + 1)); err = e
    raise RuntimeError(f"weather fetch failed {lat},{lon}: {err}")


def fetch_fc(lat, lon, start, end):
    """The forecast issued about a day earlier (Open-Meteo previous-runs API), i.e. what a Saturday check would have seen for Sunday."""
    for attempt in range(4):
        try:
            r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=60, params=dict(
                latitude=f"{lat:.4f}", longitude=f"{lon:.4f}", start_date=start, end_date=end, timezone="GMT",
                hourly="precipitation_previous_day1,wind_speed_10m_previous_day1,temperature_2m_previous_day1",
                wind_speed_unit="mph", precipitation_unit="inch", temperature_unit="fahrenheit"))
            r.raise_for_status()
            d = pd.DataFrame(r.json()["hourly"])
            d["time"] = pd.to_datetime(d["time"], utc=True)
            return d.set_index("time")
        except Exception as e:  # noqa: BLE001
            time.sleep(3 * (attempt + 1)); err = e
    raise RuntimeError(f"forecast fetch failed {lat},{lon}: {err}")


def main():
    G = pd.read_csv(ROOT / "data" / "dfs" / "nflverse" / "games.csv")
    g = G[G.season.isin([2025, 2026]) & (G.game_type == "REG") & G.roof.isin(["outdoors", "open"])].copy()
    g = g[pd.to_datetime(g.gameday) <= pd.Timestamp.now()].copy()
    g["coord"] = [BY_NAME.get(s) if (loc == "Neutral" or s in BY_NAME) and s in BY_NAME else COORD.get(i)
                  for s, i, loc in zip(g.stadium, g.stadium_id, g.location)]
    miss = g[g.coord.isna()]
    if len(miss):
        print("no coordinates (skipped):", miss[["season", "week", "stadium", "stadium_id", "location"]].to_string())
    g = g[g.coord.notna()].copy()
    g["kickoff_utc"] = [pd.Timestamp(f"{d} {t}").tz_localize(ET).tz_convert("UTC") for d, t in zip(g.gameday, g.gametime)]
    out = []
    for (coord, season), part in g.groupby([g.coord.astype(str), g.season]):
        lat, lon = part.coord.iloc[0]
        start = part.kickoff_utc.min().strftime("%Y-%m-%d")
        end = (part.kickoff_utc.max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        w = fetch(lat, lon, start, end)
        fc = fetch_fc(lat, lon, start, end)
        for r in part.itertuples(index=False):
            k = r.kickoff_utc.floor("h")
            win = w.loc[k: k + pd.Timedelta(hours=3)]
            if win.empty or win.wind_speed_10m.isna().all():
                continue
            f = fc.loc[k: k + pd.Timedelta(hours=3)]
            out.append(dict(precip_fc1=float(f.precipitation_previous_day1.sum()) if len(f) and f.precipitation_previous_day1.notna().any() else None,
                            wind_fc1=float(f.wind_speed_10m_previous_day1.mean()) if len(f) and f.wind_speed_10m_previous_day1.notna().any() else None,
                            temp_fc1=float(f.temperature_2m_previous_day1.iloc[0]) if len(f) and f.temperature_2m_previous_day1.notna().any() else None,
                            season=r.season, week=r.week, game_id=r.game_id, home_team=r.home_team, stadium=r.stadium, kickoff_utc=k,
                            wind_ko=float(win.wind_speed_10m.iloc[0]), wind_avg=float(win.wind_speed_10m.mean()),
                            gust_max=float(win.wind_gusts_10m.max()), temp_ko=float(win.temperature_2m.iloc[0]),
                            precip_sum=float(win.precipitation.sum()), nv_temp=r.temp, nv_wind=r.wind))
        time.sleep(0.3)
    W = pd.DataFrame(out)
    dest = ROOT / "data" / "dfs" / ".cache" / "ds_research" / "game_weather_2025_2026.csv"
    W.to_csv(dest, index=False)
    print("games with weather:", W.groupby("season").size().to_dict(), "->", dest)
    both = W[W.nv_wind.notna()]
    print("vs nflverse (2025 mostly): n", len(both), " wind corr", round(both.wind_ko.corr(both.nv_wind), 3),
          " mean wind open-meteo", round(both.wind_ko.mean(), 1), "nflverse", round(both.nv_wind.mean(), 1),
          " temp corr", round(both.temp_ko.corr(both.nv_temp), 3))


if __name__ == "__main__":
    main()
