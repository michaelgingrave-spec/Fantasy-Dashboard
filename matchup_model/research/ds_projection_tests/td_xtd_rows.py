"""Build the TD research rows: for every WR/TE/RB player-week that was played (2023-26, weeks 4+), the model's current TD projection and the
pieces needed to rebuild it from Data Suite expected TDs (XTD) instead of actual TDs. Only games BEFORE the week enter any rate.

    python td_xtd_rows.py [workers]      -> scratchpad/td_rows.parquet
"""
from pathlib import Path as _Path
ROOT = _Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "dfs" / ".cache" / "ds_research"     # git-ignored: intermediate rows + the Data Suite pull
CACHE.mkdir(parents=True, exist_ok=True)
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO = str(ROOT)
OUT = str(CACHE / "td_rows.parquet")
sys.path.insert(0, REPO)


_MAPS = None


def _ds_maps():
    global _MAPS
    if _MAPS is not None:
        return _MAPS
    from matchup_model.opp import ds_features as F
    rec = F.receiving_players()
    rush = F.rushing_players()
    rx = {(int(s), int(w), n): (float(x), float(t), float(i20), float(ez)) for s, w, n, x, t, i20, ez in
          zip(rec.season, rec.week, rec.nk, rec.xtd, rec.tgt, rec.i20tgt, rec.eztgt)}
    ux = {(int(s), int(w), n): (float(x), float(a), float(i5)) for s, w, n, x, a, i5 in zip(rush.season, rush.week, rush.nk, rush.xtd, rush.att, rush.i5)}
    _MAPS = (rx, ux)
    return _MAPS


def work(chunk):
    from matchup_model.opp import model as M
    rx, ux = _ds_maps()
    out = []
    for pid, pos, season, week in chunk:
        try:
            o = M.opp_line(pid, pos, season, week, by="id", injury_adj=True)
        except Exception:  # noqa: BLE001
            continue
        if o.get("dk_fp") is None:
            continue
        h = M._hist(pid, pos, season, week, by="id")
        line, vol = o["line"], o["vol"]
        pri = M._priors(season)[pos]
        r = dict(pid=pid, pos=pos, season=season, week=week, dk_fp=o["dk_fp"], team=o["team"], team_total=vol.get("team_total", np.nan),
                 pass_att=vol.get("pass_att", np.nan), rush_att=vol.get("rush_att", np.nan), n_g=len(h))
        keys = list(zip(h.season.astype(int), h.week.astype(int), h.name_key))
        if pos in ("WR", "TE"):
            sc = M.REC_SCALE[pos]
            tgt0 = line.get("tgt", 0.0) / sc["tgt"]
            dadj = M._def_target_adj(pos, o["team"], season, week)
            r.update(cur_td=line.get("rec_td", 0.0), opp0=tgt0, share=tgt0 / max(vol["pass_att"] * dadj, 1e-9), scale_td=sc.get("td", 1.0),
                     prior_rate=pri["rec_td"])
            opp = h.targets.to_numpy(float)
            act = h.receiving_tds.to_numpy(float)
            x = np.array([rx.get(k, (np.nan,) * 4)[0] for k in keys])
            i20 = np.array([rx.get(k, (np.nan,) * 4)[2] for k in keys])
            ez = np.array([rx.get(k, (np.nan,) * 4)[3] for k in keys])
        else:
            tgt_line = line.get("rush_att", 0.0) / M.RB_SCALE["rush_att"]
            r.update(cur_td=line.get("rush_td", 0.0), opp0=tgt_line, share=tgt_line / max(vol["rush_att"], 1e-9), scale_td=M.RB_SCALE.get("td", 1.0),
                     prior_rate=pri["rush_td"])
            opp = h.carries.to_numpy(float)
            act = h.rushing_tds.to_numpy(float)
            x = np.array([ux.get(k, (np.nan,) * 3)[0] for k in keys])
            i20 = np.array([ux.get(k, (np.nan,) * 3)[2] for k in keys])     # i5 %: share of his carries inside the 5
            ez = np.full(len(keys), np.nan)
        # keep the per-game history (last LOOKBACK games) so rates can be rebuilt any way in the analysis step
        k = M.LOOKBACK
        r.update(h_opp=opp[-k:].tolist(), h_act=act[-k:].tolist(), h_x=x[-k:].tolist(), h_i20=i20[-k:].tolist(), h_ez=ez[-k:].tolist(),
                 h_opp_all=float(opp.sum()), h_x_cov=float(np.isfinite(x[-k:]).mean()) if len(x) else 0.0)
        out.append(r)
    return out


def rows_to_do():
    from matchup_model.opp import data as D
    pw = D.player_weeks()
    sn = D.snaps()
    sn = sn[(sn.offense_snaps > 0) & sn.position.isin(["WR", "TE", "RB"]) & sn.season.between(2023, 2026) & (sn.week >= 4) & (sn.week <= 18)]
    ids = pw[["season", "name_key", "team", "player_id", "position"]].drop_duplicates(["season", "name_key", "team"])
    sn = sn.merge(ids, on=["season", "name_key", "team"], how="inner", suffixes=("", "_pw"))
    sn = sn[sn.position == sn.position_pw]
    return list(zip(sn.player_id, sn.position, sn.season.astype(int), sn.week.astype(int)))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    todo = rows_to_do()
    print(len(todo), "player-weeks to score", flush=True)
    # one chunk per (season, team-ish) keeps each worker's lru caches warm
    todo.sort(key=lambda t: (t[2], t[3]))
    n = max(1, len(todo) // (workers * 8))
    chunks = [todo[i:i + n] for i in range(0, len(todo), n)]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for i, part in enumerate(ex.map(work, chunks)):
            res.extend(part)
            if i % 8 == 0:
                print(f"  {i + 1}/{len(chunks)} chunks, {len(res)} rows, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(res)
    # actual outcomes in the week itself
    from matchup_model.opp import data as D
    pw = D.player_weeks()[["player_id", "season", "week", "receiving_tds", "rushing_tds", "dk_fp", "targets", "carries", "receptions"]]
    df = df.merge(pw.rename(columns={"dk_fp": "dk_act"}), left_on=["pid", "season", "week"], right_on=["player_id", "season", "week"], how="left")
    for c in ("receiving_tds", "rushing_tds", "dk_act", "targets", "carries", "receptions"):
        df[c] = df[c].fillna(0.0)
    df.to_parquet(OUT)
    print("saved", len(df), "rows in", round(time.time() - t0), "s")
