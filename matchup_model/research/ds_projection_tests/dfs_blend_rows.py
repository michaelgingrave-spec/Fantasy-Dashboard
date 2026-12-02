"""2026 weeks 1-12: FantasyPoints' FPTS vs our own number (before and after the FP nudge) vs actual DK points, for every FP-projected
QB/RB/WR/TE who played.   python dfs_blend_rows.py [workers]  -> scratchpad/dfs_rows.parquet"""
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
OUT = str(CACHE / "dfs_rows.parquet")
sys.path.insert(0, REPO)


def week_rows(week):
    from dfs.names import normalize_name
    from dfs.projections import load_weekly_projections
    from matchup_model.opp import blend as B
    fp = load_weekly_projections(week)
    fp = fp[fp.pos.isin(["QB", "RB", "WR", "TE"])]
    out = []
    for r in fp.itertuples(index=False):
        nk = normalize_name(r.name)
        try:
            bl = B.blended_line(nk, r.pos, as_of_season=2026, as_of_week=week)
        except Exception:  # noqa: BLE001
            bl = {}
        ln = bl.get("line", {}) if bl else {}
        out.append(dict(week=week, name=r.name, nk=nk, pos=r.pos, team=r.team, fp_proj=float(r.proj),
                        ours=bl.get("fp") if bl else None, ours_pre=bl.get("pre_fp_shift") if bl else None, source=bl.get("source") if bl else None,
                        tgt=ln.get("tgt"), rec=ln.get("rec"), rec_yds=ln.get("rec_yds"), rush_att=ln.get("rush_att"), rush_yds=ln.get("rush_yds"),
                        pass_yds=ln.get("pass_yds")))
    return out


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(workers) as ex:
        for part in ex.map(week_rows, range(1, 13)):
            res.extend(part)
            print(len(res), round(time.time() - t0), "s", flush=True)
    df = pd.DataFrame(res)
    from matchup_model.opp import data as D
    pw = D.player_weeks()
    pw = pw[pw.season == 2026][["week", "name_key", "position", "dk_fp", "targets", "receptions", "receiving_yards", "carries", "rushing_yards",
                                "passing_yards"]]
    sn = D.snaps()
    sn = sn[(sn.season == 2026) & (sn.offense_snaps > 0)][["week", "name_key", "position", "offense_pct"]]
    df = df.merge(sn.rename(columns={"name_key": "nk", "position": "pos"}), on=["week", "nk", "pos"], how="left")
    df = df.merge(pw.rename(columns={"name_key": "nk", "position": "pos", "dk_fp": "actual"}), on=["week", "nk", "pos"], how="left")
    df["played"] = df.offense_pct.notna() | df.actual.notna()
    for c in ("actual", "targets", "receptions", "receiving_yards", "carries", "rushing_yards", "passing_yards"):
        df[c] = df[c].fillna(0.0)
    df.to_parquet(OUT)
    print("saved", len(df), "rows,", int(df.played.sum()), "played,", round(time.time() - t0), "s")
