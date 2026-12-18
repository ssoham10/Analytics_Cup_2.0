"""Does the ball-side focus miss the real danger (switches, diagonals into space)?

    python scripts/02_audit_far_side.py            # first 6 matches
    python scripts/02_audit_far_side.py --n 20     # all matches (large downloads)

Part A (event columns only): where does danger sit relative to the ball, and do longer passes
         lead to shots more often?
Part B (tracking): along a pass, how much of the defending block is detected at release,
         mid-flight and reception, and what do you see if you combine the three moments?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defvuln.data import fetch, load_match_meta, parse_tracking, players_table  # noqa: E402

PASS_BINS = [0, 15, 30, 200]
PASS_LABELS = ["short <15m", "medium 15-30m", "long 30m+"]


def is_true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def part_a(ev: pd.DataFrame) -> None:
    po = ev[ev["event_type"] == "passing_option"]
    col = "distance_to_player_in_possession_start"
    if {"dangerous", col} <= set(po.columns):
        b = pd.cut(po[col], [0, 10, 20, 35, 200])
        t = pd.crosstab(b, is_true(po["dangerous"]).rename("dangerous"))
        t["dangerous_rate"] = (t.get(True, 0) / t.sum(axis=1)).round(3)
        print("\nPassing options by distance from the ball carrier (rows = options offered):\n", t.to_string())
        if True in t.columns:
            print("share of all dangerous options by distance bin:\n", (t[True] / t[True].sum()).round(3).to_string())
    pp = ev[(ev["event_type"] == "player_possession") & ev["pass_distance"].notna()].copy()
    if len(pp) and "lead_to_shot" in pp:
        pp["len_bin"] = pd.cut(pp["pass_distance"], PASS_BINS, labels=PASS_LABELS)
        g = pp.groupby("len_bin", observed=True).agg(n=("pass_distance", "size"),
                                                     shot_rate=("lead_to_shot", lambda s: is_true(s).mean()))
        g["share_of_shot_leading"] = (g["n"] * g["shot_rate"] / (g["n"] * g["shot_rate"]).sum()).round(3)
        print("\nPlayer possessions ending in a pass, by pass length:\n", g.round(3).to_string())


def observability_along_passes(ev, players, ball, meta) -> pd.DataFrame:
    lu = players_table(meta)
    key = "trackable_object" if players["player_id"].isin(lu["trackable_object"]).mean() > 0.99 else "id"
    p = players.copy()
    p["team_id"] = p["player_id"].map(lu.set_index(key)["team_id"])
    p["is_gk"] = p["player_id"].map(lu.set_index(key)["player_role.acronym"].eq("GK")).fillna(False)
    p["is_detected"] = p["is_detected"].fillna(False).astype(bool)
    p = p[~p["is_gk"]]
    groups = {f: g for f, g in p.groupby("frame")}
    ball_i = ball.drop_duplicates("frame").set_index("frame")[["bx", "by"]]
    ids = {meta["home_team"]["id"], meta["away_team"]["id"]}

    pp = ev[(ev["event_type"] == "player_possession") & ev["pass_distance"].notna()]
    rows = []
    for r in pp.itertuples():
        if r.team_id not in ids:
            continue
        def_team = (ids - {r.team_id}).pop()
        fs, fe = int(r.frame_start), int(r.frame_end)
        rec = {"pass_distance": r.pass_distance, "lead_to_shot": str(r.lead_to_shot).lower() == "true"}
        seen = set()
        for tag, f in (("start", fs), ("mid", (fs + fe) // 2), ("end", fe)):
            sub, bpos = groups.get(f), ball_i.loc[f] if f in ball_i.index else None
            if sub is None or bpos is None or bpos.isna().any():
                rec[f"n_det_{tag}"], rec[f"near5_{tag}"] = np.nan, np.nan
                continue
            d = sub[sub["team_id"] == def_team].copy()
            d["dist"] = np.hypot(d["x"] - bpos["bx"], d["y"] - bpos["by"])
            rec[f"n_det_{tag}"] = int(d["is_detected"].sum())
            rec[f"near5_{tag}"] = bool(d.nsmallest(5, "dist")["is_detected"].all())
            seen |= set(d.loc[d["is_detected"], "player_id"])
        rec["n_det_union"] = len(seen)
        rows.append(rec)
    return pd.DataFrame(rows)


def part_b(res: pd.DataFrame) -> None:
    res = res.copy()
    res["len_bin"] = pd.cut(res["pass_distance"], PASS_BINS, labels=PASS_LABELS)
    g = res.groupby("len_bin", observed=True).agg(
        n=("pass_distance", "size"),
        near5_start=("near5_start", "mean"), near5_end=("near5_end", "mean"),
        det_start=("n_det_start", "mean"), det_end=("n_det_end", "mean"), det_union=("n_det_union", "mean"),
        share_union_ge8=("n_det_union", lambda s: (s >= 8).mean()))
    print("\nObservability along passes (defending outfield, of 10; near5 = 5 nearest-to-ball all detected):\n",
          g.round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", type=int)
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    index = json.load(open(fetch("matches.json")))
    ids = a.ids or [m["id"] for m in index[: a.n]]
    evs, res = [], []
    for mid in ids:
        meta = load_match_meta(mid)
        ev = pd.read_csv(fetch(f"matches/{mid}/{mid}_dynamic_events.csv"), low_memory=False)
        evs.append(ev)
        players, ball = parse_tracking(fetch(f"matches/{mid}/{mid}_tracking_extrapolated.jsonl"))
        res.append(observability_along_passes(ev, players, ball, meta))
        print(f"processed {mid}")
    print(f"\n===== {len(ids)} matches pooled =====")
    part_a(pd.concat(evs, ignore_index=True))
    part_b(pd.concat(res, ignore_index=True))


if __name__ == "__main__":
    main()
