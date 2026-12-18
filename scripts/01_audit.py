"""Data-quality audit. Run after 00_explore_schema.py.

    python scripts/01_audit.py                # first 3 matches
    python scripts/01_audit.py 2017461 ...    # specific match ids
    python scripts/01_audit.py --n 6          # first 6 matches

Answers, per match: where do the no-period frames sit, does the frame counter reset at half time,
does the tracking id join to the lineup, how many defenders are actually detected (vs extrapolated),
is detection biased by distance to the ball, who sits outside the pitch, and which event columns
are populated for which event type. Also: how many games each team appears in (matches.json).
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

KEYS = ["period", "frame"]


def games_per_team(index: list[dict]) -> pd.Series:
    names = []
    for m in index:
        for side in ("home_team", "away_team"):
            t = m[side]
            names.append(t.get("short_name") or t.get("name") or t.get("id"))
    return pd.Series(names).value_counts()


def scan_frames(path) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            fr = json.loads(line)
            rows.append((fr["frame"], fr.get("period"), fr.get("timestamp"), len(fr.get("player_data") or [])))
    return pd.DataFrame(rows, columns=["frame", "period", "timestamp", "n_players"])


def frame_report(fr: pd.DataFrame) -> None:
    lab, nul = fr[fr["period"].notna()], fr[fr["period"].isna()]
    print(f"frames in file: {len(fr)} | labelled: {len(lab)} | no period: {len(nul)}")
    span = lab.groupby("period")["frame"].agg(["min", "max", "count"])
    print(span)
    p1, p2 = span.loc[1], span.loc[2]
    where = {
        "before period 1": (nul["frame"] < p1["min"]).sum(),
        "inside period 1": ((nul["frame"] >= p1["min"]) & (nul["frame"] <= p1["max"])).sum(),
        "between periods": ((nul["frame"] > p1["max"]) & (nul["frame"] < p2["min"])).sum(),
        "inside period 2": ((nul["frame"] >= p2["min"]) & (nul["frame"] <= p2["max"])).sum(),
        "after period 2": (nul["frame"] > p2["max"]).sum(),
    }
    print("no-period frames by location:", where)
    print("no-period frames carrying player data:", int((nul["n_players"] > 0).sum()))
    overlap = set(lab.loc[lab.period == 1, "frame"]) & set(lab.loc[lab.period == 2, "frame"])
    print("frame numbers shared by both periods (reset at half time?):", len(overlap))
    for p, g in lab.groupby("period"):
        d = np.diff(np.sort(g["frame"].to_numpy()))
        print(f"period {int(p)}: consecutive-frame gaps >1: {(d > 1).sum()}, largest gaps: {sorted(d)[-5:]}")


def detection_audit(players: pd.DataFrame, ball: pd.DataFrame, meta: dict) -> None:
    lu = players_table(meta)
    for key in ("trackable_object", "id"):
        cov = players["player_id"].isin(lu[key]).mean()
        print(f"tracking player_id found in lineup['{key}']: {cov:.1%}")
    key = "trackable_object" if players["player_id"].isin(lu["trackable_object"]).mean() > 0.99 else "id"
    p = players.copy()
    p["team_id"] = p["player_id"].map(lu.set_index(key)["team_id"])
    p["is_gk"] = p["player_id"].map(lu.set_index(key)["player_role.acronym"].eq("GK")).fillna(False)
    p["is_detected"] = p["is_detected"].fillna(False).astype(bool)
    print("unmapped player rows:", int(p["team_id"].isna().sum()))

    L, W = meta.get("pitch_length"), meta.get("pitch_width")
    print(f"pitch_length={L}, pitch_width={W}")
    if L and W:
        out = (p["x"].abs() > L / 2) | (p["y"].abs() > W / 2)
        print("share of player rows outside pitch lines:", f"{out.mean():.2%}",
              "| of those detected:", f"{p.loc[out, 'is_detected'].mean():.1%}" if out.any() else "n/a")

    home, away = meta["home_team"]["id"], meta["away_team"]["id"]
    b = ball[KEYS + ["poss_group", "bx", "by"]].copy()
    b["def_team"] = b["poss_group"].map({"home team": away, "away team": home})
    d = p.merge(b, on=KEYS, how="left")
    d = d[(d["team_id"] == d["def_team"]) & (~d["is_gk"])]
    per_frame = d.groupby(KEYS)["is_detected"].sum()
    print(f"\nframes with a known defending team: {per_frame.shape[0]}")
    print("detected outfield defenders per frame (of 10):")
    print(per_frame.describe().round(2).to_string())
    for k in (5, 7, 9, 10):
        print(f"  frames with >= {k} detected: {(per_frame >= k).mean():.1%}")
    d["dist_ball"] = np.hypot(d["x"] - d["bx"], d["y"] - d["by"])
    bins = pd.cut(d["dist_ball"], [0, 10, 20, 35, 200])
    print("detected share by distance to ball:\n", d.groupby(bins, observed=True)["is_detected"].mean().round(3).to_string())
    print("detected share by defending team:\n", d.groupby("team_id")["is_detected"].mean().round(3).to_string())


def events_report(mid: int, out_dir: Path) -> None:
    ev = pd.read_csv(fetch(f"matches/{mid}/{mid}_dynamic_events.csv"), low_memory=False)
    print("\nevent types:", ev["event_type"].value_counts().to_dict())
    for c in ("fully_extrapolated", "is_player_possession_start_matched", "lead_to_shot", "lead_to_goal"):
        if c in ev:
            print(f"\n{c} by event_type:\n", pd.crosstab(ev["event_type"], ev[c].astype(str)).to_string())
    lines = []
    for t, g in ev.groupby("event_type"):
        cols = [c for c in ev.columns if g[c].notna().any()]
        lines.append(f"## {t}: {len(g)} rows, {len(cols)} populated columns\n" + ", ".join(cols) + "\n")
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"event_columns_by_type_{mid}.txt").write_text("\n".join(lines))
    print(f"\nwrote populated columns per event type to notes/event_columns_by_type_{mid}.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", type=int)
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    index = json.load(open(fetch("matches.json")))
    print("games per team across matches.json:\n", games_per_team(index).to_string())
    ids = a.ids or [m["id"] for m in index[: a.n]]
    for mid in ids:
        print(f"\n{'=' * 20} match {mid} {'=' * 20}")
        meta = load_match_meta(mid)
        path = fetch(f"matches/{mid}/{mid}_tracking_extrapolated.jsonl")
        frame_report(scan_frames(path))
        players, ball = parse_tracking(path)
        detection_audit(players, ball, meta)
        events_report(mid, ROOT / "notes")


if __name__ == "__main__":
    main()
