"""Schema exploration. Run first, before designing anything.

    python scripts/00_explore_schema.py [match_id]

Prints what the rest of the pipeline assumes: match json keys, lineup columns, attack-direction
field, coordinate ranges, period handling, detection rates, event types and EPV/pressure columns.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from defvuln.data import fetch, load_match_meta, parse_tracking, players_table  # noqa: E402

index = json.load(open(fetch("matches.json")))
print(f"matches.json: {len(index)} matches; first entry keys: {list(index[0])}")
mid = int(sys.argv[1]) if len(sys.argv) > 1 else index[0]["id"]
print(f"\n== match {mid} ==")

meta = load_match_meta(mid)
print("match json keys:", list(meta))
print("direction-related keys:", [k for k in meta if "side" in k.lower() or "direction" in k.lower()])
print("lineup columns:", list(players_table(meta).columns))

players, ball = parse_tracking(fetch(f"matches/{mid}/{mid}_tracking_extrapolated.jsonl"))
print("\nframes with no period (skipped):", players.attrs["n_frames_no_period"])
print("periods:", sorted(players["period"].unique()))
print("frame range per period:\n", players.groupby("period")["frame"].agg(["min", "max", "nunique"]))
print("x range:", players["x"].min(), players["x"].max(), "| y range:", players["y"].min(), players["y"].max())
print("timestamp sample:", players["timestamp"].iloc[[0, len(players) // 2, -1]].tolist())
print("detected share overall:", players["is_detected"].mean())
print("detected players per frame:\n", players.groupby(["period", "frame"])["is_detected"].sum().describe())
print("players per frame:\n", players.groupby(["period", "frame"]).size().describe())
print("possession groups:", ball["poss_group"].value_counts(dropna=False).to_dict())

ev = pd.read_csv(fetch(f"matches/{mid}/{mid}_dynamic_events.csv"), low_memory=False)
print("\ndynamic events:", ev.shape)
print("event_type counts:\n", ev["event_type"].value_counts() if "event_type" in ev else list(ev.columns))
print("columns:", list(ev.columns))
print("EPV/pressure columns non-null:\n",
      ev[[c for c in ev.columns if "epv" in c or "pressure" in c]].notna().sum())
ph = pd.read_csv(fetch(f"matches/{mid}/{mid}_phases_of_play.csv"))
print("\nphases of play:", ph.shape, list(ph.columns))
