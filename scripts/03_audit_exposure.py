"""Exposure metrics, geometry-defined switches and team stability. Event data only (no tracking).

    python scripts/03_audit_exposure.py          # all 20 matches (events CSVs are small)
    python scripts/03_audit_exposure.py --n 6

Questions:
 1. Which exposure-style columns are populated, and for which event type?
 2. Does an exposure column at possession time relate to realised shots (lead_to_shot)?
 3. How much danger sits on the far side of the pitch from the ball carrier (lateral distance)?
 4. Geometry-defined switches (large lateral pass displacement): how common, how dangerous?
 5. Is a defending team's average exposure stable across its own games (split-half)?
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defvuln.data import fetch  # noqa: E402

CAND = ["n_passing_options", "n_passing_options_ahead", "n_passing_options_last_line_break",
        "n_passing_options_dangerous_not_difficult", "n_passing_options_dangerous_difficult",
        "organised_defense", "defensive_structure", "last_defensive_line_height_start",
        "overall_pressure_start", "possession_danger", "xshot_player_possession_max",
        "team_out_of_possession_phase_type", "last_line_break", "n_opponents_bypassed"]
EXPO = ["n_passing_options_dangerous_not_difficult", "n_passing_options_last_line_break"]


def is_true(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().eq("true")


def rank_corr(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def report_columns(ev):
    cols = [c for c in CAND if c in ev.columns]
    print("candidate columns missing from the data:", [c for c in CAND if c not in ev.columns])
    print("non-null counts by event type:\n", ev.groupby("event_type")[cols].count().T.to_string())


def exposure_vs_shots(ev):
    pp = ev[ev["event_type"] == "player_possession"]
    for c in EXPO:
        if c not in pp.columns or pp[c].notna().sum() < 50:
            print(f"\n[{c}] not usable on player_possession rows")
            continue
        d = pp[pp[c].notna()].copy()
        d["shot"] = is_true(d["lead_to_shot"])
        d["bin"] = d[c].clip(upper=4)
        print(f"\nlead_to_shot rate by {c} (4 = 4 or more):\n",
              d.groupby("bin").agg(n=("shot", "size"), shot_rate=("shot", "mean")).round(3).to_string())
        print("rank correlation with lead_to_shot:", round(rank_corr(d[c], d["shot"].astype(int)), 3))


def far_side_options(ev):
    po = ev[ev["event_type"] == "passing_option"].copy()
    need = {"y_start", "player_in_possession_y_start", "dangerous"}
    if not need <= set(po.columns):
        print("\nfar-side options: missing", need - set(po.columns))
        return
    po["lateral"] = (po["y_start"] - po["player_in_possession_y_start"]).abs()
    po["bin"] = pd.cut(po["lateral"], [0, 15, 25, 80])
    po["dang"] = is_true(po["dangerous"])
    t = po.groupby("bin", observed=True).agg(n=("dang", "size"), dangerous_rate=("dang", "mean"))
    t["share_of_dangerous"] = (t["n"] * t["dangerous_rate"] / (t["n"] * t["dangerous_rate"]).sum())
    if "difficult_pass_target" in po:
        po["easy_dang"] = po["dang"] & ~is_true(po["difficult_pass_target"])
        t["easy_dangerous_rate"] = po.groupby("bin", observed=True)["easy_dang"].mean()
    print("\nPassing options by lateral distance to the ball carrier (metres across the pitch):\n",
          t.round(3).to_string())


def switches(ev):
    pp = ev[(ev["event_type"] == "player_possession") & ev["pass_distance"].notna()].copy()
    if not {"y_start", "y_end"} <= set(pp.columns):
        print("\nswitches: y_start/y_end missing")
        return
    pp["lateral"] = (pp["y_end"] - pp["y_start"]).abs()
    pp["bin"] = pd.cut(pp["lateral"], [-0.1, 10, 25, 80], labels=["<10m", "10-25m", "switch 25m+"])
    pp["shot"] = is_true(pp["lead_to_shot"])
    agg = {"n": ("shot", "size"), "shot_rate": ("shot", "mean"), "mean_len": ("pass_distance", "mean")}
    if "last_line_break" in pp:
        pp["llb"] = is_true(pp["last_line_break"])
        agg["last_line_break_rate"] = ("llb", "mean")
    t = pp.groupby("bin", observed=True).agg(**agg)
    t["share_of_shot_leading"] = t["n"] * t["shot_rate"] / (t["n"] * t["shot_rate"]).sum()
    print("\nPasses by lateral displacement (switches = 25m+):\n", t.round(3).to_string())


def team_stability(ev, index, col):
    meta = {m["id"]: (m["home_team"]["id"], m["away_team"]["id"], m["date_time"]) for m in index}
    name = {m[s]["id"]: (m[s].get("short_name") or m[s]["id"]) for m in index for s in ("home_team", "away_team")}
    pp = ev[(ev["event_type"] == "player_possession") & ev[col].notna() & ev["match_id"].isin(meta)].copy()
    pp["def_team"] = [meta[m][1] if t == meta[m][0] else meta[m][0] for m, t in zip(pp["match_id"], pp["team_id"])]
    pp["shot"] = is_true(pp["lead_to_shot"])
    g = (pp.groupby(["def_team", "match_id"])
           .agg(exposure=(col, "mean"), shot_rate=("shot", "mean"), n=(col, "size")).reset_index())
    g["date"] = g["match_id"].map(lambda m: meta[m][2])
    g = g.sort_values(["def_team", "date"])
    g["k"] = g.groupby("def_team").cumcount()
    a = g[g["k"] % 2 == 0].groupby("def_team")["exposure"].mean()
    b = g[g["k"] % 2 == 1].groupby("def_team")["exposure"].mean()
    j = pd.concat([a, b], axis=1, keys=["A", "B"]).dropna()
    r = float(j["A"].corr(j["B"])) if len(j) >= 3 else float("nan")
    print(f"\nSplit-half stability of mean {col} faced, by defending team: r = {r:.2f} over {len(j)} teams "
          "(need >= 6 teams to mean anything; opponent quality is NOT controlled yet)")
    s = g.groupby("def_team").agg(games=("match_id", "nunique"), exposure=("exposure", "mean"),
                                  shot_rate=("shot_rate", "mean"))
    s.index = [name[i] for i in s.index]
    print(s.sort_values("exposure", ascending=False).round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    index = json.load(open(fetch("matches.json")))
    ids = [m["id"] for m in index[: a.n]]
    ev = pd.concat([pd.read_csv(fetch(f"matches/{i}/{i}_dynamic_events.csv"), low_memory=False) for i in ids],
                   ignore_index=True)
    print(f"{len(ids)} matches, {len(ev)} events")
    report_columns(ev)
    exposure_vs_shots(ev)
    far_side_options(ev)
    switches(ev)
    col = next((c for c in EXPO if c in ev.columns and ev[c].notna().sum() > 50), None)
    if col:
        team_stability(ev, [m for m in index if m["id"] in ids], col)


if __name__ == "__main__":
    main()
