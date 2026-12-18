"""Local tracking gate: does tracking add anything beyond SkillCorner's event columns, and is exposure safe?

    python scripts/11_local_tracking_gate.py --selftest       # geometry function on a hand-built frame only
    python scripts/11_local_tracking_gate.py                   # parses tracking for all matches (~3 min), caches features
    python scripts/11_local_tracking_gate.py --use-cache       # reuse data_cache/local_geo.csv

For every player_possession (same rows as 06): tracking at the start frame, carrier = event player_id,
opponents = other team's players minus the goalkeeper (lineup player_role.acronym == 'GK'; ASSUMED, verified
by printed counts). Features: opponents within 5/10/15/20 m, nearest opponent (all / detected only), opponents
ahead (goal side) within 10/20 m; detection descriptors: detected share of the 10 outfield opponents, of those
within 20 m, detected count within 10/20 m, carrier detected. Positions include SkillCorner's extrapolated
players; the detection descriptors say how much of that was actually observed.
Gate (out-of-fold by match, bootstrap over matches; 0.02 is a rule of thumb, not a threshold):
  exposure over context (reference, must reproduce ~ +0.024), exposure over context+detection (leakage check),
  geometry over context, geometry over context+exposure+detection, exposure over context+geometry+detection.
Exposure counts and EPV-type columns are SkillCorner model outputs from the same tracking.
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
KEYS = ["period", "frame"]
SIDE = {"left_to_right": 1, "right_to_left": -1}
GEO = ["n5", "n10", "n15", "n20", "d_nearest", "d_nearest_det", "ahead10", "ahead20"]
DET = ["det_share_all", "det_share_20", "n_det10", "n_det20", "carrier_det"]
CACHE = ROOT / "data_cache" / "local_geo.csv"


def local_features(mid, players, lineup, pos):
    """One row per possession (pid = '<match_id>|<event_id>'). Pure function (tested on a hand-built frame)."""
    assert not players.duplicated(KEYS + ["player_id"]).any(), "duplicate (period, frame, player_id) in tracking"
    lu = lineup[["id", "team_id", "player_role.acronym"]].rename(
        columns={"id": "player_id", "player_role.acronym": "role"})
    assert lu["player_id"].is_unique, "lineup ids not unique"
    p = pos[["event_id", "period", "frame_start", "player_id", "attacking_side"]].copy()
    for c in ("period", "frame_start", "player_id"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["period", "frame_start", "player_id"]).rename(columns={"player_id": "car_id"})
    p[["period", "frame_start", "car_id"]] = p[["period", "frame_start", "car_id"]].astype("int64")
    p["pid"] = str(mid) + "|" + p["event_id"].astype(str)
    assert p["pid"].is_unique, "possession keys not unique"
    p["s"] = p["attacking_side"].map(SIDE)
    assert p["s"].notna().all(), f"unknown attacking_side values: {p.loc[p['s'].isna(), 'attacking_side'].unique()}"
    pl = players[KEYS + ["player_id", "x", "y", "is_detected"]].copy()
    pl[["period", "frame", "player_id"]] = pl[["period", "frame", "player_id"]].astype("int64")
    m = p.merge(pl, left_on=["period", "frame_start"], right_on=KEYS, how="inner", suffixes=("", "_t"))
    m = m.merge(lu, on="player_id", how="left")
    assert m["team_id"].notna().mean() > 0.99, "tracking player_ids missing from lineup ids"
    m["det"] = m["is_detected"].map(lambda v: 1.0 if v is True or v == 1 else 0.0)
    car = m["player_id"] == m["car_id"]
    cx, cy, ct = (m[c].where(car).groupby(m["pid"]).transform("max") for c in ("x", "y", "team_id"))
    cdet = m["det"].where(car).groupby(m["pid"]).transform("max")
    m["dist"] = np.hypot(m["x"] - cx, m["y"] - cy)
    m["ahead"] = (m["x"] - cx) * m["s"] > 0
    o = m[(m["team_id"] != ct) & (m["role"] != "GK") & ct.notna()]
    out = pd.DataFrame(index=pd.Index(p["pid"], name="pid"))
    g = o.groupby("pid")
    out["n_opp_out"] = g.size()
    for r in (5, 10, 15, 20):
        out[f"n{r}"] = o[o["dist"] <= r].groupby("pid").size()
    out["d_nearest"] = g["dist"].min()
    out["d_nearest_det"] = o[o["det"] == 1].groupby("pid")["dist"].min()
    out["ahead10"] = o[(o["dist"] <= 10) & o["ahead"]].groupby("pid").size()
    out["ahead20"] = o[(o["dist"] <= 20) & o["ahead"]].groupby("pid").size()
    out["det_share_all"] = g["det"].mean()
    w = o[o["dist"] <= 20]
    out["det_share_20"] = w.groupby("pid")["det"].mean()
    out["n_det10"] = o[(o["dist"] <= 10) & (o["det"] == 1)].groupby("pid").size()
    out["n_det20"] = w[w["det"] == 1].groupby("pid").size()
    out["carrier_det"] = cdet.groupby(m["pid"]).first()
    found = out["n_opp_out"].notna()
    cnt = ["n5", "n10", "n15", "n20", "ahead10", "ahead20", "n_det10", "n_det20"]
    out.loc[found, cnt] = out.loc[found, cnt].fillna(0)
    return out.reset_index()


def selftest():
    rows = []
    def add(pid, team, x, y, det, f=100, per=1):
        rows.append({"period": per, "frame": f, "player_id": pid, "x": x, "y": y, "is_detected": det})
    add(1, 1, 0, 0, True)                                   # carrier, team 1
    for pid, x, det in ((2, 3, True), (3, -8, False), (4, 12, True), (5, 18, True), (6, 30, True)):
        add(pid, 2, x, 0, det)                                # outfield opponents at 3, 8(behind), 12, 18, 30 m
    add(7, 2, -50, 0, True)                                   # opponent GK, must be excluded
    add(8, 1, 5, 5, True)                                     # teammate, must be excluded
    players = pd.DataFrame(rows)
    lineup = pd.DataFrame({"id": [1, 2, 3, 4, 5, 6, 7, 8], "team_id": [1, 2, 2, 2, 2, 2, 2, 1],
                           "player_role.acronym": ["CM", "CB", "CB", "CM", "LB", "RB", "GK", "ST"]})
    pos = pd.DataFrame({"event_id": ["a_1", "a_2"], "period": [1, 1], "frame_start": [100, 100],
                        "player_id": [1, 1], "attacking_side": ["left_to_right", "right_to_left"]})
    f = local_features(77, players, lineup, pos).set_index("pid")
    a, b = f.loc["77|a_1"], f.loc["77|a_2"]
    exp = dict(n_opp_out=5, n5=1, n10=2, n15=3, n20=4, d_nearest=3.0, d_nearest_det=3.0, ahead10=1, ahead20=3,
               n_det10=1, n_det20=3, carrier_det=1.0)
    for k, v in exp.items():
        assert abs(a[k] - v) < 1e-9, (k, a[k], v)
    assert abs(a["det_share_20"] - 0.75) < 1e-9 and abs(a["det_share_all"] - 0.8) < 1e-9
    assert b["ahead10"] == 1 and b["ahead20"] == 1, (b["ahead10"], b["ahead20"])  # flipped direction: only the 8 m opponent is ahead
    print("selftest ok (hand-built frame, simulated only)")


def build_features(index, ev):
    from defvuln.data import load_match_meta, players_table, parse_tracking
    parts = []
    for k, m in enumerate(index):
        mid = m["id"]; t0 = time.time()
        lineup = players_table(load_match_meta(mid))
        if k == 0:
            print("lineup roles (match 1):", lineup["player_role.acronym"].value_counts().to_dict())
        assert "GK" in set(lineup["player_role.acronym"]), "no 'GK' in player_role.acronym: fix the goalkeeper label"
        players, _ = parse_tracking(__import__("defvuln.data", fromlist=["fetch"]).fetch(f"matches/{mid}/{mid}_tracking_extrapolated.jsonl"))
        pos = ev[(ev["match_id"] == mid) & (ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()]
        f = local_features(mid, players, lineup, pos)
        print(f"[{k+1}/{len(index)}] match {mid}: {len(f)} possessions, carrier found {f['n_opp_out'].notna().mean():.1%}, "
              f"{time.time()-t0:.0f}s", flush=True)
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    CACHE.parent.mkdir(exist_ok=True); out.to_csv(CACHE, index=False)
    return out


def run(a):
    from defvuln.data import fetch
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    feats = pd.read_csv(CACHE) if a.use_cache else build_features(index, ev)
    s = importlib.util.spec_from_file_location("rob05", ROOT / "scripts" / "05_robustness.py")
    r5 = importlib.util.module_from_spec(s); s.loader.exec_module(r5)
    g4 = r5.g4
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique and feats["pid"].is_unique
    n0 = len(pp)
    pp = pp.merge(feats, on="pid", how="left").reset_index(drop=True)
    assert len(pp) == n0, "merge changed the row count"
    cov = pp["n_opp_out"].notna().mean()
    print(f"\npossessions {n0}; local features available {cov:.1%}; outfield opponents == 10: "
          f"{(pp['n_opp_out'] == 10).mean():.1%}")
    assert cov > 0.98, "local-feature coverage too low: the join or the frame lookup is broken"
    print("mean n5/n10/n20: %.2f / %.2f / %.2f; mean detected share of outfield opponents %.2f, within 20 m %.2f"
          % (pp["n5"].mean(), pp["n10"].mean(), pp["n20"].mean(), pp["det_share_all"].mean(), pp["det_share_20"].mean()))
    y, groups = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy(), pp["match_id"].to_numpy()
    X, E = r5.build(pp)
    X = X[[c for c in X.columns if c not in r5.PHASE]]
    G, D = pp[GEO].astype(float), pp[DET].astype(float)
    cmp = [("exposure over context (reference)", X, pd.concat([X, E], axis=1)),
           ("detection descriptors over context", X, pd.concat([X, D], axis=1)),
           ("exposure over context+detection (leakage check)", pd.concat([X, D], axis=1), pd.concat([X, D, E], axis=1)),
           ("geometry over context", X, pd.concat([X, G], axis=1)),
           ("geometry over context+exposure+detection", pd.concat([X, E, D], axis=1), pd.concat([X, E, D, G], axis=1)),
           ("exposure over context+geometry+detection", pd.concat([X, G, D], axis=1), pd.concat([X, G, D, E], axis=1))]
    rows = []
    for name, A, B in cmp:
        aa, bb, d, lo, hi, _ = r5.gain(A, B, y, groups, boot=a.boot)
        rows.append({"comparison": name, "AUC_base": aa, "AUC_with": bb, "gain": d, "ci_lo": lo, "ci_hi": hi})
        print(f"  done: {name}", flush=True)
    t = pd.DataFrame(rows)
    print("\n", t.round(3).to_string(index=False))
    ref = t.loc[0, "gain"]
    if abs(ref - 0.024) > 0.01:
        print(f"\nWARNING: reference exposure gain {ref:+.3f} differs from the 06 value +0.024: the row set or the features "
              "are not aligned with 06. Do not interpret the other rows until this is explained.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
