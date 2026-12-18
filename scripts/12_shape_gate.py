"""Team-shape gate: does the SHAPE of the defending block add anything beyond SkillCorner's columns?

    python scripts/12_shape_gate.py --selftest          # shape function on a hand-built frame only
    python scripts/12_shape_gate.py                      # needs data_cache/local_geo.csv from 11; parses tracking (~3 min)
    python scripts/12_shape_gate.py --use-cache          # reuse data_cache/shape_geo.csv

At each player_possession start frame, in the attacker-oriented frame (attackers go +x, defenders' own goal at +x),
for the 10 outfield defenders (GK excluded):
  SHAPE (all 10, includes SkillCorner's extrapolated positions): depth, width, convex-hull area, spread around the
    centroid, block centroid relative to the carrier (x, |y|), deepest defender relative to the carrier, width/depth
    of the 4 deepest defenders, largest x-gap between consecutive defenders.
  SHAPE_OBS (detected defenders only, needs >= 5): depth, width, spread, n detected. CAUTION: detected defenders are
    mostly the ones near the ball, so observed-only compactness is partly a detection artefact.
Baselines: full context (as 06, no phase types) and REDUCED context without overall_pressure_start_id and
last_defensive_line_height_start (SkillCorner columns that probably already encode local pressure and line height).
Out-of-fold by match, bootstrap over matches. 0.02 is a rule of thumb, not a threshold.
Exposure and pressure/line-height columns are SkillCorner model outputs from the same tracking.
"""
import argparse, importlib.util, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_s = importlib.util.spec_from_file_location("gate11", ROOT / "scripts" / "11_local_tracking_gate.py")
g11 = importlib.util.module_from_spec(_s); _s.loader.exec_module(g11)
KEYS, SIDE, GEO, DET = g11.KEYS, g11.SIDE, g11.GEO, g11.DET
SHAPE = ["depth", "width", "hull_area", "spread", "cx_rel", "cy_rel_abs", "back_rel", "line4_width", "line4_depth", "max_x_gap"]
SHAPE_OBS = ["depth_o", "width_o", "spread_o", "n_det_def"]
CACHE = ROOT / "data_cache" / "shape_geo.csv"
REMOVE = ["overall_pressure_start_id", "last_defensive_line_height_start"]


def opp_table(mid, players, lineup, pos):
    """Outfield opponents of the carrier at each possession start frame, in the attacker-oriented frame."""
    assert not players.duplicated(KEYS + ["player_id"]).any(), "duplicate (period, frame, player_id) in tracking"
    lu = lineup[["id", "team_id", "player_role.acronym"]].rename(columns={"id": "player_id", "player_role.acronym": "role"})
    assert lu["player_id"].is_unique
    p = pos[["event_id", "period", "frame_start", "player_id", "attacking_side"]].copy()
    for c in ("period", "frame_start", "player_id"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p = p.dropna(subset=["period", "frame_start", "player_id"]).rename(columns={"player_id": "car_id"})
    p[["period", "frame_start", "car_id"]] = p[["period", "frame_start", "car_id"]].astype("int64")
    p["pid"] = str(mid) + "|" + p["event_id"].astype(str)
    assert p["pid"].is_unique
    p["s"] = p["attacking_side"].map(SIDE)
    assert p["s"].notna().all(), "unknown attacking_side values"
    pl = players[KEYS + ["player_id", "x", "y", "is_detected"]].copy()
    pl[["period", "frame", "player_id"]] = pl[["period", "frame", "player_id"]].astype("int64")
    m = p.merge(pl, left_on=["period", "frame_start"], right_on=KEYS, how="inner").merge(lu, on="player_id", how="left")
    assert m["team_id"].notna().mean() > 0.99, "tracking player_ids missing from lineup ids"
    m["det"] = m["is_detected"].map(lambda v: 1.0 if v is True or v == 1 else 0.0)
    car = m["player_id"] == m["car_id"]
    m["cx"], m["cy"], m["ct"] = (m[c].where(car).groupby(m["pid"]).transform("max") for c in ("x", "y", "team_id"))
    o = m[(m["team_id"] != m["ct"]) & (m["role"] != "GK") & m["ct"].notna()].copy()
    o["xo"], o["yo"], o["cxo"], o["cyo"] = o["x"] * o["s"], o["y"] * o["s"], o["cx"] * o["s"], o["cy"] * o["s"]
    return o, p["pid"]


def shape_features(o, all_pids):
    rows = {}
    for pid, g in o.groupby("pid", sort=False):
        xs, ys, det = g["xo"].to_numpy(), g["yo"].to_numpy(), g["det"].to_numpy()
        cx, cy = g["cxo"].iloc[0], g["cyo"].iloc[0]
        if len(xs) < 5:
            continue
        r = {"depth": xs.max() - xs.min(), "width": ys.max() - ys.min()}
        try:
            r["hull_area"] = ConvexHull(np.c_[xs, ys]).volume
        except Exception:
            r["hull_area"] = np.nan
        mx, my = xs.mean(), ys.mean()
        r["spread"] = float(np.hypot(xs - mx, ys - my).mean())
        r["cx_rel"], r["cy_rel_abs"], r["back_rel"] = mx - cx, abs(my - cy), xs.max() - cx
        k = np.argsort(-xs)[:4]
        r["line4_width"], r["line4_depth"] = ys[k].max() - ys[k].min(), xs[k].max() - xs[k].min()
        r["max_x_gap"] = float(np.diff(np.sort(xs)).max())
        d = det == 1
        r["n_det_def"] = int(d.sum())
        if d.sum() >= 5:
            r["depth_o"], r["width_o"] = xs[d].max() - xs[d].min(), ys[d].max() - ys[d].min()
            r["spread_o"] = float(np.hypot(xs[d] - xs[d].mean(), ys[d] - ys[d].mean()).mean())
        rows[pid] = r
    out = pd.DataFrame.from_dict(rows, orient="index").reindex(pd.Index(all_pids, name="pid"))
    for c in SHAPE + SHAPE_OBS:
        if c not in out:
            out[c] = np.nan
    return out.reset_index()


def selftest():
    rows, lu = [], [(1, 1, "CM"), (8, 1, "ST"), (99, 2, "GK")]
    def add(pid, x, y, det, mirror=False):
        rows.append({"period": 1, "frame": 100 + (1000 if mirror else 0), "player_id": pid,
                     "x": -x if mirror else x, "y": -y if mirror else y, "is_detected": det})
    layout = [(30, -15, False), (30, -5, False), (30, 5, False), (30, 15, False),   # back four, not detected
              (15, -10, True), (15, 0, True), (15, 10, True),                         # midfield three
              (0, -5, True), (0, 0, True), (0, 5, True)]                              # front three
    for mir in (False, True):
        add(1, -5, 0, True, mir); add(8, 0, 20, True, mir); add(99, 50, 0, True, mir)
        for i, (x, y, d) in enumerate(layout):
            add(10 + i, x, y, d, mir)
    for i in range(10):
        lu.append((10 + i, 2, "CB"))
    players = pd.DataFrame(rows)
    lineup = pd.DataFrame(lu, columns=["id", "team_id", "player_role.acronym"])
    pos = pd.DataFrame({"event_id": ["a", "b"], "period": [1, 1], "frame_start": [100, 1100], "player_id": [1, 1],
                        "attacking_side": ["left_to_right", "right_to_left"]})
    o, pids = opp_table(5, players, lineup, pos)
    f = shape_features(o, pids).set_index("pid")
    exp = dict(depth=30, width=30, hull_area=600, cx_rel=16.5 + 5, cy_rel_abs=0, back_rel=35, line4_width=30,
               line4_depth=0, max_x_gap=15, n_det_def=6, depth_o=15, width_o=20)
    for pid in ("5|a", "5|b"):
        for k, v in exp.items():
            assert abs(f.loc[pid, k] - v) < 1e-6, (pid, k, f.loc[pid, k], v)
        xs = np.array([15, 15, 15, 0, 0, 0.0]); ys = np.array([-10, 0, 10, -5, 0, 5.0])
        assert abs(f.loc[pid, "spread_o"] - np.hypot(xs - xs.mean(), ys - ys.mean()).mean()) < 1e-6
    print("selftest ok (hand-built frame incl. mirrored direction, simulated only)")


def build_features(index, ev):
    from defvuln.data import fetch, load_match_meta, players_table, parse_tracking
    parts = []
    for k, m in enumerate(index):
        mid = m["id"]; t0 = time.time()
        lineup = players_table(load_match_meta(mid))
        players, _ = parse_tracking(fetch(f"matches/{mid}/{mid}_tracking_extrapolated.jsonl"))
        pos = ev[(ev["match_id"] == mid) & (ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()]
        o, pids = opp_table(mid, players, lineup, pos)
        f = shape_features(o, pids)
        print(f"[{k+1}/{len(index)}] match {mid}: {len(f)} possessions, shape available {f['depth'].notna().mean():.1%}, "
              f"{time.time()-t0:.0f}s", flush=True)
        parts.append(f)
    out = pd.concat(parts, ignore_index=True)
    CACHE.parent.mkdir(exist_ok=True); out.to_csv(CACHE, index=False)
    return out


def run(a):
    from defvuln.data import fetch
    assert g11.CACHE.exists(), "run scripts/11_local_tracking_gate.py first (needs data_cache/local_geo.csv)"
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    sh = pd.read_csv(CACHE) if a.use_cache else build_features(index, ev)
    s = importlib.util.spec_from_file_location("rob05", ROOT / "scripts" / "05_robustness.py")
    r5 = importlib.util.module_from_spec(s); s.loader.exec_module(r5)
    g4 = r5.g4
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    n0 = len(pp)
    for t in (pd.read_csv(g11.CACHE), sh):
        assert t["pid"].is_unique
        pp = pp.merge(t, on="pid", how="left").reset_index(drop=True)
        assert len(pp) == n0, "merge changed the row count"
    cov = pp["depth"].notna().mean()
    print(f"\npossessions {n0}; shape available {cov:.1%}; observed-only shape available {pp['depth_o'].notna().mean():.1%}; "
          f"well-observed (>= 8 of 10 defenders detected) {(pp['det_share_all'] >= 0.8).mean():.1%}")
    assert cov > 0.98, "shape coverage too low: the join or frame lookup is broken"
    print("mean depth %.1f m, width %.1f m, hull area %.0f m2, spread %.1f m" % (pp["depth"].mean(), pp["width"].mean(),
          pp["hull_area"].mean(), pp["spread"].mean()))
    y, groups = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy(), pp["match_id"].to_numpy()
    X, E = r5.build(pp)
    X = X[[c for c in X.columns if c not in r5.PHASE]]
    assert all(c in X.columns for c in REMOVE), f"expected context columns missing: {[c for c in REMOVE if c not in X.columns]}"
    Xr = X.drop(columns=REMOVE)
    G, D = pp[GEO].astype(float), pp[DET].astype(float)
    S, SO = pp[SHAPE].astype(float), pp[SHAPE + SHAPE_OBS].astype(float)
    cat = lambda *p: pd.concat(list(p), axis=1)
    well = (pp["det_share_all"] >= 0.8).to_numpy()
    cmp = [("REFERENCE exposure over full context", X, cat(X, E), None),
           ("SkillCorner pressure + line height over reduced context", Xr, X, None),
           ("our local geometry (11) over reduced context", Xr, cat(Xr, G), None),
           ("shape over reduced context", Xr, cat(Xr, S), None),
           ("shape over full context", X, cat(X, S), None),
           ("shape over full context+exposure+detection", cat(X, E, D), cat(X, E, D, S), None),
           ("shape + observed-only shape over full context+exposure+detection", cat(X, E, D), cat(X, E, D, SO), None),
           ("exposure over full context+shape+detection", cat(X, S, D), cat(X, S, D, E), None),
           ("shape over full context+exposure+detection, WELL-OBSERVED only", cat(X, E, D), cat(X, E, D, S), well)]
    rows = []
    for name, A, B, mask in cmp:
        if mask is None:
            aa, bb, d, lo, hi, _ = r5.gain(A, B, y, groups, boot=a.boot)
            n = len(y)
        else:
            aa, bb, d, lo, hi, _ = r5.gain(A.loc[mask], B.loc[mask], y[mask], groups[mask], boot=a.boot)
            n = int(mask.sum())
        rows.append({"comparison": name, "n": n, "AUC_base": aa, "AUC_with": bb, "gain": d, "ci_lo": lo, "ci_hi": hi})
        print(f"  done: {name}", flush=True)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\n", t.round(3).to_string(index=False))
    if abs(t.loc[0, "gain"] - 0.024) > 0.01:
        print(f"\nWARNING: reference gain {t.loc[0, 'gain']:+.3f} differs from +0.024: rows not aligned with 06; "
              "do not interpret the other rows until explained.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
