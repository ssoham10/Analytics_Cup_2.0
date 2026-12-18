"""Per-match tracking audit across ALL matches. Streams one match at a time (no concatenation).

    python scripts/09_tracking_audit.py --selftest          # mechanics on a tiny simulated match only
    python scripts/09_tracking_audit.py --n 2               # first 2 matches (time it before the full run)
    python scripts/09_tracking_audit.py                     # all matches in matches.json
    python scripts/09_tracking_audit.py --suffix tracking_extrapolated.jsonl

--suffix is an ASSUMPTION about the tracking file name (matches/<id>/<id>_<suffix>); fetch fails loudly if wrong.
Checks per match: frame rate, frames, players/frame, pitch size (meta vs observed), share outside lines,
lineup-id coverage, ball coverage, detection share overall and by distance to ball, and a COORDINATE CHECK:
tracked carrier position at the player_possession start frame vs the event's x_start/y_start, raw vs
oriented by attacking_side (tells which convention each match uses). Then flags matches that deviate
from the others (robust z > 3.5; a screening rule, not a test). Output: data_cache/tracking_audit.csv.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
KEYS = ["period", "frame"]
SIDE = {"left_to_right": 1, "right_to_left": -1}


def audit_match(mid, players, ball, lineup, ev, meta_L=np.nan, meta_W=np.nan):
    o = {"match_id": mid, "rows": len(players)}
    fr = players.drop_duplicates(KEYS)[KEYS + ["timestamp"]].sort_values(KEYS)
    o["frames"] = len(fr)
    o["players_per_frame"] = len(players) / len(fr)
    dts = pd.to_timedelta(fr["timestamp"].astype(str), errors="coerce").dt.total_seconds()
    d = pd.DataFrame({"p": fr["period"].to_numpy(), "f": fr["frame"].to_numpy(), "t": dts.to_numpy()})
    g = d.groupby("p")
    df_, dt_ = g["f"].diff(), g["t"].diff()
    ok = (df_ > 0) & (dt_ > 0)
    o["fps"] = float((df_[ok] / dt_[ok]).median()) if ok.any() else np.nan
    o["frame_gap_share"] = float((df_.dropna() != df_.dropna().median()).mean()) if df_.notna().any() else np.nan
    x, y = players["x"].astype(float), players["y"].astype(float)
    o["L_meta"], o["W_meta"] = meta_L, meta_W
    o["L_obs"], o["W_obs"] = float(x.quantile(.999) - x.quantile(.001)), float(y.quantile(.999) - y.quantile(.001))
    L = meta_L if np.isfinite(meta_L) else 105.0
    W = meta_W if np.isfinite(meta_W) else 68.0
    o["outside_share"] = float(((x.abs() > L / 2) | (y.abs() > W / 2)).mean())
    o["lineup_id_cov"] = float(players["player_id"].isin(set(lineup["id"])).mean())
    o["ball_cov"] = float(ball["bx"].notna().mean())
    det = players["is_detected"].astype(float)
    o["detected"] = float(det.mean())
    b = ball.dropna(subset=["bx", "by"])[KEYS + ["bx", "by"]].drop_duplicates(KEYS)
    m = players[KEYS + ["x", "y"]].assign(det=det.to_numpy()).merge(b, on=KEYS, how="inner")
    dist = np.hypot(m["x"] - m["bx"], m["y"] - m["by"])
    for lo, hi in ((0, 10), (10, 20), (20, 35), (35, 999)):
        s = (dist >= lo) & (dist < hi)
        o[f"det_{lo}_{hi if hi < 999 else 'inf'}"] = float(m.loc[s, "det"].mean()) if s.any() else np.nan
    pos = ev[(ev["match_id"] == mid) & (ev["event_type"] == "player_possession")].copy()
    for c in ("frame_start", "player_id", "x_start", "y_start", "period"):
        pos[c] = pd.to_numeric(pos[c], errors="coerce")
    pos = pos.dropna(subset=["frame_start", "player_id", "x_start", "y_start", "period"])
    j = pos.merge(players.rename(columns={"x": "xt", "y": "yt"}), left_on=["period", "frame_start", "player_id"],
                  right_on=["period", "frame", "player_id"], how="inner")
    o["ev_merge_rate"] = len(j) / max(len(pos), 1)
    if len(j):
        s = j["attacking_side"].map(SIDE).fillna(0).to_numpy()
        e_raw = np.hypot(j["xt"] - j["x_start"], j["yt"] - j["y_start"])
        e_ori = np.hypot(j["xt"] * s - j["x_start"], j["yt"] * s - j["y_start"])
        o["coord_err_raw"], o["coord_err_oriented"] = float(e_raw.median()), float(e_ori.median())
        # medians tie at 0 when >50% of carriers attack left_to_right, so also compare the share within 1 m
        o["ok1m_raw"], o["ok1m_oriented"] = float((e_raw < 1).mean()), float((e_ori < 1).mean())
        o["coord_best"] = ("oriented" if o["ok1m_oriented"] > o["ok1m_raw"] + 0.02
                           else "raw" if o["ok1m_raw"] > o["ok1m_oriented"] + 0.02 else "tie")
        offs = {}
        for off in range(-2, 3):
            jj = pos.assign(_f=pos["frame_start"] + off).merge(
                players.rename(columns={"x": "xt", "y": "yt"}), left_on=["period", "_f", "player_id"],
                right_on=["period", "frame", "player_id"], how="inner")
            ss = jj["attacking_side"].map(SIDE).fillna(0).to_numpy()
            offs[off] = float(np.hypot(jj["xt"] * ss - jj["x_start"], jj["yt"] * ss - jj["y_start"]).median()) if len(jj) else np.inf
        o["best_frame_offset"] = min(offs, key=offs.get)
    else:
        o["coord_err_raw"] = o["coord_err_oriented"] = np.nan; o["coord_best"] = "none"; o["best_frame_offset"] = np.nan
    return o


def flag(tab, cols, z=3.5):
    out = []
    for c in cols:
        v = tab[c].astype(float)
        med = v.median(); mad = (v - med).abs().median() * 1.4826
        if not np.isfinite(mad) or mad == 0:
            continue
        for mid, zz in ((tab.loc[i, "match_id"], (v[i] - med) / mad) for i in v.index if np.isfinite(v[i])):
            if abs(zz) > z:
                out.append((c, mid, round(float(tab.loc[tab.match_id == mid, c].iloc[0]), 3), round(med, 3), round(zz, 1)))
    return out


def selftest():
    rng = np.random.default_rng(0)
    rows, brow = [], []
    for per in (1, 2):
        for f in range(10 * per, 10 * per + 600):
            bx, by = rng.uniform(-40, 40), rng.uniform(-25, 25)
            ts = f"00:{(f // 600):02d}:{(f % 600) / 10:05.2f}"
            brow.append({"period": per, "frame": f, "timestamp": ts, "bx": bx, "by": by})
            for pid in range(22):
                rows.append({"period": per, "frame": f, "timestamp": ts, "player_id": pid,
                             "x": rng.uniform(-52, 52), "y": rng.uniform(-34, 34),
                             "is_detected": bool(rng.random() < (0.9 if pid < 6 else 0.4))})
    players, ball = pd.DataFrame(rows), pd.DataFrame(brow)
    lineup = pd.DataFrame({"id": range(22)})
    # events: carrier = player 3 at frame 100+; event coords = tracked coords oriented by attacking_side
    sel = players[(players.player_id == 3) & (players.frame.isin(range(20, 300, 20)))]
    ev = pd.DataFrame({"match_id": 1, "event_type": "player_possession", "period": sel["period"],
                       "frame_start": sel["frame"], "player_id": 3,
                       "attacking_side": ["right_to_left" if i % 2 else "left_to_right" for i in range(len(sel))]})
    s = ev["attacking_side"].map(SIDE).to_numpy()
    ev["x_start"], ev["y_start"] = sel["x"].to_numpy() * s, sel["y"].to_numpy() * s
    o = audit_match(1, players, ball, lineup, ev, 105.0, 68.0)
    assert abs(o["fps"] - 10) < 0.5, o["fps"]
    assert o["coord_best"] == "oriented" and o["best_frame_offset"] == 0 and o["coord_err_oriented"] < 1e-9 and o["coord_err_raw"] > 5, o
    assert o["players_per_frame"] == 22 and o["lineup_id_cov"] == 1.0 and o["ev_merge_rate"] == 1.0
    assert 0.50 < o["detected"] < 0.59, o["detected"]  # expected (6*0.9+16*0.4)/22 = 0.545
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()})
    tab = pd.DataFrame([{**o, "match_id": i, "detected": 0.5 + 0.01 * i} for i in range(10)] + [{**o, "match_id": 99, "detected": 0.1}])
    f = flag(tab, ["detected"])
    assert f and f[0][1] == 99, f
    print("selftest ok (simulated data only); flag output:", f)


def run(a):
    from defvuln.data import fetch, load_match_meta, players_table, parse_tracking
    index = json.load(open(fetch("matches.json")))[: a.n]
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    rows = []
    for k, m in enumerate(index):
        mid = m["id"]; t0 = time.time()
        meta = load_match_meta(mid)
        if k == 0:
            print("meta keys:", sorted(meta.keys()))
        lineup = players_table(meta)
        assert "id" in lineup.columns, f"lineup has no 'id' column: {list(lineup.columns)}"
        L, W = (pd.to_numeric(meta.get(c), errors="coerce") for c in ("pitch_length", "pitch_width"))
        path = fetch(f"matches/{mid}/{mid}_{a.suffix}")
        players, ball = parse_tracking(path)
        o = audit_match(mid, players, ball, lineup, ev, float(L) if pd.notna(L) else np.nan,
                        float(W) if pd.notna(W) else np.nan)
        o["n_no_period"] = players.attrs.get("n_frames_no_period", np.nan)
        o["secs"] = time.time() - t0
        rows.append(o)
        print(f"[{k+1}/{len(index)}] match {mid}: {o['frames']} frames, fps {o['fps']:.1f}, detected {o['detected']:.2f}, "
              f"coord best {o['coord_best']} (err {min(o['coord_err_raw'], o['coord_err_oriented']):.2f} m), {o['secs']:.0f}s", flush=True)
        del players, ball
    tab = pd.DataFrame(rows)
    out = ROOT / "data_cache" / "tracking_audit.csv"
    out.parent.mkdir(exist_ok=True); tab.to_csv(out, index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    print("\n", tab.drop(columns=["rows"]).round(3).to_string(index=False))
    print("\ncoord_best counts:", tab["coord_best"].value_counts().to_dict())
    cols = ["fps", "frames", "players_per_frame", "L_obs", "W_obs", "outside_share", "lineup_id_cov", "ball_cov",
            "detected", "det_0_10", "det_10_20", "det_20_35", "det_35_inf", "ev_merge_rate", "coord_err_oriented", "coord_err_raw"]
    print("\nOutliers (column, match, value, median, robust z):")
    for r in flag(tab, cols):
        print("  ", r)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--suffix", default="tracking_extrapolated.jsonl")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
