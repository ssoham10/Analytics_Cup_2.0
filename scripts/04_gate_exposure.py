"""Gate test for the exposure thesis. Events only.

    python scripts/04_gate_exposure.py            # all 20 matches
    python scripts/04_gate_exposure.py --boot 500

A. Switches, redone: lateral distance between the option and the ball carrier on passing_option rows,
   split into offered vs actually played (targeted). (The switch table in 03 used the wrong columns; ignore it.)
B. Gate: does exposure (SkillCorner's counts of dangerous / easy / line-breaking options) predict
   lead_to_shot BEYOND where and how the attack happens? Out-of-fold by match (GroupKFold), with a
   match-level bootstrap interval for the AUC gain.
Exposure counts are contemporaneous descriptors of the possession, not forecasts.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defvuln.data import fetch  # noqa: E402

CAT = ["third_id_start", "channel_id_start", "penalty_area_start", "game_state_id",
       "team_in_possession_phase_type_id", "team_out_of_possession_phase_type_id", "overall_pressure_start_id"]
NUM = ["last_defensive_line_height_start"]
EXPO = ["n_passing_options", "n_passing_options_ahead", "n_passing_options_last_line_break",
        "n_passing_options_dangerous_not_difficult", "n_passing_options_dangerous_difficult"]


def is_true(s):
    return s.astype(str).str.lower().eq("true")


def as_num(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype(float)
    n = pd.to_numeric(s, errors="coerce")
    if n.notna().sum() >= 0.99 * s.notna().sum():
        return n
    codes, _ = pd.factorize(s)
    out = pd.Series(codes.astype(float), index=s.index)
    out[s.isna()] = np.nan
    return out


def switches_v2(ev):
    po = ev[ev["event_type"] == "passing_option"].copy()
    need = {"y_start", "player_in_possession_y_start", "targeted", "lead_to_shot"}
    if not need <= set(po.columns):
        print("switches_v2: missing", need - set(po.columns))
        return
    po["lateral"] = (po["y_start"] - po["player_in_possession_y_start"]).abs()
    po = po[po["lateral"].notna()].copy()
    po["bin"] = pd.cut(po["lateral"], [-0.1, 10, 25, 80], labels=["<10m", "10-25m", "25m+ (far side)"])
    po["tgt"], po["shot"] = is_true(po["targeted"]), is_true(po["lead_to_shot"])
    off = po.groupby("bin", observed=True).size().rename("offered")
    played = po[po["tgt"]].groupby("bin", observed=True).agg(played=("tgt", "size"), shot_rate=("shot", "mean"))
    t = pd.concat([off, played], axis=1)
    t["played_rate"] = t["played"] / t["offered"]
    t["share_of_played"] = t["played"] / t["played"].sum()
    t["share_of_shot_leading"] = t["played"] * t["shot_rate"] / (t["played"] * t["shot_rate"]).sum()
    if "received" in po:
        t["received_rate"] = po[po["tgt"]].groupby("bin", observed=True)["received"].apply(lambda s: is_true(s).mean())
    print("\nA. Options offered vs actually played, by lateral distance to the ball carrier:\n", t.round(3).to_string())


def oriented_x(pp: pd.DataFrame):
    if not {"x_start", "attacking_side", "third_id_start"} <= set(pp.columns):
        return None
    third = as_num(pp["third_id_start"])
    signs = {}
    for side, g in pp.groupby("attacking_side"):
        c = g["x_start"].rank().corr(third.loc[g.index].rank())
        signs[side] = float(np.sign(c)) if np.isfinite(c) and c != 0 else 1.0
    ref = signs[pp["attacking_side"].value_counts().idxmax()]
    print("x_start vs third_id rank-corr sign by attacking_side (equal signs = already oriented):", signs)
    return pp["x_start"] * pp["attacking_side"].map({k: v * ref for k, v in signs.items()})


def oof_probs(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, folds: int) -> np.ndarray:
    X = X.loc[:, X.notna().any()]  # an all-NaN column crashes HistGradientBoosting
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
        m.fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return p


def gate(ev, folds=5, boot=300, seed=0):
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].copy()
    y = is_true(pp["lead_to_shot"]).astype(int).to_numpy()
    groups = pp["match_id"].to_numpy()
    X = pd.DataFrame(index=pp.index)
    used = []
    for c in CAT + NUM:
        if c in pp.columns and pp[c].notna().sum() > 0:
            X[c] = as_num(pp[c]); used.append(c)
    xa = oriented_x(pp)
    if xa is not None:
        X["x_oriented"] = xa; used.append("x_oriented")
    ex = [c for c in EXPO if c in pp.columns and pp[c].notna().sum() > 50]
    print(f"\nB. Gate. rows={len(pp)}, shot base rate={y.mean():.3f}, matches={len(set(groups))}")
    print("   location/context features:", used)
    print("   exposure features:", ex)
    XA, XB = X.reset_index(drop=True), pd.concat([X, pp[ex].apply(as_num)], axis=1).reset_index(drop=True)
    pa, pb = oof_probs(XA, y, groups, folds), oof_probs(XB, y, groups, folds)
    pe = oof_probs(pp[ex].apply(as_num).reset_index(drop=True), y, groups, folds)
    print(f"   AUC  location+context only : {roc_auc_score(y, pa):.3f}   logloss {log_loss(y, pa):.4f}")
    print(f"   AUC  + exposure            : {roc_auc_score(y, pb):.3f}   logloss {log_loss(y, pb):.4f}")
    print(f"   AUC  exposure only         : {roc_auc_score(y, pe):.3f}   logloss {log_loss(y, pe):.4f}")
    rng = np.random.default_rng(seed)
    ms = np.unique(groups)
    idx = {m: np.where(groups == m)[0] for m in ms}
    d = []
    for _ in range(boot):
        i = np.concatenate([idx[m] for m in rng.choice(ms, len(ms), replace=True)])
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"   AUC gain from exposure: {np.mean(d):+.3f}  (95% bootstrap over matches: {lo:+.3f} to {hi:+.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    index = json.load(open(fetch("matches.json")))
    ids = [m["id"] for m in index[: a.n]]
    ev = pd.concat([pd.read_csv(fetch(f"matches/{i}/{i}_dynamic_events.csv"), low_memory=False) for i in ids],
                   ignore_index=True)
    print(f"{len(ids)} matches, {len(ev)} events")
    switches_v2(ev)
    gate(ev, a.folds, a.boot)


if __name__ == "__main__":
    main()
