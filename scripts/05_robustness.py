"""Robustness of the exposure result. Events only.

    python scripts/05_robustness.py

1. Ablations: does the exposure gain survive when the baseline loses its strongest context features
   (phase types) or is reduced to location only?
2. Final-third stratum: does exposure still add information where field-position confounding is smallest?
3. Team level: context-adjusted exposure and shots conceded per defending team. Split-half stability
   across teams and the link between the two residuals (opponent quality still not controlled).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defvuln.data import fetch  # noqa: E402

_spec = importlib.util.spec_from_file_location("gate04", ROOT / "scripts" / "04_gate_exposure.py")
g4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(g4)

PHASE = ["team_in_possession_phase_type_id", "team_out_of_possession_phase_type_id"]
LOC = ["third_id_start", "x_oriented", "penalty_area_start", "channel_id_start"]


def build(pp: pd.DataFrame):
    X = pd.DataFrame(index=pp.index)
    for c in g4.CAT + g4.NUM:
        if c in pp.columns and pp[c].notna().sum() > 0:
            X[c] = g4.as_num(pp[c])
    xa = g4.oriented_x(pp)
    if xa is not None:
        X["x_oriented"] = xa
    ex = [c for c in g4.EXPO if c in pp.columns and pp[c].notna().sum() > 50]
    return X, pp[ex].apply(g4.as_num)


def gain(XA, XB, y, groups, folds=5, boot=300, seed=0):
    XA, XB = XA.reset_index(drop=True), XB.reset_index(drop=True)
    pa, pb = g4.oof_probs(XA, y, groups, folds), g4.oof_probs(XB, y, groups, folds)
    rng, ms = np.random.default_rng(seed), np.unique(groups)
    idx = {m: np.where(groups == m)[0] for m in ms}
    d = []
    for _ in range(boot):
        i = np.concatenate([idx[m] for m in rng.choice(ms, len(ms), replace=True)])
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return roc_auc_score(y, pa), roc_auc_score(y, pb), float(np.mean(d)), lo, hi, pa


def ablations(pp, y, groups, boot):
    X, E = build(pp)
    variants = {"full context": list(X.columns),
                "no phase types": [c for c in X.columns if c not in PHASE],
                "location only": [c for c in LOC if c in X.columns]}
    rows = []
    for name, cols in variants.items():
        a, b, d, lo, hi, _ = gain(X[cols], pd.concat([X[cols], E], axis=1), y, groups, boot=boot)
        rows.append({"baseline": name, "n_feat": len(cols), "AUC_base": a, "AUC_+expo": b, "gain": d, "ci_lo": lo, "ci_hi": hi})
    print("\n1. Ablations:\n", pd.DataFrame(rows).round(3).to_string(index=False))
    third = pp.groupby("third_id_start")["lead_to_shot"].apply(lambda s: g4.is_true(s).mean()).idxmax()
    m = (pp["third_id_start"] == third).to_numpy()
    cols = [c for c in X.columns if c != "third_id_start"]
    a, b, d, lo, hi, _ = gain(X.loc[m, cols], pd.concat([X.loc[m, cols], E.loc[m]], axis=1), y[m], groups[m], boot=boot)
    print(f"\n2. Final-third stratum (third_id_start == {third}, highest shot rate): n={m.sum()}, "
          f"AUC {a:.3f} -> {b:.3f}, gain {d:+.3f} ({lo:+.3f} to {hi:+.3f})")
    return X, E


def oof_poisson(X, y, groups, folds=5):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
        m.fit(X.iloc[tr], y[tr])
        p[te] = m.predict(X.iloc[te])
    return p


def team_level(pp, X, y, groups, index):
    col = "n_passing_options_dangerous_not_difficult"
    meta = {m["id"]: (m["home_team"]["id"], m["away_team"]["id"], m["date_time"]) for m in index}
    name = {m[s]["id"]: (m[s].get("short_name") or m[s]["id"]) for m in index for s in ("home_team", "away_team")}
    Xc = X.reset_index(drop=True)
    expo = g4.as_num(pp[col]).fillna(0).to_numpy()
    r_expo = expo - oof_poisson(Xc, expo, groups)
    r_shot = y - g4.oof_probs(Xc, y, groups, 5)
    d = pd.DataFrame({"match_id": groups, "team_id": pp["team_id"].to_numpy(), "r_expo": r_expo, "r_shot": r_shot})
    d = d[d["match_id"].isin(meta)]
    d["def_team"] = [meta[m][1] if t == meta[m][0] else meta[m][0] for m, t in zip(d["match_id"], d["team_id"])]
    g = d.groupby(["def_team", "match_id"]).agg(r_expo=("r_expo", "mean"), r_shot=("r_shot", "mean"),
                                                 n=("r_expo", "size")).reset_index()
    g["date"] = g["match_id"].map(lambda m: meta[m][2])
    g = g.sort_values(["def_team", "date"])
    g["k"] = g.groupby("def_team").cumcount()
    print(f"\n3. Team level (residuals vs context-only expectation), {len(g)} team-games")
    for v in ("r_expo", "r_shot"):
        a = g[g["k"] % 2 == 0].groupby("def_team")[v].mean()
        b = g[g["k"] % 2 == 1].groupby("def_team")[v].mean()
        j = pd.concat([a, b], axis=1, keys=["A", "B"]).dropna()
        print(f"   split-half r of {v}: {j['A'].corr(j['B']):.2f} over {len(j)} teams")
    print(f"   corr(r_expo, r_shot) across team-games: {g['r_expo'].corr(g['r_shot']):.2f}")
    t = g.groupby("def_team").agg(games=("match_id", "nunique"), r_expo=("r_expo", "mean"), r_shot=("r_shot", "mean"))
    t.index = [name[i] for i in t.index]
    print(t.sort_values("r_expo", ascending=False).round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True)
    y, groups = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy(), pp["match_id"].to_numpy()
    X, _ = ablations(pp, y, groups, a.boot)
    team_level(pp, X, y, groups, index)


if __name__ == "__main__":
    main()
