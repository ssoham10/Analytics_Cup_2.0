"""Two lenses on the same possession: exposure (pitch-wide options) and engagement (defender at the ball).

    python scripts/06_two_lens.py

0. Link check: do passing_option / on_ball_engagement rows join to player_possession rows?
1. Incremental value: exposure vs engagement features, each on top of context and of each other
   (out-of-fold by match, bootstrap CI over matches).
2. Descriptive: among possessions that were engaged, shot rate by far-side exposure x whether the
   engagement stopped/reduced danger.
Engagement outcome flags (stop/reduce danger, beaten) describe the possession, so treat this as
explanation of what separates dangerous possessions, not as forecasting.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from defvuln.data import fetch  # noqa: E402

_s = importlib.util.spec_from_file_location("rob05", ROOT / "scripts" / "05_robustness.py")
r5 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(r5)
g4, PHASE = r5.g4, r5.PHASE
FLAGS = ["beaten_by_possession", "beaten_by_movement", "force_backward",
         "stop_possession_danger", "reduce_possession_danger"]
LINK = "associated_player_possession_event_id"


def norm_id(s: pd.Series) -> pd.Series:
    """Ids as strings (they may be non-numeric); strips a trailing '.0' left by float parsing."""
    return s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def assign_possession(rows: pd.DataFrame, pos: pd.DataFrame) -> pd.Series:
    """Fallback join: attach each row to the player_possession of the same carrier whose frame span contains it."""
    r = rows.dropna(subset=["frame_start", "player_in_possession_id"]).copy()
    r["_f"], r["_p"], r["_idx"] = r["frame_start"].astype(float), r["player_in_possession_id"].astype(float), r.index
    p = pos.dropna(subset=["frame_start", "frame_end", "player_id"])[
        ["match_id", "player_id", "frame_start", "frame_end", "pid"]].copy()
    p["_f"], p["_p"], p["_pfe"] = p["frame_start"].astype(float), p["player_id"].astype(float), p["frame_end"].astype(float)
    p = p.rename(columns={"pid": "pid_pos"})[["match_id", "_f", "_p", "_pfe", "pid_pos"]]
    m = pd.merge_asof(r[["match_id", "_f", "_p", "_idx"]].sort_values("_f"), p.sort_values("_f"),
                      on="_f", by=["match_id", "_p"], direction="backward")
    m = m[m["_f"] <= m["_pfe"]]
    out = pd.Series(pd.NA, index=rows.index, dtype="string")
    out.loc[m["_idx"].to_numpy()] = m["pid_pos"].to_numpy()
    return out


def get_pid(rows: pd.DataFrame, pos: pd.DataFrame, label: str) -> pd.Series:
    pids = set(pos["pid"].dropna())
    pid = (norm_id(rows["match_id"]) + "|" + norm_id(rows[LINK])) if LINK in rows else pd.Series(pd.NA, index=rows.index, dtype="string")
    cover = pid.isin(pids).mean() if len(rows) else 0.0
    if cover < 0.5:
        pid = assign_possession(rows, pos)
        print(f"   {label}: id link coverage {cover:.1%} -> frame/carrier fallback matched {pid.notna().mean():.1%}")
    else:
        print(f"   {label}: id link matched {cover:.1%}")
    return pid


def link_report(ev):
    pp = ev[ev["event_type"] == "player_possession"]
    print("0. Sample ids  player_possession.event_id:", pp["event_id"].head(3).tolist())
    for t in ("on_ball_engagement", "passing_option", "off_ball_run"):
        sub = ev[ev["event_type"] == t]
        print(f"   {t}.{LINK}: non-null {sub[LINK].notna().mean():.1%}, sample {sub[LINK].dropna().head(3).tolist()}")


def possession_table(ev) -> pd.DataFrame:
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].copy()
    pp["pid"] = norm_id(pp["match_id"]) + "|" + norm_id(pp["event_id"])  # event_ids repeat across matches
    assert pp["pid"].is_unique, "possession keys not unique even with match_id"
    print("   linking rows to possessions:")
    po = ev[ev["event_type"] == "passing_option"].copy()
    po["pid"] = get_pid(po, pp, "passing_option")
    po["far"] = ((po["y_start"] - po["player_in_possession_y_start"]).abs() >= 25)
    po["dang"] = g4.is_true(po["dangerous"])
    a = pd.DataFrame({"pid": po["pid"], "far_dang": (po["dang"] & po["far"]).astype(int),
                      "near_dang": (po["dang"] & ~po["far"]).astype(int), "far_opts": po["far"].astype(int)})
    a = a.dropna(subset=["pid"]).groupby("pid").sum()
    en = ev[ev["event_type"] == "on_ball_engagement"].copy()
    en["pid"] = get_pid(en, pp, "on_ball_engagement")
    cols = {"n_eng": ("event_id", "size")}
    for c in FLAGS:
        if c in en:
            en[c + "_f"] = g4.is_true(en[c])
            cols["en_" + c] = (c + "_f", "max")
    if "distance_to_player_in_possession_start" in en:
        en["eng_dist"] = pd.to_numeric(en["distance_to_player_in_possession_start"], errors="coerce")
        cols["eng_dist"] = ("eng_dist", "mean")
    e = en.dropna(subset=["pid"]).groupby("pid").agg(**cols)
    out = pp.merge(a, left_on="pid", right_index=True, how="left").merge(e, left_on="pid", right_index=True, how="left")
    for c in ["far_dang", "near_dang", "far_opts", "n_eng"] + [f"en_{f}" for f in FLAGS if f"en_{f}" in out]:
        out[c] = out[c].fillna(0).astype(float)
    out["has_eng"] = (out["n_eng"] > 0).astype(float)
    return out.reset_index(drop=True)


def main():
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    run(ev)


def run(ev):
    link_report(ev)
    pp = possession_table(ev)
    if pp["has_eng"].mean() < 0.05:
        raise SystemExit(f"STOP: only {pp['has_eng'].mean():.1%} of possessions linked to an engagement; "
                         "the join is broken, fix it before modelling.")
    y, groups = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy(), pp["match_id"].to_numpy()
    X, E = r5.build(pp)
    X = X[[c for c in X.columns if c not in PHASE]]
    FN = pp[["far_dang", "near_dang", "far_opts"]]
    EN = pp[[c for c in ["n_eng", "has_eng", "eng_dist"] + [f"en_{f}" for f in FLAGS] if c in pp.columns]]
    print("   engagement features used:", list(EN.columns))
    print(f"\n1. {len(pp)} possessions, shot rate {y.mean():.3f}; engaged possessions {pp['has_eng'].mean():.1%}")
    print("   (baseline context excludes phase types; those nearly encode the outcome)")
    cmp = [("exposure over context", X, pd.concat([X, E], axis=1)),
           ("far/near split over context+exposure", pd.concat([X, E], axis=1), pd.concat([X, E, FN], axis=1)),
           ("engagement over context", X, pd.concat([X, EN], axis=1)),
           ("engagement over context+exposure", pd.concat([X, E], axis=1), pd.concat([X, E, EN], axis=1)),
           ("exposure over context+engagement", pd.concat([X, EN], axis=1), pd.concat([X, EN, E], axis=1))]
    rows = []
    for name, A, B in cmp:
        a, b, d, lo, hi, _ = r5.gain(A, B, y, groups)
        rows.append({"comparison": name, "AUC_base": a, "AUC_with": b, "gain": d, "ci_lo": lo, "ci_hi": hi})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    m = pp["has_eng"] == 1
    red = (pp.get("en_stop_possession_danger", pd.Series(0.0, index=pp.index))
           + pp.get("en_reduce_possession_danger", pd.Series(0.0, index=pp.index))) > 0
    d = pd.DataFrame({"far_exposed": pp.loc[m, "far_dang"] >= 1, "engagement_cut_danger": red[m],
                      "shot": y[m.to_numpy()]})
    print("\n2. Engaged possessions: shot rate by far-side exposure x engagement outcome\n",
          d.groupby(["far_exposed", "engagement_cut_danger"]).agg(n=("shot", "size"), shot_rate=("shot", "mean")).round(3).to_string())


if __name__ == "__main__":
    main()
