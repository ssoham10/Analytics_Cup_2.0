"""League-wide situational vulnerability table, pooled over all team-games. Events only.

    python scripts/13_situation_table.py --selftest      # mechanics on hand-built / simulated data only
    python scripts/13_situation_table.py                 # all matches, writes results/situation_table.csv
    python scripts/13_situation_table.py --boot 5000

Question: in which defensive situations do dangerous, easy passing options (SkillCorner's
n_passing_options_dangerous_not_difficult >= 1, a model output from the same tracking) pile up, and do the
possessions in those situations lead to shots more often (real outcome: lead_to_shot)?

Unit: one player_possession; the DEFENDING team is the other team of the match. Situation dimensions are fixed in
advance (cell count is printed; all cells are reported, none dropped):
  defensive phase (team_out_of_possession_phase_type), defender score state (opponent_team_score - team_score,
  from the defender's side), third, channel, third x channel, line-height tertile (pooled), overall pressure.
Per cell: n, matches, team-games, exposure rate, shot rate, difference to the league rate, and for non-location
dimensions the excess over a location-only out-of-fold expectation (so "more exposed than its field position
explains"). Uncertainty: bootstrap over MATCHES (each match contributes both defending teams). The league reference
includes the cell itself, so differences are slightly conservative. The expectation model's own error is not
propagated. Cells below 200 possessions or 10 matches are flagged small.

Not claims: with ~40 cells, about 5% would exclude 0 by chance (cells are not independent), so "CI excludes 0" is
exploratory. Phase types nearly encode the outcome (baseline AUC 0.894 in 06), so shot rate by phase is partly
definitional. Cell membership is contemporaneous description, not forecast, and not causal.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "results" / "situation_table.csv"
EXPO_COL = "n_passing_options_dangerous_not_difficult"
LOCATION_DIMS = {"third", "channel", "third x channel"}   # adjusting these for location would remove them
MIN_N, MIN_M = 200, 10
STATE_LABELS = ["defender trailing", "level", "defender leading"]
LINE_LABELS = ["line height T1 (lowest)", "line height T2", "line height T3 (highest)"]
REPRO = {0: 0.057, 1: 0.24, 2: 0.35}   # journal section 4: shot rate by exposure count (0, 1, 2)


# ---------------------------------------------------------------- pure helpers (selftested)
def defending_team(team_id: pd.Series, match_id: pd.Series, meta: dict) -> pd.Series:
    """Other team of the match. meta: {match_id: (home_id, away_id)}. Fails loud on unknown matches or teams."""
    home = match_id.map({m: v[0] for m, v in meta.items()})
    away = match_id.map({m: v[1] for m, v in meta.items()})
    assert home.notna().all(), f"matches missing from matches.json: {match_id[home.isna()].unique()[:5]}"
    ok = (team_id == home) | (team_id == away)
    assert ok.all(), f"{int((~ok).sum())} possessions whose team_id is neither home nor away team"
    return away.where(team_id == home, home).astype("int64")


def _text(s: pd.Series) -> pd.Series:
    """Object series of str, missing -> None (safe for == comparisons)."""
    return pd.Series([None if pd.isna(v) else str(v) for v in s], index=s.index, dtype=object)


def add_dims(pp: pd.DataFrame) -> dict[str, pd.Series]:
    """Situation dimensions (all in the attacker-oriented event frame; labels come from SkillCorner text columns)."""
    def lab(name, fallback):
        col = name if (name in pp and pp[name].notna().any()) else fallback
        assert col in pp and pp[col].notna().any(), f"neither {name} nor {fallback} is usable"
        return _text(pp[col])
    d = pd.to_numeric(pp["opponent_team_score"], errors="coerce") - pd.to_numeric(pp["team_score"], errors="coerce")
    state = pd.cut(d, [-np.inf, -0.5, 0.5, np.inf], labels=STATE_LABELS)   # defender score minus attacker score
    h = pd.to_numeric(pp["last_defensive_line_height_start"], errors="coerce")
    line = pd.qcut(h.rank(method="first"), 3, labels=LINE_LABELS)
    third, chan = lab("third_start", "third_id_start"), lab("channel_start", "channel_id_start")
    both = third.where(third.isna() | chan.isna(), third + " | " + chan)
    return {"defensive phase": lab("team_out_of_possession_phase_type", "team_out_of_possession_phase_type_id"),
            "defender score state": _text(state),
            "third": third, "channel": chan, "third x channel": both,
            "line height tertile": _text(line),
            "overall pressure": lab("overall_pressure_start", "overall_pressure_start_id")}


def cell_table(df: pd.DataFrame, dims: dict, boot=2000, seed=0, min_n=MIN_N, min_m=MIN_M,
               adjust_skip=LOCATION_DIMS) -> pd.DataFrame:
    """One row per (dimension, cell). df: match_id, def_team, expo (0/1), shot (0/1), expo_exp (out-of-fold P(expo))."""
    need = {"match_id", "def_team", "expo", "shot", "expo_exp"}
    assert need <= set(df.columns), f"missing columns: {need - set(df.columns)}"
    assert set(np.unique(df["expo"])) <= {0, 1} and set(np.unique(df["shot"])) <= {0, 1}, "expo/shot must be 0/1"
    assert np.isfinite(df["expo_exp"]).all(), "non-finite expectation"
    matches = np.sort(df["match_id"].unique())
    M = len(matches)
    mi = df["match_id"].map(pd.Series(np.arange(M), index=matches)).to_numpy()
    expo, shot, exp_ = (df[c].to_numpy(float) for c in ("expo", "shot", "expo_exp"))
    if boot > 0:
        draws = np.random.default_rng(seed).integers(0, M, size=(boot, M))
        W = np.stack([np.bincount(r, minlength=M) for r in draws]).astype(float)
    else:
        W = np.ones((1, M))

    def pm(v, mask):
        return np.bincount(mi[mask], weights=v[mask], minlength=M)
    allm = np.ones(len(df), bool)
    Ln, Le, Ls = pm(np.ones(len(df)), allm), pm(expo, allm), pm(shot, allm)
    pt_le, pt_ls = Le.sum() / Ln.sum(), Ls.sum() / Ln.sum()

    def ci(x):
        x = x[np.isfinite(x)]
        return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if boot > 0 and len(x) > 20 else (np.nan, np.nan)
    rows = []
    with np.errstate(divide="ignore", invalid="ignore"):
        lg_e, lg_s = (W @ Le) / (W @ Ln), (W @ Ls) / (W @ Ln)
        for dim, s in dims.items():
            s = s.reset_index(drop=True)
            assert len(s) == len(df), f"dimension {dim}: length mismatch"
            for cell in sorted(s.dropna().unique(), key=str):
                mask = s.eq(cell).to_numpy(bool)
                n, e, sh, x = pm(np.ones(len(df)), mask), pm(expo, mask), pm(shot, mask), pm(exp_, mask)
                Wn = W @ n
                r = {"dimension": dim, "cell": cell, "n": int(n.sum()), "matches": int((n > 0).sum()),
                     "team_games": int(df.loc[mask, ["match_id", "def_team"]].drop_duplicates().shape[0]),
                     "expo_rate": e.sum() / n.sum(), "league_expo": pt_le,
                     "expo_diff": e.sum() / n.sum() - pt_le,
                     "shot_rate": sh.sum() / n.sum(), "league_shot": pt_ls, "shot_diff": sh.sum() / n.sum() - pt_ls}
                r["expo_diff_lo"], r["expo_diff_hi"] = ci((W @ e) / Wn - lg_e)
                r["shot_diff_lo"], r["shot_diff_hi"] = ci((W @ sh) / Wn - lg_s)
                if dim in adjust_skip:
                    r.update(expo_excess=np.nan, expo_excess_lo=np.nan, expo_excess_hi=np.nan,
                             expo_expected=np.nan, expo_ratio=np.nan, expo_ratio_lo=np.nan, expo_ratio_hi=np.nan)
                else:
                    r["expo_excess"] = (e.sum() - x.sum()) / n.sum()
                    r["expo_excess_lo"], r["expo_excess_hi"] = ci((W @ e - W @ x) / Wn)
                    r["expo_expected"] = x.sum() / n.sum()
                    r["expo_ratio"] = e.sum() / x.sum()            # observed / expected exposure given location
                    r["expo_ratio_lo"], r["expo_ratio_hi"] = ci((W @ e) / (W @ x))
                r["small"] = bool(r["n"] < min_n or r["matches"] < min_m)
                rows.append(r)
    t = pd.DataFrame(rows)
    for k in ("expo_diff", "shot_diff", "expo_excess"):
        t[k + "_excl0"] = (t[k + "_lo"] > 0) | (t[k + "_hi"] < 0)
    return t


# ---------------------------------------------------------------- selftest (simulated / hand-built only)
def selftest():
    # 1. hand-computed point estimates (boot=0): 2 matches, cell X = rows 0,1 | 4,5
    df = pd.DataFrame({"match_id": [1] * 4 + [2] * 4, "def_team": [10, 10, 11, 11, 12, 12, 13, 13],
                       "expo": [1, 0, 0, 0, 0, 0, 1, 1], "shot": [1, 0, 0, 0, 0, 1, 0, 0],
                       "expo_exp": [0.25] * 8})
    dims = {"d": pd.Series(["X", "X", "Y", "Y", "X", "X", "Y", "Y"])}
    t = cell_table(df, dims, boot=0).set_index("cell")
    assert t.loc["X", "n"] == 4 and t.loc["X", "matches"] == 2 and t.loc["X", "team_games"] == 2
    assert abs(t.loc["X", "expo_rate"] - 0.25) < 1e-12 and abs(t.loc["Y", "expo_rate"] - 0.5) < 1e-12
    assert abs(t.loc["X", "expo_diff"] - (0.25 - 3 / 8)) < 1e-12
    assert abs(t.loc["X", "shot_rate"] - 0.5) < 1e-12 and abs(t.loc["Y", "shot_diff"] - (0 - 2 / 8)) < 1e-12
    assert abs(t.loc["X", "expo_excess"] - (1 / 4 - 0.25)) < 1e-12
    assert abs(t.loc["X", "expo_ratio"] - 1.0) < 1e-12 and abs(t.loc["Y", "expo_ratio"] - 2.0) < 1e-12
    assert abs(t.loc["X", "expo_expected"] - 0.25) < 1e-12
    assert t["small"].all()
    # 2. defending team and dimension helpers
    pp = pd.DataFrame({"match_id": [1, 1, 2], "team_id": [10, 20, 30]})
    assert defending_team(pp["team_id"], pp["match_id"], {1: (10, 20), 2: (40, 30)}).tolist() == [20, 10, 40]
    try:
        defending_team(pp["team_id"], pp["match_id"], {1: (10, 20), 2: (40, 99)})
        raise SystemExit("selftest failed: unknown team not caught")
    except AssertionError:
        pass
    q = pd.DataFrame({"team_score": [0, 1, 2, np.nan], "opponent_team_score": [1, 1, 0, 0],
                      "last_defensive_line_height_start": [10.0, 20.0, 30.0, 40.0],  # 4 values: T1 holds two
                      "third_start": ["att", "mid", None, "def"], "channel_start": ["c", "w", "c", "w"],
                      "team_out_of_possession_phase_type": ["a", "b", "a", "b"],
                      "overall_pressure_start": ["lo", "hi", "lo", "hi"]})
    dm = add_dims(q)
    assert dm["defender score state"].tolist() == ["defender leading", "level", "defender trailing", None]
    assert dm["third x channel"].tolist() == ["att | c", "mid | w", None, "def | w"]
    assert dm["line height tertile"].tolist() == [LINE_LABELS[0], LINE_LABELS[0], LINE_LABELS[1], LINE_LABELS[2]]
    # 3. simulated: planted exposure effect in cell a2 (+0.10), shots depend on exposure only
    rng = np.random.default_rng(1)
    k = 20 * 2 * 300
    sim = pd.DataFrame({"match_id": np.repeat(np.arange(20), 600),
                        "def_team": np.repeat(np.arange(20), 600) * 2 + np.tile(np.repeat([0, 1], 300), 20)})
    cell = rng.choice(["a1", "a2", "a3"], k)
    sim["expo"] = (rng.random(k) < np.where(cell == "a2", 0.18, 0.08)).astype(int)
    sim["shot"] = (rng.random(k) < 0.05 + 0.2 * sim["expo"]).astype(int)
    sim["expo_exp"] = 0.08
    dims = {"A": pd.Series(cell), "noise": pd.Series(rng.choice(["n1", "n2", "n3", "n4"], k))}
    t = cell_table(sim, dims, boot=1000, seed=3).set_index(["dimension", "cell"])
    a2 = t.loc[("A", "a2")]
    assert a2["expo_diff_lo"] > 0 and a2["expo_excess_lo"] > 0 and a2["shot_diff"] > 0, a2.to_dict()
    assert abs(a2["expo_excess"] - 0.10) < 0.02, a2["expo_excess"]
    assert abs(a2["expo_ratio"] - 0.18 / 0.08) < 0.35 and a2["expo_ratio_lo"] > 1.0, (a2["expo_ratio"], a2["expo_ratio_lo"])
    assert not t.loc[("A", "a1"), "expo_excess_excl0"] or not t.loc[("A", "a3"), "expo_excess_excl0"]
    assert not t.loc["noise"]["expo_diff_excl0"].any(), "null cells should not be flagged in this seeded run"
    assert (~t["small"]).all()
    print("selftest ok (hand-computed cells, helpers, simulated planted effect; no real data)")


# ---------------------------------------------------------------- real data
def fmt(v, lo, hi):
    return "" if not np.isfinite(v) else (f"{v:+.3f}" if not np.isfinite(lo) else f"{v:+.3f} ({lo:+.3f},{hi:+.3f})")


def run(a):
    from sklearn.metrics import roc_auc_score
    from defvuln.data import fetch
    s = importlib.util.spec_from_file_location("rob05", ROOT / "scripts" / "05_robustness.py")
    r5 = importlib.util.module_from_spec(s)
    s.loader.exec_module(r5)
    g4 = r5.g4
    index = json.load(open(fetch("matches.json")))
    meta = {m["id"]: (m["home_team"]["id"], m["away_team"]["id"]) for m in index}
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    n0 = len(pp)
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique, "possession keys not unique even with match_id"
    print(f"{len(index)} matches, {n0} possessions; sample pids {pp['pid'].head(3).tolist()}")
    pp["def_team"] = defending_team(pp["team_id"].astype("int64"), pp["match_id"].astype("int64"), meta)
    tg = pp[["match_id", "def_team"]].drop_duplicates().shape[0]
    print(f"team-games (match x defending team): {tg}")
    assert tg == 2 * len(index), "expected two defending team-games per match"

    # score columns: is team_score the possessing team's? final scores must agree across the two teams' rows
    ts = pd.to_numeric(pp["team_score"], errors="coerce")
    os_ = pd.to_numeric(pp["opponent_team_score"], errors="coerce")
    fin_own = pp.assign(v=ts).groupby(["match_id", "team_id"])["v"].max()
    fin_opp = pp.assign(v=os_).groupby(["match_id", "def_team"])["v"].max()   # defender's own score as seen in attacker rows
    own_by_def = fin_own.rename_axis(["match_id", "def_team"])
    j = pd.concat([own_by_def, fin_opp], axis=1, keys=["own", "seen"]).dropna()
    agree = float((j["own"] == j["seen"]).mean())
    print(f"score-direction check: defender's final score from its own rows == from opponent rows in {agree:.1%} of {len(j)} team-games")
    assert agree >= 0.8, "team_score / opponent_team_score do not look like possessing-team / defender: fix the state definition"

    # exposure, outcome, location-only expectation
    cnt_raw = pp[EXPO_COL]
    print(f"{EXPO_COL}: missing {cnt_raw.isna().mean():.2%}")
    assert cnt_raw.isna().mean() < 0.01, "exposure column mostly missing: wrong event rows?"
    cnt = g4.as_num(cnt_raw).fillna(0)
    expo = (cnt >= 1).astype(int).to_numpy()
    shot = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy()
    groups = pp["match_id"].to_numpy()
    print(f"exposure >=1 in {expo.mean():.1%} of possessions (journal ~8%); shot rate {shot.mean():.3f}")
    byc = pd.Series(shot).groupby(np.minimum(cnt.to_numpy(), 4)).agg(["size", "mean"]).round(3)
    print("shot rate by exposure count (4 = 4+):\n", byc.to_string())
    warn = [c for c, ref in REPRO.items() if c in byc.index and abs(byc.loc[c, "mean"] - ref) > 0.03]
    if warn or abs(expo.mean() - 0.08) > 0.03:
        print(f"WARNING: does not reproduce journal section 4 (counts {warn}, exposure prevalence {expo.mean():.3f}); "
              "do not interpret the table until explained.")
    X, _ = r5.build(pp)
    loc = [c for c in r5.LOC if c in X.columns]
    assert loc, "no location features available"
    p = g4.oof_probs(X[loc], expo, groups, 5)
    print(f"location-only expectation of exposure ({loc}): out-of-fold AUC {roc_auc_score(expo, p):.3f}")

    dims = add_dims(pp)
    for name, s_ in dims.items():
        print(f"\n[{name}] missing {s_.isna().mean():.1%}; cells: {s_.value_counts().to_dict()}")
    df = pd.DataFrame({"match_id": groups, "def_team": pp["def_team"].to_numpy(), "expo": expo, "shot": shot,
                       "expo_exp": p})
    t = cell_table(df, dims, boot=a.boot, seed=a.seed)
    assert (t.groupby("dimension")["n"].sum() <= n0).all(), "a dimension has more possessions than exist"
    assert t["n"].sum() > 0 and np.isfinite(t["expo_rate"]).all()
    OUT.parent.mkdir(exist_ok=True)
    t.to_csv(OUT, index=False)

    pd.set_option("display.width", 250)
    for dim, g in t.groupby("dimension", sort=False):
        v = pd.DataFrame({"cell": g["cell"], "n": g["n"], "matches": g["matches"], "team_games": g["team_games"],
                          "expo_rate": g["expo_rate"].round(3),
                          "expo_diff vs league": [fmt(*r) for r in zip(g["expo_diff"], g["expo_diff_lo"], g["expo_diff_hi"])],
                          "expo_excess vs location": [fmt(*r) for r in zip(g["expo_excess"], g["expo_excess_lo"], g["expo_excess_hi"])],
                          "obs/exp": [("" if not np.isfinite(r[0]) else f"{r[0]:.2f} ({r[1]:.2f},{r[2]:.2f})") for r in
                                      zip(g["expo_ratio"], g["expo_ratio_lo"], g["expo_ratio_hi"])],
                          "shot_rate": g["shot_rate"].round(3),
                          "shot_diff vs league": [fmt(*r) for r in zip(g["shot_diff"], g["shot_diff_lo"], g["shot_diff_hi"])],
                          "small": g["small"].map({True: "SMALL", False: ""})})
        print(f"\n== {dim} (league exposure {g['league_expo'].iloc[0]:.3f}, shot {g['league_shot'].iloc[0]:.3f}) ==\n",
              v.to_string(index=False))
    ok = t[~t["small"]]
    adj = ok[ok["expo_excess"].notna()]
    print(f"\n{len(t)} cells, {len(ok)} not small ({len(adj)} with a location-adjusted estimate; location dimensions have none). "
          "Cells whose 95% CI excludes 0 (expected by chance if nothing were going on, roughly 5%; cells overlap, so rough):\n"
          f"  exposure vs league: {int(ok['expo_diff_excl0'].sum())} of {len(ok)} (about {0.05 * len(ok):.1f})\n"
          f"  exposure excess vs location: {int(adj['expo_excess_excl0'].sum())} of {len(adj)} (about {0.05 * len(adj):.1f})\n"
          f"  shots vs league: {int(ok['shot_diff_excl0'].sum())} of {len(ok)} (about {0.05 * len(ok):.1f})\n"
          "Treat these as leads for film, not findings.")
    print(f"written: {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
