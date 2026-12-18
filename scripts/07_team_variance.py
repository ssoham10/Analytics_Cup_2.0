"""Team-level reliability: how much of a context-adjusted defensive tendency belongs to the DEFENDING team?

    python scripts/07_team_variance.py --selftest      # estimator check on simulated data (no data needed)
    python scripts/07_team_variance.py                 # real data, 20 matches
    python scripts/07_team_variance.py --boot 200

Unit: team-game (defending team x match), residual = mean over the opponent's possessions of
(observed - out-of-fold context expectation), as in 05. Context excludes phase types (as in 06).
Model (REML, hand-written, no statsmodels):  r = mu + defending_team + attacking_team + noise.
Reports variance shares, ICC_def = s2_def / (s2_def + s2_res) with the attacking-team effect removed,
and Spearman-Brown reliability of a k-game mean. CIs: bootstrap over MATCHES.
Targets: exposure residual (n_passing_options_dangerous_not_difficult, SkillCorner model output) and
shot residual (lead_to_shot, real outcome). Rules of thumb, not thresholds: reliability >= 0.5.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _reml_nll(logv, y, Zd, Za):
    sd, sa, se = np.exp(logv)
    V = sd * Zd @ Zd.T + sa * Za @ Za.T + se * np.eye(len(y))
    L = np.linalg.cholesky(V)
    Vi1 = np.linalg.solve(V, np.ones(len(y)))
    s11 = np.ones(len(y)) @ Vi1
    mu = (Vi1 @ y) / s11
    r = y - mu
    return 0.5 * (2 * np.log(np.diag(L)).sum() + np.log(s11) + r @ np.linalg.solve(V, r))


def fit_vc(y, def_ids, att_ids):
    """REML variances (def, att, resid). Starts from several points; floors at 1e-8 (boundary = 0)."""
    y = np.asarray(y, float)
    ud, ua = np.unique(def_ids), np.unique(att_ids)
    Zd = (np.asarray(def_ids)[:, None] == ud[None, :]).astype(float)
    Za = (np.asarray(att_ids)[:, None] == ua[None, :]).astype(float)
    v0 = max(y.var(), 1e-8)
    best = None
    for f in ([.3, .1, .6], [.05, .05, .9], [.5, .3, .2]):
        o = minimize(_reml_nll, np.log(np.maximum(v0 * np.array(f), 1e-8)), args=(y, Zd, Za),
                     method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8, "maxiter": 2000})
        if best is None or o.fun < best.fun:
            best = o
    return np.maximum(np.exp(best.x), 1e-8 * 1.0001)


def summarise(v, ks=(1, 2, 3, 4, 6, 8)):
    sd, sa, se = v
    icc = sd / (sd + se)
    return {"var_def": sd, "var_att": sa, "var_res": se, "share_def": sd / v.sum(), "icc_def": icc,
            **{f"rel_k{k}": k * icc / (1 + (k - 1) * icc) for k in ks}}


def boot_ci(df, ycol, boot, seed=0):
    rng, ms = np.random.default_rng(seed), df["match_id"].unique()
    by = {m: df[df["match_id"] == m] for m in ms}
    rows, fail = [], 0
    for _ in range(boot):
        d = pd.concat([by[m] for m in rng.choice(ms, len(ms), replace=True)])
        if d["def_team"].nunique() < 4:
            fail += 1; continue
        try:
            rows.append(summarise(fit_vc(d[ycol], d["def_team"], d["att_team"])))
        except Exception:
            fail += 1
    return pd.DataFrame(rows), fail


def selftest():
    rng = np.random.default_rng(1)
    truth = np.array([0.3, 0.2, 1.0])
    for n_match, label in ((20, "20 matches (our size)"), (200, "200 matches (check bias)")):
        est = []
        for _ in range(60 if n_match == 20 else 20):
            T = 13; sd_t, sa_t = rng.normal(0, truth[0]**.5, T), rng.normal(0, truth[1]**.5, T)
            rows = []
            for m in range(n_match):
                a, b = rng.choice(T, 2, replace=False)
                for dft, att in ((a, b), (b, a)):
                    rows.append((m, dft, att, sd_t[dft] + sa_t[att] + rng.normal(0, truth[2]**.5)))
            d = pd.DataFrame(rows, columns=["m", "d", "a", "y"])
            est.append(fit_vc(d["y"], d["d"], d["a"]))
        est = np.array(est)
        print(f"{label}: true {truth}  mean est {est.mean(0).round(2)}  5-95% of est var_def "
              f"{np.percentile(est[:, 0], [5, 95]).round(2)}")


def run(args):
    import importlib.util
    from defvuln.data import fetch
    s = importlib.util.spec_from_file_location("rob05", ROOT / "scripts" / "05_robustness.py")
    r5 = importlib.util.module_from_spec(s); s.loader.exec_module(r5)
    g4 = r5.g4
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True)
    y, groups = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy(), pp["match_id"].to_numpy()
    X, _ = r5.build(pp)
    X = X[[c for c in X.columns if c not in r5.PHASE]].reset_index(drop=True)
    expo = g4.as_num(pp["n_passing_options_dangerous_not_difficult"]).fillna(0).to_numpy()
    d = pd.DataFrame({"match_id": groups, "att_team": pp["team_id"].to_numpy(),
                      "r_expo": expo - r5.oof_poisson(X, expo, groups),
                      "r_shot": y - g4.oof_probs(X, y, groups, 5)})
    home = {m["id"]: m["home_team"]["id"] for m in index}
    away = {m["id"]: m["away_team"]["id"] for m in index}
    assert set(d["match_id"]) <= set(home), "possession match_ids not in matches.json"
    d["def_team"] = [away[m] if t == home[m] else home[m] for m, t in zip(d["match_id"], d["att_team"])]
    assert (d["def_team"] != d["att_team"]).all(), "defending team equals attacking team"
    g = d.groupby(["match_id", "def_team", "att_team"], as_index=False).agg(
        r_expo=("r_expo", "mean"), r_shot=("r_shot", "mean"), n=("r_expo", "size"))
    assert len(g) == 2 * len(index), f"expected {2*len(index)} team-games, got {len(g)}"
    print(f"{len(g)} team-games, {g['def_team'].nunique()} defending teams, possessions/team-game "
          f"{g['n'].min()}-{g['n'].max()}")
    for col in ("r_expo", "r_shot"):
        pt = summarise(fit_vc(g[col], g["def_team"], g["att_team"]))
        bt, fail = boot_ci(g, col, args.boot)
        print(f"\n{col}: bootstrap fits ok {len(bt)}, failed {fail}")
        out = pd.DataFrame({"point": pd.Series(pt), "lo": bt.quantile(.025), "median": bt.median(),
                            "hi": bt.quantile(.975)})
        print(out.round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
