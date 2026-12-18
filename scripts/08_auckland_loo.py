"""Leave-one-game-out persistence test for ONE team (default Auckland, 7 games). Demonstration, n = 1 team.

    python scripts/08_auckland_loo.py --selftest        # core stats on simulated data only
    python scripts/08_auckland_loo.py                   # real data
    python scripts/08_auckland_loo.py --team Auckland --perm 5000

Question: does the mean context-adjusted residual from a team's OTHER games predict its held-out game
better than the league average of other teams' team-games?
Two residual versions:
  standard : out-of-fold by match (as 05/07). Other matches of the team may sit in the training folds.
  strict   : context model fitted WITHOUT any match of the team, then applied to that team's matches.
Targets: exposure (n_passing_options_dangerous_not_difficult, a SkillCorner model output) and shots (lead_to_shot).
Secondary: exposure residual minus the opponent's typical exposure created in its games NOT against this team
(crude opponent adjustment; opponents have only 2-4 other games, so it is noisy).
Context excludes phase types (as in 06). No team id is a feature.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def loo_eval(a, col, base, n_games_label=""):
    """a: the team's team-games (columns col, n). base: league reference value. Returns dict of metrics."""
    a = a.reset_index(drop=True)
    pred = np.array([np.average(a.drop(i)[col], weights=a.drop(i)["n"]) for i in range(len(a))])
    act = a[col].to_numpy()
    mae_loo, mae_base = np.abs(act - pred).mean(), np.abs(act - base).mean()
    ok = np.sign(pred - base) == np.sign(act - base)
    r = np.corrcoef(pred, act)[0, 1] if len(a) >= 3 and pred.std() > 0 and act.std() > 0 else np.nan
    return {"n_games": len(a), "mae_loo": mae_loo, "mae_base": mae_base, "skill": 1 - mae_loo / mae_base,
            "corr": r, "sign_agree": ok.mean(), "pred": pred}


def perm_p(obs_mean, pool, k, n_perm, seed=0):
    """Share of random k-draws (with replacement) of OTHER teams' team-games whose mean is at least as far from the pool mean."""
    rng = np.random.default_rng(seed)
    pm = pool.mean()
    # with replacement: without it the draws are too tight (finite pool of ~33) and p-values come out too lenient
    sims = np.array([pool[rng.choice(len(pool), k, replace=True)].mean() for _ in range(n_perm)])
    return float((np.abs(sims - pm) >= abs(obs_mean - pm)).mean()), float(sims.std())


def selftest():
    rng = np.random.default_rng(0)
    for tsd in (0.0, 0.5, 1.0):
        sk, ps = [], []
        for _ in range(300):
            noise = 1.0
            eff = rng.normal(0, tsd)
            a = pd.DataFrame({"x": eff + rng.normal(0, noise, 7), "n": 400})
            pool = rng.normal(0, np.sqrt(noise**2 + tsd**2), 33)
            m = loo_eval(a, "x", pool.mean())
            sk.append(m["skill"]); ps.append(perm_p(a["x"].mean(), pool, 7, 300)[0])
        print(f"team-effect sd {tsd}: mean LOO skill {np.mean(sk):+.3f}, share skill>0 {np.mean(np.array(sk) > 0):.2f}, "
              f"share perm p<0.05 {np.mean(np.array(ps) < 0.05):.2f}")


def run(args):
    from defvuln.data import fetch
    s = importlib.util.spec_from_file_location("rob05", ROOT / "scripts" / "05_robustness.py")
    r5 = importlib.util.module_from_spec(s); s.loader.exec_module(r5)
    g4 = r5.g4
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    index = json.load(open(fetch("matches.json")))
    name = {m[s_]["id"]: (m[s_].get("short_name") or str(m[s_]["id"])) for m in index for s_ in ("home_team", "away_team")}
    hits = [i for i, nm in name.items() if args.team.lower() in nm.lower()]
    assert len(hits) == 1, f"team '{args.team}' matched {[name[i] for i in hits]}; use a unique name"
    T = hits[0]
    home = {m["id"]: m["home_team"]["id"] for m in index}
    away = {m["id"]: m["away_team"]["id"] for m in index}
    date = {m["id"]: m["date_time"] for m in index}
    t_matches = [m for m in home if T in (home[m], away[m])]
    print(f"{args.team}: team id {T}, {len(t_matches)} matches, ids {t_matches}")
    assert len(t_matches) >= 3, "too few games for a leave-one-out test"

    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False)
                    for m in index], ignore_index=True)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True)
    y, groups = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy(), pp["match_id"].to_numpy()
    X, _ = r5.build(pp)
    X = X[[c for c in X.columns if c not in r5.PHASE]].reset_index(drop=True)
    expo = g4.as_num(pp["n_passing_options_dangerous_not_difficult"]).fillna(0).to_numpy()
    in_t = np.isin(groups, t_matches)
    print(f"possessions {len(pp)}; in {args.team} matches {in_t.sum()}")

    res = {"std": (expo - r5.oof_poisson(X, expo, groups), y - g4.oof_probs(X, y, groups, 5))}
    Xt = X.loc[~in_t].reset_index(drop=True)
    Xt = Xt.loc[:, Xt.notna().any()]
    mr = HistGradientBoostingRegressor(loss="poisson", max_depth=3, learning_rate=0.05, max_iter=200, random_state=0).fit(Xt, expo[~in_t])
    mc = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0).fit(Xt, y[~in_t])
    r_e, r_s = res["std"][0].copy(), res["std"][1].copy()
    r_e[in_t] = expo[in_t] - mr.predict(X.loc[in_t, Xt.columns])
    r_s[in_t] = y[in_t] - mc.predict_proba(X.loc[in_t, Xt.columns])[:, 1]
    res["strict"] = (r_e, r_s)

    att = pp["team_id"].to_numpy()
    assert set(groups) <= set(home), "possession match_ids missing from matches.json"
    deft = np.array([away[m] if t == home[m] else home[m] for m, t in zip(groups, att)])
    assert (deft != att).all()
    tg = {}
    for ver, (re_, rs_) in res.items():
        d = pd.DataFrame({"match_id": groups, "def_team": deft, "att_team": att, "r_expo": re_, "r_shot": rs_})
        g = d.groupby(["match_id", "def_team", "att_team"], as_index=False).agg(
            r_expo=("r_expo", "mean"), r_shot=("r_shot", "mean"), n=("r_expo", "size"))
        assert len(g) == 2 * len(index), f"{ver}: expected {2*len(index)} team-games, got {len(g)}"
        g["date"] = g["match_id"].map(date)
        tg[ver] = g
    a_std = tg["std"][tg["std"]["def_team"] == T].sort_values("date").reset_index(drop=True)
    a_str = tg["strict"][tg["strict"]["def_team"] == T].sort_values("date").reset_index(drop=True)
    assert len(a_std) == len(t_matches) and (a_std["match_id"] == a_str["match_id"]).all()
    print(f"\nLeak check: corr(std, strict) of {args.team} team-game residuals: "
          f"expo {a_std['r_expo'].corr(a_str['r_expo']):.2f}, shot {a_std['r_shot'].corr(a_str['r_shot']):.2f}; "
          f"max abs diff expo {np.abs(a_std['r_expo']-a_str['r_expo']).max():.4f}, shot {np.abs(a_std['r_shot']-a_str['r_shot']).max():.4f}")

    for ver in ("std", "strict"):
        g = tg[ver]
        a = g[g["def_team"] == T].sort_values("date").reset_index(drop=True)
        pool_df = g[g["def_team"] != T]
        # opponent adjustment: opponent's mean exposure created in its games NOT against T
        oa = g[(g["def_team"] != T) & (g["att_team"] != T)].groupby("att_team").apply(
            lambda z: np.average(z["r_expo"], weights=z["n"]), include_groups=False)
        a["opp"] = a["att_team"].map(name)
        a["opp_att_expo"] = a["att_team"].map(oa)
        a["r_expo_adj"] = a["r_expo"] - a["opp_att_expo"]
        print(f"\n=== version: {ver} ===")
        print(a[["date", "opp", "n", "r_expo", "r_shot", "opp_att_expo", "r_expo_adj"]].round(4).to_string(index=False))
        for col in ("r_expo", "r_shot", "r_expo_adj"):
            use = a.dropna(subset=[col])
            if len(use) < 3:
                print(f"{col}: <3 usable games, skipped"); continue
            base = 0.0 if col == "r_expo_adj" else float(np.average(pool_df[col], weights=pool_df["n"]))
            m = loo_eval(use, col, base)
            line = (f"{col}: games {m['n_games']}, mean {use[col].mean():+.4f} (SD of games {use[col].std():.4f}), "
                    f"league ref {base:+.4f} | LOO MAE {m['mae_loo']:.4f} vs ref MAE {m['mae_base']:.4f} -> skill {m['skill']:+.2f}; "
                    f"corr(pred, actual) {m['corr']:.2f}; sign agreement {m['sign_agree']:.2f}")
            if col != "r_expo_adj":
                p, sd = perm_p(use[col].mean(), pool_df[col].to_numpy(), len(use), args.perm)
                line += f" | perm p {p:.3f} (SD of random {len(use)}-game means {sd:.4f})"
            print(line)
    print("\nReading guide: skill > 0 means the other games' mean beats the league reference on the held-out game. "
          "n = 1 team, 7 games: a demonstration, not a general result. Rules of thumb, not thresholds.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="Auckland")
    ap.add_argument("--perm", type=int, default=5000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
