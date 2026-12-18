"""Does tracking quality leak into SkillCorner's exposure counts? Match level, n = number of matches.

    python scripts/10_detection_vs_exposure.py --selftest     # simulated only
    python scripts/10_detection_vs_exposure.py                # needs data_cache/tracking_audit.csv from 09

Per match: detection share (overall, 20-35 m, 35 m+ from the ball; all 22 players) vs mean exposure per possession
(n_passing_options_dangerous_not_difficult, n_passing_options), the context-adjusted exposure residual (out-of-fold
by match, as 05/07) and the shot rate / shot residual. Spearman rho with a permutation p-value (match labels shuffled).
n = 20: only large correlations are detectable (|rho| > about 0.45 for p < 0.05). Rules of thumb, not thresholds.
Exposure counts are SkillCorner model outputs computed from this same tracking.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def spearman_perm(a, b, n_perm=10000, seed=0):
    a, b = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    rho = np.corrcoef(a, b)[0, 1]
    rng = np.random.default_rng(seed)
    sims = np.array([np.corrcoef(a, rng.permutation(b))[0, 1] for _ in range(n_perm)])
    return float(rho), float((np.abs(sims) >= abs(rho)).mean())


def selftest():
    rng = np.random.default_rng(0)
    for true in (0.0, 0.8):
        d = rng.normal(size=20)
        e = true * d + np.sqrt(1 - true**2) * rng.normal(size=20)
        print(f"simulated true corr {true}: rho %.2f, perm p %.3f" % spearman_perm(d, e, 2000))


def run(a):
    from defvuln.data import fetch
    audit = pd.read_csv(ROOT / "data_cache" / "tracking_audit.csv")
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
    dnd = g4.as_num(pp["n_passing_options_dangerous_not_difficult"]).fillna(0).to_numpy()
    allo = g4.as_num(pp["n_passing_options"]).fillna(0).to_numpy()
    d = pd.DataFrame({"match_id": groups, "expo_dnd": dnd, "n_opts": allo, "shot": y,
                      "r_expo_dnd": dnd - r5.oof_poisson(X, dnd, groups),
                      "r_n_opts": allo - r5.oof_poisson(X, allo, groups),
                      "r_shot": y - g4.oof_probs(X, y, groups, 5)})
    mt = d.groupby("match_id").mean().reset_index().merge(audit, on="match_id", how="inner")
    assert len(mt) == len(index) == audit["match_id"].nunique(), f"match count mismatch: {len(mt)} vs {len(index)}"
    print(f"{len(mt)} matches; possessions per match {int(d.groupby('match_id').size().min())}-{int(d.groupby('match_id').size().max())}")
    rows = []
    for dc in ("detected", "det_20_35", "det_35_inf", "ball_cov"):
        for mc in ("expo_dnd", "r_expo_dnd", "n_opts", "r_n_opts", "shot", "r_shot"):
            rho, p = spearman_perm(mt[dc], mt[mc])
            rows.append({"detection": dc, "match_metric": mc, "rho": rho, "perm_p": p})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("\nSpread of match means (SD): " + ", ".join(f"{c} {mt[c].std():.4f}" for c in ("expo_dnd", "r_expo_dnd", "shot")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
