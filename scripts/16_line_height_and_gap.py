"""Line height and gap, properly: definitions, phase-specific effects, gap overlap. Builds on scripts 13 to 15.

    python scripts/16_line_height_and_gap.py --selftest       # mechanics on simulated data only
    python scripts/16_line_height_and_gap.py                  # real data; writes results/line_gap_*.csv|txt
    python scripts/16_line_height_and_gap.py --boot 200

What script 15 showed: the pooled line-height tertile has no single effect on exposure (within a phase the T3-vs-T1
exposure rates go in OPPOSITE directions: chaotic 11% -> 0.5%, low block 18% -> 64% on 44 rows), and its additive AME
(+23.8 pp) halves on overlap rows. So:

 1. DEFINITIONS. Tests which identity links delta_to_last_defensive_line_start, last_defensive_line_x_start,
    last_defensive_line_height_start and x_start (per attacking side, so an orientation problem would show). The verdicts
    are printed and written to results/line_gap_definitions.txt; they are properties of THESE 20 matches, inferred from
    the numbers, not documentation.
 2. PHASE-SPECIFIC LINE HEIGHT. Out-of-fold (by match) comparison of: no line term (E), pooled tertile (A, as in 14),
    continuous height (B), continuous height x phase (C), plus a richer-location version of A and C (more knots, |y|,
    x x channel) as a sensitivity check on the location confounding seen in 14 (AUC 0.789 vs 0.810). Paired
    bootstrap over matches for log-loss and AUC differences (negative log-loss difference = second model better).
    Then separate within-phase logistic fits (location + channel + state + pressure + height) and the effect of moving
    line height from that phase's 25th to its 75th percentile, in pp, with bootstrap over matches; phases with fewer than
    300 rows or fewer than 30 events (or non-events) are listed and skipped. Linear in height within a phase.
 3. GAP OVERLAP. The overlap/propensity diagnostic of script 15 for the gap variants (line->gap, line+gap), with a flag for
    extreme propensities (< 1e-4 or > 1 - 1e-4) and near-deterministic ones (< 0.01 or > 0.99) next to convergence.
Estimand as in 14: conditional association with exposure >= 1 (a SkillCorner model output from the same tracking), not
causal. Failed bootstrap draws are logged to results/line_gap_failures.csv. Rules of thumb (0.1/0.9 overlap trim, 0.02 AUC)
are not thresholds. Nothing here is pre-specified; the number of reported contrasts is large, so some CIs exclude 0 by chance.
"""
import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


g15 = _load("ov15", "15_overlap_and_variants.py")
g14 = g15.g14                       # one shared module instance, so Fail/Model classes are identical everywhere
Model, Fail, sigmoid, sh = g14.Model, g14.Fail, g14.sigmoid, g14.sh
RES = ROOT / "results"
COLS = {"x": "x_start", "lx": "last_defensive_line_x_start", "h": "last_defensive_line_height_start",
        "dl": "delta_to_last_defensive_line_start", "side": "attacking_side"}
EXTREME, NEAR = 1e-4, 0.01
C_OOF, C_WITHIN = 10.0, 100.0


# ---------------------------------------------------------------- 1. definitions
def identity_report(x, lx, h, dl, side, tol=0.5):
    """Which identities link the line columns to x_start? Returns numbers and plain-language verdict lines."""
    d = pd.DataFrame({"x": pd.to_numeric(pd.Series(x).reset_index(drop=True), errors="coerce"),
                      "lx": pd.to_numeric(pd.Series(lx).reset_index(drop=True), errors="coerce"),
                      "h": pd.to_numeric(pd.Series(h).reset_index(drop=True), errors="coerce"),
                      "dl": pd.to_numeric(pd.Series(dl).reset_index(drop=True), errors="coerce"),
                      "side": pd.Series(side).reset_index(drop=True).astype(str)}).dropna()
    assert len(d) > 50, "too few complete rows for the definition check"
    cands = {"line_x - x_start": d["lx"] - d["x"], "x_start - line_x": d["x"] - d["lx"],
             "|line_x - x_start|": (d["lx"] - d["x"]).abs()}
    groups = [("all", d)] + [(s, g) for s, g in d.groupby("side")]
    out = {"n": len(d), "delta": {}, "height": {}}
    for s, g in groups:
        res = {k: float(((g["dl"] - v.loc[g.index]).abs() < tol).mean()) for k, v in cands.items()}
        best = max(res, key=res.get)
        out["delta"][s] = (best, res[best], float((g["dl"] - cands[best].loc[g.index]).abs().median()))
        slope, icpt = np.polyfit(g["lx"], g["h"], 1)
        out["height"][s] = (float(slope), float(icpt), float(np.corrcoef(g["lx"], g["h"])[0, 1] ** 2))
    sides = [s for s, _ in groups if s != "all"]
    out["delta_side_dependent"] = len({out["delta"][s][0] for s in sides}) > 1
    out["height_side_dependent"] = len({np.sign(out["height"][s][0]) for s in sides}) > 1
    t = [f"rows with all four columns and x_start: {len(d)}"]
    for s, (name, share, med) in out["delta"].items():
        t.append(f"delta_to_last_defensive_line_start [{s}]: closest identity '{name}' (within {tol} m in {share:.1%} of rows, "
                 f"median abs residual {med:.3f} m)")
    for s, (sl, ic, r2) in out["height"].items():
        t.append(f"last_defensive_line_height_start [{s}] = {sl:+.3f} * last_defensive_line_x_start {ic:+.2f} (R2 {r2:.4f})")
    t.append("VERDICT delta: " + ("SIDE-DEPENDENT (coordinates differ by attacking side; do not pool)" if out["delta_side_dependent"]
                                 else f"same identity for every attacking side: {out['delta']['all'][0]}"))
    t.append("VERDICT height: " + ("slope sign differs by attacking side (line_x is probably in pitch, not attacker, coordinates)"
                                   if out["height_side_dependent"] else "slope sign is the same for every attacking side"))
    out["text"] = t
    return out


# ---------------------------------------------------------------- 2. phase-specific line height
def build_X(d, spec, spl, zstats, line="none", interact=False, rich=False):
    """Design matrix for an OOF model. line: 'none' | 'tertile' | 'cont'. Everything but the line term is shared."""
    mu, sd = zstats
    z = (d["lh"].to_numpy(float) - mu) / sd
    parts = [spl.transform(d[["x_oriented"]]), d[["penalty"]].to_numpy(float)]
    dm = {}
    for f in ("channel", "state", "pressure", "phase"):
        lv = spec[f]["levels"]
        dm[f] = np.eye(len(lv))[pd.Categorical(d[f], categories=lv).codes][:, 1:]
        parts.append(dm[f])
    if rich:
        ay = d["abs_y"].to_numpy(float)
        ay = (ay - ay.mean()) / ay.std()
        xz = (d["x_oriented"].to_numpy(float) - d["x_oriented"].mean()) / d["x_oriented"].std()
        parts += [ay[:, None], (ay ** 2)[:, None], xz[:, None] * dm["channel"]]
    if line == "tertile":
        lv = spec["line"]["levels"]
        parts.append(np.eye(len(lv))[pd.Categorical(d["line"], categories=lv).codes][:, 1:])
    elif line == "cont":
        parts += [z[:, None], (z ** 2)[:, None]]
        if interact:
            parts.append(z[:, None] * dm["phase"])
    else:
        assert not interact
    return np.hstack(parts)


def oof_probs(X, y, groups, c=C_OOF, folds=5):
    p, bad = np.zeros(len(y)), 0
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = LogisticRegression(C=c, max_iter=3000, tol=1e-6).fit(X[tr], y[tr])
        bad += any(issubclass(x.category, ConvergenceWarning) for x in w)
        p[te] = m.predict_proba(X[te])[:, 1]
    return p, bad


def boot_diff(pa, pb, y, groups, boot, seed):
    """Paired bootstrap over matches of (b - a): log-loss (negative = b better) and AUC."""
    ms = np.unique(groups)
    idx = {m: np.where(groups == m)[0] for m in ms}
    rng = np.random.default_rng(seed)
    dl, da, skipped = [], [], 0
    for _ in range(boot):
        i = np.concatenate([idx[m] for m in rng.choice(ms, len(ms), replace=True)])
        if y[i].min() == y[i].max():
            skipped += 1
            continue
        dl.append(log_loss(y[i], pb[i]) - log_loss(y[i], pa[i]))
        da.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
    return {"dLL": log_loss(y, pb) - log_loss(y, pa), "dLL_lo": np.percentile(dl, 2.5), "dLL_hi": np.percentile(dl, 97.5),
            "dAUC": roc_auc_score(y, pb) - roc_auc_score(y, pa), "dAUC_lo": np.percentile(da, 2.5),
            "dAUC_hi": np.percentile(da, 97.5), "skipped_draws": skipped}


def compare_models(d, spec, boot, seed):
    y, groups = d["y"].to_numpy(int), d["match_id"].to_numpy()
    zstats = (float(d["lh"].mean()), float(d["lh"].std()))
    spl = SplineTransformer(n_knots=6, degree=3, knots="quantile", include_bias=False, extrapolation="constant").fit(d[["x_oriented"]])
    spl_r = SplineTransformer(n_knots=10, degree=3, knots="quantile", include_bias=False, extrapolation="constant").fit(d[["x_oriented"]])
    defs = {"E none": dict(line="none"), "A tertile": dict(line="tertile"), "B continuous": dict(line="cont"),
            "C continuous x phase": dict(line="cont", interact=True),
            "A tertile, rich location": dict(line="tertile", rich=True),
            "C continuous x phase, rich location": dict(line="cont", interact=True, rich=True)}
    P, nbad = {}, {}
    for k, kw in defs.items():
        X = build_X(d, spec, spl_r if kw.get("rich") else spl, zstats, **kw)
        P[k], nbad[k] = oof_probs(X, y, groups)
    rows = [{"model": k, "AUC": roc_auc_score(y, p), "logloss": log_loss(y, p), "unconverged_folds": nbad[k]} for k, p in P.items()]
    pairs = [("A tertile", "E none"), ("B continuous", "A tertile"), ("C continuous x phase", "A tertile"),
             ("C continuous x phase", "B continuous"), ("A tertile, rich location", "A tertile"),
             ("C continuous x phase, rich location", "C continuous x phase")]
    cmp_rows = []
    for new, base in pairs:
        r = boot_diff(P[base], P[new], y, groups, boot, seed)
        cmp_rows.append({"comparison": f"{new}  vs  {base}", **r})
    return pd.DataFrame(rows), pd.DataFrame(cmp_rows), zstats


def within_phase(d, spec, zstats, boot, seed, matches, c=C_WITHIN, min_n=300, min_ev=30):
    """Separate logistic fit per phase; effect of line height from the phase's own 25th to 75th percentile, in pp."""
    mu, sd = zstats
    z = (d["lh"].to_numpy(float) - mu) / sd
    y, mid = d["y"].to_numpy(int), d["match_id"].to_numpy()
    blocks, skipped = {}, []
    for p in spec["phase"]["levels"]:
        m = (d["phase"] == p).to_numpy()
        n, ev = int(m.sum()), int(y[m].sum())
        if n < min_n or ev < min_ev or n - ev < min_ev:
            skipped.append((p, n, ev))
            continue
        sub = d[m]
        spl = SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False, extrapolation="constant").fit(sub[["x_oriented"]])
        cols = [spl.transform(sub[["x_oriented"]]), sub[["penalty"]].to_numpy(float)]
        for f in ("channel", "state", "pressure"):
            lv = spec[f]["levels"]
            cols.append(np.eye(len(lv))[pd.Categorical(sub[f], categories=lv).codes][:, 1:])
        zp = z[m]
        blocks[p] = {"X": np.column_stack(cols + [zp]), "z": zp, "y": y[m], "n": n, "ev": ev,
                     "q": np.percentile(zp, [25, 75]), "idx": {mm: np.where(mid[m] == mm)[0] for mm in np.unique(mid[m])}}

    def fit(b, idx):
        yy = b["y"][idx]
        if yy.sum() < 10 or (len(yy) - yy.sum()) < 10:
            raise Fail("too few events", f"{int(yy.sum())} events of {len(yy)}")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = LogisticRegression(C=c, max_iter=3000, tol=1e-8).fit(b["X"][idx], yy)
        if any(issubclass(x.category, ConvergenceWarning) for x in w):
            raise Fail("nonconvergence", "")
        coef = m.coef_[0]
        if not np.isfinite(coef).all():
            raise Fail("nonfinite", "")
        eta, bz, zi = b["X"][idx] @ coef + m.intercept_[0], coef[-1], b["z"][idx]
        q25, q75 = b["q"]
        return float((sigmoid(eta + bz * (q75 - zi)) - sigmoid(eta + bz * (q25 - zi))).mean() * 100), float(np.exp(bz))

    pt = {p: fit(b, np.arange(len(b["y"]))) for p, b in blocks.items()}
    rng = np.random.default_rng(seed)
    ok, fails = {p: [] for p in blocks}, []
    for k in range(boot):
        pick = rng.choice(matches, len(matches), replace=True)
        for p, b in blocks.items():
            idx = np.concatenate([b["idx"].get(mm, np.array([], int)) for mm in pick])
            try:
                ok[p].append(fit(b, idx))
            except Fail as e:
                fails.append({"draw": k, "model": f"within {p}", "reason": e.reason, "detail": e.detail})
    rows = []
    for p, b in blocks.items():
        a = np.array(ok[p]) if ok[p] else np.empty((0, 2))
        ci = [np.percentile(a[:, j], [2.5, 97.5]) if len(a) > 20 else (np.nan, np.nan) for j in (0, 1)]
        rows.append({"phase": p, "n": b["n"], "events": b["ev"], "height_q25": b["q"][0] * sd + mu, "height_q75": b["q"][1] * sd + mu,
                     "ame_pp_q25_to_q75": pt[p][0], "ame_lo": ci[0][0], "ame_hi": ci[0][1],
                     "or_per_sd": pt[p][1], "or_lo": ci[1][0], "or_hi": ci[1][1], "boot_ok": len(a), "boot_requested": boot})
    return pd.DataFrame(rows), skipped, pd.DataFrame(fails, columns=["draw", "model", "reason", "detail"])


# ---------------------------------------------------------------- 3. gap overlap
def propensity_extremes(masks):
    """Share of pair rows with extreme / near-deterministic propensities, per (factor, level)."""
    rows = []
    for (f, l), mk in masks.items():
        e = mk["e"][mk["pair"]]
        rows.append({"factor": f, "level": l, "extreme": float(((e < EXTREME) | (e > 1 - EXTREME)).mean()),
                     "near_deterministic": float(((e < NEAR) | (e > 1 - NEAR)).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- selftest (simulated only)
def selftest():
    rng = np.random.default_rng(21)
    # 1. definitions: oriented coordinates vs line_x in absolute pitch coordinates (flips by side)
    n = 3000
    side = rng.choice(["left_to_right", "right_to_left"], n)
    s = np.where(side == "left_to_right", 1.0, -1.0)
    x = rng.uniform(-45, 30, n)
    g = rng.uniform(2, 40, n)
    lx = x + g                                  # oriented: line ahead of the carrier by g
    r1 = identity_report(x, lx, 52.5 - lx, g, side)
    assert r1["delta"]["all"][0] == "line_x - x_start" and r1["delta"]["all"][1] > 0.99, r1["delta"]
    assert not r1["delta_side_dependent"] and not r1["height_side_dependent"]
    assert abs(r1["height"]["all"][0] + 1) < 1e-6 and abs(r1["height"]["all"][1] - 52.5) < 1e-6
    r2 = identity_report(x, lx * s, 52.5 - lx, g, side)        # line_x stored in absolute coordinates
    assert r2["delta_side_dependent"] and r2["height_side_dependent"], r2["text"]
    # 2. phase-specific line height: opposite within-phase slopes, strongly collinear with phase
    M, per = 12, 1400
    N = M * per
    d = pd.DataFrame({"match_id": np.repeat(np.arange(M), per)})
    d["phase"] = rng.choice(["M", "P1", "P2", "P3"], N, p=[.4, .25, .25, .1]).astype(object)
    shift = d["phase"].map({"M": 0.0, "P1": -1.2, "P2": 1.2, "P3": 0.3}).to_numpy()
    d["lh"] = 40 + 6 * (shift + rng.normal(0, 0.8, N))
    d["state"] = rng.choice(["level", "trail"], N, p=[.6, .4]).astype(object)
    d["pressure"] = rng.choice(["p0", "p1"], N, p=[.6, .4]).astype(object)
    d["channel"] = rng.choice(["c0", "c1"], N).astype(object)
    d["x_oriented"] = rng.uniform(-50, 50, N)
    d["abs_y"] = rng.uniform(0, 34, N)
    d["penalty"] = 0.0
    mu, sd = d["lh"].mean(), d["lh"].std()
    zt = ((d["lh"] - mu) / sd).to_numpy()
    slope = d["phase"].map({"M": 0.0, "P1": 0.9, "P2": -0.9, "P3": 0.0}).to_numpy()
    eta = (-2.4 + 0.012 * d["x_oriented"].to_numpy() + d["phase"].map({"M": 0, "P1": .6, "P2": .6, "P3": .3}).to_numpy()
           + d["state"].map({"level": 0, "trail": .4}).to_numpy() + d["pressure"].map({"p0": 0, "p1": .5}).to_numpy() + slope * zt)
    d["y"] = (rng.random(N) < sigmoid(eta)).astype(int)
    d["line"] = pd.qcut(d["lh"].rank(method="first"), 3, labels=["T1", "T2", "T3"]).astype(object)
    main = Model(d, "main", False, 1e4)
    models, cmp, zstats = compare_models(main.d, main.spec, boot=60, seed=3)
    c = cmp.set_index("comparison")
    ca = c.loc["C continuous x phase  vs  A tertile"]
    assert ca["dLL_hi"] < 0 and ca["dAUC_lo"] > 0, ca.to_dict()           # interaction clearly beats the pooled tertile
    assert (models["unconverged_folds"] == 0).all()
    tab, skipped, fails = within_phase(main.d, main.spec, zstats, boot=40, seed=4, matches=np.arange(M))
    tab = tab.set_index("phase")
    z_all = (main.d["lh"].to_numpy(float) - zstats[0]) / zstats[1]
    assert main.d.index.equals(d.index), "selftest assumes no rows were pruned"
    truth_eta = eta[main.d.index.to_numpy()]
    for p, sl in (("P1", 0.9), ("P2", -0.9), ("M", 0.0)):
        m = (main.d["phase"] == p).to_numpy()
        q25, q75 = np.percentile(z_all[m], [25, 75])
        e, zi = truth_eta[m], z_all[m]
        want = float((sigmoid(e + sl * (q75 - zi)) - sigmoid(e + sl * (q25 - zi))).mean() * 100)
        got = tab.loc[p, "ame_pp_q25_to_q75"]
        assert abs(got - want) < 2.0, (p, got, want)
    assert tab.loc["P1", "ame_pp_q25_to_q75"] > 3 and tab.loc["P2", "ame_pp_q25_to_q75"] < -3
    assert isinstance(skipped, list) and set(fails.columns) == {"draw", "model", "reason", "detail"}
    # 3. propensity extremes by hand
    e = np.array([0.5, 1e-6, 0.999999, 0.005, np.nan])
    pr = propensity_extremes({("f", "L"): {"e": e, "pair": np.array([True, True, True, True, False])}}).iloc[0]
    assert abs(pr["extreme"] - 0.5) < 1e-12 and abs(pr["near_deterministic"] - 0.75) < 1e-12
    print("selftest ok (simulated only): definition check (oriented vs side-dependent coordinates), interaction model beats "
          f"the pooled tertile out of fold (dLogLoss {ca['dLL']:+.4f}, dAUC {ca['dAUC']:+.3f}), within-phase AMEs match the planted "
          f"truth (P1 {tab.loc['P1', 'ame_pp_q25_to_q75']:+.1f}, P2 {tab.loc['P2', 'ame_pp_q25_to_q75']:+.1f}, M {tab.loc['M', 'ame_pp_q25_to_q75']:+.1f} pp), "
          "propensity-extreme flags equal hand counts")


# ---------------------------------------------------------------- real data
def run(a):
    from defvuln.data import fetch
    g13 = g15._load("sit13", "13_situation_table.py")
    r5 = g15._load("rob05", "05_robustness.py")
    g4 = r5.g4
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in index],
                   ignore_index=True)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique
    RES.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)

    # 1. definitions
    miss = [v for v in COLS.values() if v not in pp.columns]
    assert not miss, f"columns missing for the definition check: {miss}"
    rep = identity_report(pp[COLS["x"]], pp[COLS["lx"]], pp[COLS["h"]], pp[COLS["dl"]], pp[COLS["side"]])
    print("\n1. Column definitions (inferred from these 20 matches, not documentation)")
    for line in rep["text"]:
        print("  ", line)
    (RES / "line_gap_definitions.txt").write_text("\n".join(rep["text"]) + "\n")

    X, _ = r5.build(pp)
    raw_gap = pd.to_numeric(pp[g15.GAP_COL], errors="coerce")
    gl, edges = g15.bin_gap(raw_gap)
    df = g14.prepare(pp, g13.add_dims(pp), X, g4, extra={"gap": gl},
                     numeric={"lh": pp["last_defensive_line_height_start"], "abs_y": pp["y_start"].abs()})
    main = Model(df, "main", False, a.c)
    refs = {f: s["ref"] for f, s in main.spec.items()}
    d = main.d
    assert d["lh"].notna().all(), "modelled rows must have a numeric line height"
    print(f"\n{len(index)} matches, {len(df)} possessions, {len(d)} modelled (zero-event phases excluded as in 14); references {refs}")
    matches = np.sort(df["match_id"].unique())

    # 2. phase-specific line height
    models, cmp, zstats = compare_models(d, main.spec, a.boot, a.seed)
    print(f"\n2a. Out-of-fold models on identical rows (GroupKFold by match, C={C_OOF}); negative dLogLoss = second model better\n",
          models.round(4).to_string(index=False))
    print("\n    paired bootstrap over matches:\n", cmp.round(4).to_string(index=False))
    print("    (0.02 AUC is a rule of thumb, not a threshold)")
    models.to_csv(RES / "line_gap_oof_models.csv", index=False)
    cmp.to_csv(RES / "line_gap_oof_comparisons.csv", index=False)
    wp, skipped, wfails = within_phase(d, main.spec, zstats, a.boot, a.seed, matches)
    print(f"\n2b. Within-phase effect of line height (phase's own q25 -> q75, pp; linear in height; conditional association)\n",
          wp.round(3).to_string(index=False))
    for p, n, e in skipped:
        print(f"    skipped {p}: {n} rows, {e} events (below the 300 rows / 30 events and non-events support rule)")
    wp.to_csv(RES / "line_gap_within_phase.csv", index=False)
    print(f"    line height raw units: mean {zstats[0]:.1f}, SD {zstats[1]:.1f}")

    # 3. gap overlap
    R = d[d["gap"] != "missing"].reset_index(drop=True)
    vs = g15.make_variants(R, refs, a.c, True)
    allf = [wfails]
    ext_main = propensity_extremes(g15.build_masks(main)[0])
    flagged = ext_main[(ext_main["extreme"] > 0) | (ext_main["near_deterministic"] > 0.05)]
    print("\n3a. Propensity extremes in the main model (shares of pair rows; flag if any < 1e-4 / > 1-1e-4 or > 5% near-deterministic)\n",
          flagged.round(3).to_string(index=False) if len(flagged) else "   none flagged")
    out_rows = []
    for name in ("line->gap", "line+gap"):
        mod = vs[name]
        masks, diag = g15.build_masks(mod)
        diag = diag.merge(propensity_extremes(masks), on=["factor", "level"])
        mok, _, f = g15.run_boot(mod, masks, [], a.boot, a.seed, matches, verbose=False)
        f["model"] = name
        allf.append(f)
        pt = g15.draw_stats(mod, np.arange(len(mod.y)), masks)
        n_ok = len(mok)
        if n_ok < (1 - g14.FAIL_WARN) * a.boot:
            print(f"WARNING: {name} lost more than {g14.FAIL_WARN:.0%} of draws; intervals unreliable ({n_ok} of {a.boot} ok).")
        rows = []
        for (fct, lvl), v in pt.items():
            arr = np.array([x[(fct, lvl)] for x in mok]) if mok else np.empty((0, 4))
            ci = [np.percentile(arr[:, k], [2.5, 97.5]) if len(arr) > 20 else (np.nan, np.nan) for k in range(3)]
            g_ = diag[(diag["factor"] == fct) & (diag["level"] == lvl)].iloc[0]
            rows.append({"model": name, "factor": fct, "level": lvl, "n_level": g_["n_level"], "n_ref": g_["n_ref"],
                         "kept_level": g_["kept_level"], "kept_ref": g_["kept_ref"], "prop_auc": g_["prop_auc"],
                         "prop_converged": g_["prop_converged"], "extreme": g_["extreme"], "near_deterministic": g_["near_deterministic"],
                         "ame_whole": v[0], "ame_whole_lo": ci[0][0], "ame_whole_hi": ci[0][1],
                         "ame_pair": v[1], "ame_pair_lo": ci[1][0], "ame_pair_hi": ci[1][1],
                         "ame_overlap": v[2], "ame_overlap_lo": ci[2][0], "ame_overlap_hi": ci[2][1], "or": v[3], "boot_ok": n_ok})
        r = pd.DataFrame(rows)
        out_rows.append(r)
        show = r[r["factor"].isin(["gap", "line"])]
        print(f"\n3b. {name}: overlap and AMEs for gap / line levels (rows {len(R)}; propensity AUC near 1 = poor overlap)\n",
              pd.DataFrame({"factor": show["factor"], "level": show["level"], "kept_lvl/ref": [f"{x:.0%}/{y:.0%}" for x, y in zip(show["kept_level"], show["kept_ref"])],
                            "AUC": show["prop_auc"].round(2), "extreme": show["extreme"].round(4), "near_det": show["near_deterministic"].round(3),
                            "conv": show["prop_converged"],
                            "AME whole": [sh(*t) for t in zip(show["ame_whole"], show["ame_whole_lo"], show["ame_whole_hi"])],
                            "AME pair rows": [sh(*t) for t in zip(show["ame_pair"], show["ame_pair_lo"], show["ame_pair_hi"])],
                            "AME overlap rows": [sh(*t) for t in zip(show["ame_overlap"], show["ame_overlap_lo"], show["ame_overlap_hi"])]}).to_string(index=False))
    pd.concat(out_rows, ignore_index=True).to_csv(RES / "line_gap_gap_overlap.csv", index=False)
    fl = pd.concat(allf, ignore_index=True)
    fl.to_csv(RES / "line_gap_failures.csv", index=False)
    print("\nBootstrap failures by model and reason:\n", fl.groupby(["model", "reason"]).size().to_string() if len(fl) else "   none")
    print(f"\nwritten to {RES}: line_gap_definitions.txt, line_gap_oof_models.csv, line_gap_oof_comparisons.csv, "
          "line_gap_within_phase.csv, line_gap_gap_overlap.csv, line_gap_failures.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c", type=float, default=1e4)
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
