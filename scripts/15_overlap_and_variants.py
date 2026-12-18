"""Why are the line-height and low-block estimates in 14 so large? Overlap, omitted-factor and gap checks.

    python scripts/15_overlap_and_variants.py --selftest        # mechanics on simulated data only
    python scripts/15_overlap_and_variants.py                   # real data (needs script 14 and 13 next to it)
    python scripts/15_overlap_and_variants.py --boot 300

Background: in 14 the line-height tertile (T3 vs T1 AME +23.8 pp, OR 18) and low block (+10.3 pp) look inflated; phase,
location and line height are close to collinear (low block = deep line, high block = high line). Four checks:

 1. Crosstabs: line tertile x phase (counts, row shares, exposure rate), Cramer's V of the factor pairs.
 2. OVERLAP: for each factor level L vs the reference, a propensity model P(factor = L | location + all other factors)
    among the L and reference rows. AMEs are reported three ways, all from the SAME joint outcome model as in 14:
      whole sample (as in 14) | pair rows (rows that are L or reference) | overlap rows (pair rows whose propensity is in
      [0.1, 0.9]; thresholds are a rule of thumb). If the whole-sample AME is far above the overlap AME, the headline
      number is driven by covariate combinations that barely occur (extrapolation).
    The propensity (and so the overlap set) is estimated once on the full data and held fixed in the bootstrap; its own
    uncertainty is not propagated. Propensity AUC near 1 = L and reference are almost separable (poor overlap).
 3. LEAVE-ONE-FACTOR-OUT: the same model without line / phase / pressure / state, on identical rows (point estimates).
 4. GAP: delta_to_last_defensive_line_start (SkillCorner column on player_possession rows; its sign convention is not
    documented in the column list, so read the printed distribution before interpreting) replaces or joins the pooled
    line-height tertile, as quartiles ('gap Q1' = lowest values). Variants full / line->gap / line+gap carry match
    bootstrap intervals (shared draws, failed draws logged); drop-one variants are point estimates only.
Estimand, exclusions and missing handling are those of script 14: conditional association with exposure >= 1
(a SkillCorner model output from the same tracking), not causal; zero-event phases excluded; rows with missing gap are
excluded from this script's variant comparison (count printed), and the 'full' variant is refitted on those same rows.
Roughly 40 reported contrasts: a few intervals excluding 0 are expected by chance.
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


g14 = _load("jm14", "14_joint_model.py")
Model, Fail, sigmoid, sh = g14.Model, g14.Fail, g14.sigmoid, g14.sh
OUT_OV, OUT_VAR, OUT_FAIL = (ROOT / "results" / n for n in ("overlap_ame.csv", "variants_ame.csv", "overlap_failures.csv"))
GAP_COL = "delta_to_last_defensive_line_start"
GAP_LABELS = ["gap Q1 (lowest values)", "gap Q2", "gap Q3", "gap Q4 (highest values)"]
BASE = ["phase", "state", "line", "pressure"]
TRIM, C_PROP = (0.1, 0.9), 100.0


# ---------------------------------------------------------------- helpers (selftested)
def bin_gap(s):
    """Quartile labels (None where missing) and the raw quartile edges."""
    v = pd.to_numeric(s, errors="coerce")
    ok = v.notna()
    out = pd.Series([None] * len(v), index=v.index, dtype=object)
    if ok.sum() >= 8:
        out.loc[ok] = pd.qcut(v[ok].rank(method="first"), 4, labels=GAP_LABELS).astype(object).to_numpy()
    return out, (v[ok].quantile([0, .25, .5, .75, 1]).to_numpy() if ok.any() else np.array([]))


def cramers_v(a, b):
    t = pd.crosstab(pd.Series(a).reset_index(drop=True), pd.Series(b).reset_index(drop=True)).to_numpy(float)
    n, k = t.sum(), min(t.shape) - 1
    if k <= 0 or n == 0:
        return np.nan
    e = t.sum(1, keepdims=True) @ t.sum(0, keepdims=True) / n
    return float(np.sqrt((((t - e) ** 2) / np.where(e > 0, e, 1)).sum() / (n * k)))


def build_masks(mod, c=C_PROP, trim=TRIM):
    """Per (factor, level): pair rows, overlap rows and propensity, from the design matrix of `mod` (fixed on full data)."""
    masks, diag = {}, []
    X, n = mod.X, len(mod.y)
    for f in mod.factors:
        lv, code = mod.spec[f]["levels"], mod.codes[f]
        cols = np.setdiff1d(np.arange(X.shape[1]), mod.pos[f])
        for j in range(1, len(lv)):
            pair = (code == 0) | (code == j)
            tgt = (code[pair] == j).astype(int)
            Xp = X[pair][:, cols]
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                m = LogisticRegression(C=c, max_iter=g14.MAX_ITER, tol=1e-6).fit(Xp, tgt)
            e = np.full(n, np.nan)
            e[pair] = m.predict_proba(Xp)[:, 1]
            ret = pair & (e >= trim[0]) & (e <= trim[1])
            masks[(f, lv[j])] = {"pair": pair, "ret": ret, "e": e}
            lvl, ref = code == j, code == 0
            diag.append({"factor": f, "level": lv[j], "ref": lv[0], "n_level": int(lvl.sum()), "n_ref": int(ref.sum()),
                         "kept_level": float((ret & lvl).sum() / lvl.sum()), "kept_ref": float((ret & ref).sum() / ref.sum()),
                         "prop_auc": float(roc_auc_score(tgt, e[pair])),
                         "prop_converged": not any(issubclass(x.category, ConvergenceWarning) for x in w)})
    return masks, pd.DataFrame(diag)


def draw_stats(mod, idx, masks):
    """Refit on rows idx; {(factor, level): (AME whole, AME pair rows, AME overlap rows, OR)} in pp."""
    coef, _, z = mod._fit(idx)
    out = {}
    for f in mod.factors:
        lv = mod.spec[f]["levels"]
        beta = np.r_[0.0, coef[mod.pos[f]]]
        zb = z - beta[mod.codes[f][idx]]
        p0 = sigmoid(zb)
        for j in range(1, len(lv)):
            diff = sigmoid(zb + beta[j]) - p0
            mk = masks[(f, lv[j])]
            mp, mr = mk["pair"][idx], mk["ret"][idx]
            out[(f, lv[j])] = (float(diff.mean() * 100), float(diff[mp].mean() * 100) if mp.any() else np.nan,
                               float(diff[mr].mean() * 100) if mr.any() else np.nan, float(np.exp(beta[j])))
    return out


def run_boot(main, masks, boot_vars, boot, seed, matches, verbose=True):
    rng = np.random.default_rng(seed)
    main_ok, var_ok, fails = [], {v.name: [] for v in boot_vars}, []
    for b in range(boot):
        pick = rng.choice(matches, len(matches), replace=True)
        for mod in [main] + boot_vars:
            idx = np.concatenate([mod.idx.get(m, np.array([], int)) for m in pick])
            try:
                if mod is main:
                    main_ok.append(draw_stats(mod, idx, masks))
                else:
                    var_ok[mod.name].append(mod.fit_on(idx))
            except Fail as e:
                fails.append({"draw": b, "model": mod.name, "reason": e.reason, "detail": e.detail})
        if verbose and (b + 1) % 50 == 0:
            print(f"  bootstrap {b + 1}/{boot}", flush=True)
    return main_ok, var_ok, pd.DataFrame(fails, columns=["draw", "model", "reason", "detail"])


def make_variants(R, refs, c, have_gap):
    spec = {"full": BASE, "drop line": ["phase", "state", "pressure"], "drop phase": ["state", "line", "pressure"],
            "drop pressure": ["phase", "state", "line"], "drop state": ["phase", "line", "pressure"]}
    if have_gap:
        spec.update({"line->gap": ["phase", "state", "gap", "pressure"], "line+gap": ["phase", "state", "line", "gap", "pressure"]})
    vs = {k: Model(R, k, False, c, refs=refs, factors=fl) for k, fl in spec.items()}
    n0 = len(vs["full"].d)
    assert all(len(v.d) == n0 for v in vs.values()), {k: len(v.d) for k, v in vs.items()}   # identical rows across variants
    return vs


# ---------------------------------------------------------------- selftest (simulated only)
def selftest():
    # helpers by hand
    g, edges = bin_gap(pd.Series([1, 2, 3, 4, 5, 6, 7, 8, np.nan]))
    assert g.tolist()[:8] == [GAP_LABELS[0]] * 2 + [GAP_LABELS[1]] * 2 + [GAP_LABELS[2]] * 2 + [GAP_LABELS[3]] * 2 and g.iloc[8] is None
    assert edges[0] == 1 and edges[-1] == 8
    assert abs(cramers_v(list("aabbcc"), list("aabbcc")) - 1) < 1e-9
    assert abs(cramers_v(list("aabb" * 4), list("abab" * 4))) < 1e-9
    # simulation: phase B strongly raises exposure and is mostly T3; line itself has NO effect; D lives in match 0 only
    rng = np.random.default_rng(11)
    M, per = 10, 1000
    n = M * per
    df = pd.DataFrame({"match_id": np.repeat(np.arange(M), per)})
    df["phase"] = np.where(rng.random(n) < 0.4, "B", "A").astype(object)
    df.loc[np.where(df["match_id"] == 0)[0][:80], "phase"] = "D"
    pr = np.where(df["phase"] == "B", 0.7, 0.05)
    u = rng.random(n)
    df["line"] = np.where(u < pr, "T3", np.where(u < pr + 0.25, "T2", "T1")).astype(object)
    df["state"] = rng.choice(["level", "trail"], n, p=[.6, .4]).astype(object)
    df["pressure"] = rng.choice(["p0", "p1"], n, p=[.6, .4]).astype(object)
    df["channel"] = rng.choice(["c0", "c1"], n).astype(object)
    df["x_oriented"] = rng.uniform(-50, 50, n)
    df["penalty"] = 0.0
    lg = (-2.8 + 0.015 * df["x_oriented"] + df["phase"].map({"A": 0, "B": 1.2, "D": 0.3}) + df["state"].map({"level": 0, "trail": .4})
          + df["pressure"].map({"p0": 0, "p1": .5}))               # no line term
    df["y"] = (rng.random(n) < sigmoid(lg)).astype(int)
    df["gap"] = np.where(df["line"] == "T3", "gap Q4 (highest values)", "gap Q1 (lowest values)")   # gap = line proxy only
    main = Model(df, "main", False, 1e4)
    refs = {f: s["ref"] for f, s in main.spec.items()}
    assert refs["line"] == "T1" or refs["line"] == "T2", refs
    vs = make_variants(df, refs, 1e4, have_gap=False)
    full, dropph = vs["full"].fit_on(np.arange(len(vs["full"].y))), vs["drop phase"].fit_on(np.arange(len(vs["drop phase"].y)))
    assert abs(full[("line", "T3")][0]) < 3.0, full[("line", "T3")]                          # correct model: ~no line effect (noise)
    assert dropph[("line", "T3")][0] - full[("line", "T3")][0] > 5.0, (dropph[("line", "T3")], full[("line", "T3")])  # omitted phase inflates line
    # masks and AMEs against an independent brute-force computation (explicitly rewritten design matrices)
    masks, diag = build_masks(main)
    for k, mk in masks.items():
        assert not (mk["ret"] & ~mk["pair"]).any()
        e = mk["e"][mk["ret"]]
        assert ((e >= TRIM[0]) & (e <= TRIM[1])).all()
    row = diag.set_index(["factor", "level"])
    assert row.loc[("line", "T3"), "prop_auc"] > 0.75 and row.loc[("line", "T3"), "kept_level"] < 1.0
    ds = draw_stats(main, np.arange(len(main.y)), masks)
    coef, b0, _ = main._fit(np.arange(len(main.y)))
    for (f, l) in (("line", "T3"), ("phase", "B"), ("state", "trail")):
        lv = main.spec[f]["levels"]
        j = lv.index(l)
        XL, XR = main.X.copy(), main.X.copy()
        XL[:, main.pos[f]] = 0.0
        if j > 0:
            XL[:, main.pos[f][j - 1]] = 1.0
        XR[:, main.pos[f]] = 0.0
        diff = sigmoid(XL @ coef + b0) - sigmoid(XR @ coef + b0)
        mk = masks[(f, l)]
        want = (diff.mean() * 100, diff[mk["pair"]].mean() * 100, diff[mk["ret"]].mean() * 100)
        assert np.allclose(ds[(f, l)][:3], want, atol=1e-9), ((f, l), ds[(f, l)][:3], want)
    # bootstrap: failures are logged (level D exists only in match 0), results present
    m_ok, v_ok, fails = run_boot(main, masks, [vs["full"]], 40, 2, np.arange(M), verbose=False)
    assert len(fails) > 0 and (fails["reason"] == "level absent").any() and len(m_ok) > 0 and len(v_ok["full"]) > 0
    print(f"selftest ok (simulated only): crosstab helpers, omitted-factor inflation (line T3 {full[('line','T3')][0]:+.1f} pp with "
          f"phase vs {dropph[('line','T3')][0]:+.1f} pp without), overlap masks and AMEs equal brute force, "
          f"{len(fails)} logged failures ({fails['reason'].value_counts().to_dict()}), ok draws {len(m_ok)} of 40")


# ---------------------------------------------------------------- real data
def part1(d, have_gap):
    xt = pd.qcut(d["x_oriented"].rank(method="first"), 3, labels=["x tercile 1", "x tercile 2", "x tercile 3"])
    cnt = pd.crosstab(d["phase"], d["line"])
    print("\n1. Line tertile x phase (modelled rows): counts\n", cnt.to_string())
    print("\n   row shares (each phase's rows across tertiles)\n", (cnt.div(cnt.sum(axis=1), axis=0)).round(2).to_string())
    rate = d.pivot_table(index="phase", columns="line", values="y", aggfunc="mean")
    print("\n   exposure rate by phase x tertile (cells with n < 30 blanked)\n", rate.where(cnt >= 30).round(3).to_string())
    pairs = [("line x phase", d["line"], d["phase"]), ("line x x-tercile", d["line"], xt), ("phase x x-tercile", d["phase"], xt)]
    if have_gap:
        dg = d[d["gap"] != "missing"]
        xtg = pd.qcut(dg["x_oriented"].rank(method="first"), 3, labels=False)
        pairs += [("gap x line", dg["gap"], dg["line"]), ("gap x phase", dg["gap"], dg["phase"]), ("gap x x-tercile", dg["gap"], xtg)]
    print("\n   Cramer's V (0 independent, 1 one factor determines the other): " +
          "; ".join(f"{k} {cramers_v(a, b):.2f}" for k, a, b in pairs))


def run(a):
    from defvuln.data import fetch
    g13 = _load("sit13", "13_situation_table.py")
    r5 = _load("rob05", "05_robustness.py")
    g4 = r5.g4
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in index],
                   ignore_index=True)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique
    X, _ = r5.build(pp)
    raw = pd.to_numeric(pp[GAP_COL], errors="coerce") if GAP_COL in pp else pd.Series(np.nan, index=pp.index)
    have_gap = raw.notna().mean() > 0.9
    print(f"{GAP_COL}: non-missing {raw.notna().mean():.1%}" + ("" if have_gap else "  -> too sparse, gap variants skipped"))
    extra = {}
    if have_gap:
        gl, edges = bin_gap(raw)
        extra["gap"] = gl
        tmp = pd.DataFrame({"gap": raw, "x": X["x_oriented"], "phase": g13.add_dims(pp)["defensive phase"]})
        print("   quantiles (0/5/25/50/75/95/100%):", np.round(raw.quantile([0, .05, .25, .5, .75, .95, 1]).to_numpy(), 1).tolist())
        print("   quartile edges:", np.round(edges, 1).tolist(), f"; Spearman with oriented x: {tmp['gap'].corr(tmp['x'], method='spearman'):.2f}")
        print("   median by phase:", tmp.groupby("phase")["gap"].median().round(1).to_dict())
        print("   (sign convention is not documented: read these numbers before interpreting any gap contrast)")
    df = g14.prepare(pp, g13.add_dims(pp), X, g4, extra=extra)
    print(f"{len(index)} matches, {len(df)} possessions; league exposure rate {df['y'].mean():.3f}")
    main = Model(df, "main", False, a.c)
    refs = {f: s["ref"] for f, s in main.spec.items()}
    print(f"main model: {len(main.d)} rows modelled; references {refs}")
    part1(main.d, have_gap)

    masks, diag = build_masks(main)
    pd.set_option("display.width", 250)
    print("\n2a. Overlap diagnostics (propensity of factor level vs reference, given location + other factors; "
          f"overlap = propensity in {TRIM}):\n", diag.round(3).to_string(index=False))
    if not diag["prop_converged"].all():
        print("WARNING: some propensity fits did not converge; treat those rows' overlap shares with caution.")

    R = main.d[main.d["gap"] != "missing"].reset_index(drop=True) if have_gap else main.d.copy()
    print(f"\nvariant comparison rows: {len(R)} of {len(main.d)} (rows with missing gap excluded: {len(main.d) - len(R)})")
    vs = make_variants(R, refs, a.c, have_gap)
    boot_vars = [vs[k] for k in ("full", "line->gap", "line+gap") if k in vs]
    matches = np.sort(df["match_id"].unique())
    print(f"bootstrapping {a.boot} match draws (main + {len(boot_vars)} variants per draw) ...")
    main_ok, var_ok, fails = run_boot(main, masks, boot_vars, a.boot, a.seed, matches)
    main_pt = draw_stats(main, np.arange(len(main.y)), masks)
    var_pt = {k: v.fit_on(np.arange(len(v.y))) for k, v in vs.items()}
    print(f"ok draws: main {len(main_ok)}, " + ", ".join(f"{k} {len(v)}" for k, v in var_ok.items()) + f" of {a.boot}")
    print("Failures by reason:\n", fails.groupby(["model", "reason"]).size().to_string() if len(fails) else "  none")
    for name, n_ok in [("main", len(main_ok))] + [(k, len(v)) for k, v in var_ok.items()]:
        if n_ok < (1 - g14.FAIL_WARN) * a.boot:
            print(f"WARNING: '{name}' lost more than {g14.FAIL_WARN:.0%} of draws; its intervals are unreliable.")

    rows, dg = [], diag.set_index(["factor", "level"])
    for (f, l), pt in main_pt.items():
        arr = np.array([d[(f, l)] for d in main_ok]) if main_ok else np.empty((0, 4))
        ci = [np.percentile(arr[:, k], [2.5, 97.5]) if len(arr) > 20 else (np.nan, np.nan) for k in range(4)]
        r = {"factor": f, "level": l, "ref": dg.loc[(f, l), "ref"], "n_level": dg.loc[(f, l), "n_level"], "n_ref": dg.loc[(f, l), "n_ref"],
             "kept_level": dg.loc[(f, l), "kept_level"], "kept_ref": dg.loc[(f, l), "kept_ref"], "prop_auc": dg.loc[(f, l), "prop_auc"]}
        for k, nm in enumerate(("ame_whole", "ame_pair", "ame_overlap", "or")):
            r[nm], r[nm + "_lo"], r[nm + "_hi"] = pt[k], ci[k][0], ci[k][1]
        rows.append(r)
    ov = pd.DataFrame(rows)
    show = pd.DataFrame({"factor": ov["factor"], "level": ov["level"], "n_level": ov["n_level"],
                         "kept_lvl/ref": [f"{x:.0%}/{y:.0%}" for x, y in zip(ov["kept_level"], ov["kept_ref"])],
                         "AUC": ov["prop_auc"].round(2),
                         "AME whole (as 14)": [sh(*r) for r in zip(ov["ame_whole"], ov["ame_whole_lo"], ov["ame_whole_hi"])],
                         "AME pair rows": [sh(*r) for r in zip(ov["ame_pair"], ov["ame_pair_lo"], ov["ame_pair_hi"])],
                         "AME overlap rows": [sh(*r) for r in zip(ov["ame_overlap"], ov["ame_overlap_lo"], ov["ame_overlap_hi"])]})
    print("\n2b. AMEs in pp: whole sample vs pair rows vs overlap rows (conditional association, not causal)\n", show.to_string(index=False))

    ci_vars = {k: v for k, v in var_ok.items()}
    lv_rows = []
    for k, pt in var_pt.items():
        arr = ci_vars.get(k)
        for (f, l), (ame, orr) in pt.items():
            lo = hi = np.nan
            if arr is not None and len(arr) > 20:
                lo, hi = np.percentile([d[(f, l)][0] for d in arr if (f, l) in d], [2.5, 97.5])
            lv_rows.append({"variant": k, "factor": f, "level": l, "ame_pp": ame, "ame_lo": lo, "ame_hi": hi, "or": orr,
                            "n_rows": len(vs[k].y), "boot_ok": len(arr) if arr is not None else 0})
    vt = pd.DataFrame(lv_rows)
    order = [k for k in ("full", "drop line", "drop phase", "drop pressure", "drop state", "line->gap", "line+gap") if k in vs]
    wide = pd.DataFrame(index=pd.MultiIndex.from_frame(vt[["factor", "level"]].drop_duplicates()))
    for k in order:
        s = vt[vt["variant"] == k].set_index(["factor", "level"])
        wide[k] = [sh(s.loc[i, "ame_pp"], s.loc[i, "ame_lo"], s.loc[i, "ame_hi"]) if i in s.index else "" for i in wide.index]
    print(f"\n3/4. AME (pp) by model variant on identical rows (n={len(R)}). Intervals only for full, line->gap, line+gap\n",
          wide.reset_index().to_string(index=False))
    for f in ("gap",):
        if have_gap:
            print(f"   gap reference level: {vs['line->gap'].spec['gap']['ref']}")

    OUT_OV.parent.mkdir(exist_ok=True)
    ov.to_csv(OUT_OV, index=False)
    vt.to_csv(OUT_VAR, index=False)
    fails.to_csv(OUT_FAIL, index=False)
    print(f"\nwritten: {OUT_OV}, {OUT_VAR}, {OUT_FAIL}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c", type=float, default=1e4)
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
