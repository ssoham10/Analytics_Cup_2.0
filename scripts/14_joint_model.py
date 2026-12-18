"""Joint model of exposure: which situation factors stay associated with exposure once the others are held fixed?

    python scripts/14_joint_model.py --selftest          # mechanics on simulated data only
    python scripts/14_joint_model.py                     # real data; writes results/joint_model*.csv
    python scripts/14_joint_model.py --boot 1000

ESTIMAND (read this before the numbers). Outcome: exposure >= 1, i.e. n_passing_options_dangerous_not_difficult >= 1
(a SkillCorner model output computed from the same tracking). Model: logistic regression of that outcome on
location (spline of oriented x, channel, penalty area) + defensive phase + defender score state + line-height tertile
+ overall pressure, additive, no interactions. Coefficients (odds ratios) and average marginal effects (AME, in
percentage points) describe CONDITIONAL ASSOCIATION in this sample: "how much higher is the exposure rate in level L than
in the reference level, for the same possessions otherwise". They are not causal effects. Phase types are
contemporaneous with the possession and partly definitional (6.1: they nearly encode shot outcomes), pressure and line
height are model outputs too, and the covariates are correlated, so an AME is the share attributable to that factor
given the others, not a lever.
AME = mean over the modelling sample of [P(y=1 | factor=L, others as observed) - P(y=1 | factor=reference, others as observed)] x 100.
Compare with the league exposure rate (printed; about 8%).

MISSINGNESS (explicit, nothing is dropped silently):
  * Pressure (about 11% missing) and line height (about 0.1%) get a "missing" category in the MAIN model. A report
    shows whether missingness relates to phase, match or exposure.
  * SENSITIVITY: the same model on complete cases, fitted on the same bootstrap draws, printed side by side.
  * Any level with < 50 rows, or with zero events, or with only events (separation, including structural zeros such as
    phases where SkillCorner computes no dangerous options) is excluded from the model with the row count printed. The
    estimates then apply to the remaining population. Part A prints why these levels are special.

BOOTSTRAP over matches (shared draws for both models). A draw is skipped and LOGGED (results/joint_model_failures.csv)
when a modelled level is absent from the draw, has zero events or only events in it (separation), the fit does not
converge, or coefficients are not finite. If more than 5% of draws fail the intervals are flagged unreliable.
Weak L2 (C=1e4) keeps the fit stable; it is effectively maximum likelihood on these data. Rules of thumb, not
thresholds: nothing here is a pre-specified test; ~25 reported contrasts, so a few CIs will exclude 0 by chance.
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
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import SplineTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT, FAIL = ROOT / "results" / "joint_model.csv", ROOT / "results" / "joint_model_failures.csv"
EXPO_COL = "n_passing_options_dangerous_not_difficult"
FACTORS = ["phase", "state", "line", "pressure"]   # reported
LOC_FACTORS = ["channel"]                          # adjusted for, not reported
MIN_LEVEL, MAX_ITER, FAIL_WARN = 50, 3000, 0.05


class Fail(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail = reason, detail


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def choose_levels(d: pd.DataFrame, factors, refs=None) -> dict:
    """Per factor: reference (given, else most frequent non-missing level), kept levels, excluded levels with (n, events, reason)."""
    spec = {}
    for f in factors:
        g = d.groupby(f)["y"].agg(["size", "sum"])
        bad = {}
        for l, r in g.iterrows():
            why = ("fewer than %d rows" % MIN_LEVEL if r["size"] < MIN_LEVEL else
                   "zero events" if r["sum"] == 0 else "only events" if r["sum"] == r["size"] else None)
            if why:
                bad[l] = (int(r["size"]), int(r["sum"]), why)
        keep = [l for l in g.index if l not in bad]
        pool = [l for l in keep if l != "missing"]
        assert pool, f"factor {f}: no usable level left"
        ref = refs[f] if refs and f in refs else max(pool, key=lambda l: g.loc[l, "size"])
        assert ref in keep, f"reference {f}={ref} is not usable in this model"
        spec[f] = {"ref": ref, "levels": [ref] + sorted((l for l in keep if l != ref), key=str), "excluded": bad}
    return spec


class Model:
    """Design matrix fixed once from the full data; bootstrap draws only index into it."""

    def __init__(self, df: pd.DataFrame, name: str, drop_pressure_missing=False, c=1e4, n_knots=6, refs=None, factors=None):
        self.name, self.c = name, c
        self.factors = list(factors) if factors else list(FACTORS)
        d = df[df["pressure"] != "missing"].copy() if drop_pressure_missing else df.copy()
        self.n_in, self.notes = len(d), []
        allf = self.factors + LOC_FACTORS
        for _ in range(6):
            spec = choose_levels(d, allf, refs)
            keep = np.ones(len(d), bool)
            for f, s in spec.items():
                for l, (n, e, why) in s["excluded"].items():
                    self.notes.append((f, l, n, e, why))
                keep &= d[f].isin(s["levels"]).to_numpy()
            if keep.all():
                break
            d = d[keep].reset_index(drop=True)
        else:
            raise AssertionError("level pruning did not converge")
        self.d, self.spec = d.reset_index(drop=True), spec
        self.y, self.match = self.d["y"].to_numpy(int), self.d["match_id"].to_numpy()
        spl = SplineTransformer(n_knots=n_knots, degree=3, knots="quantile", include_bias=False,
                                extrapolation="constant").fit(self.d[["x_oriented"]])
        cols = [spl.transform(self.d[["x_oriented"]]), self.d[["penalty"]].to_numpy(float)]
        names = [f"x_spline{i}" for i in range(cols[0].shape[1])] + ["penalty_area"]
        self.codes, self.pos = {}, {}
        for f in allf:
            lv = spec[f]["levels"]
            code = pd.Categorical(self.d[f], categories=lv).codes.astype(int)
            assert (code >= 0).all(), f"{f}: level outside the kept set"
            self.codes[f] = code
            self.pos[f] = list(range(len(names), len(names) + len(lv) - 1))
            cols.append(np.eye(len(lv))[code][:, 1:])
            names += [f"{f}={l}" for l in lv[1:]]
        self.X, self.names = np.hstack(cols), names
        self.n_loc = cols[0].shape[1] + 1 + len(spec["channel"]["levels"]) - 1
        self.idx = {m: np.where(self.match == m)[0] for m in np.unique(self.match)}

    def _fit(self, idx):
        """Fit on rows idx; returns (coef, intercept, logit z on idx). Raises Fail with a reason."""
        y = self.y[idx]
        if y.min() == y.max():
            raise Fail("separation", "outcome constant in draw")
        for f, code in self.codes.items():
            k = len(self.spec[f]["levels"])
            cnt, ev = np.bincount(code[idx], minlength=k), np.bincount(code[idx], weights=y, minlength=k)
            for j, l in enumerate(self.spec[f]["levels"]):
                if cnt[j] == 0:
                    raise Fail("level absent", f"{f}={l}")
                if ev[j] == 0 or ev[j] == cnt[j]:
                    raise Fail("separation", f"{f}={l}")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = LogisticRegression(C=self.c, max_iter=MAX_ITER, tol=1e-8).fit(self.X[idx], y)
        if any(issubclass(x.category, ConvergenceWarning) for x in w) or int(m.n_iter_[0]) >= MAX_ITER:
            raise Fail("nonconvergence", f"n_iter {int(m.n_iter_[0])}")
        coef = m.coef_[0]
        if not (np.isfinite(coef).all() and np.isfinite(m.intercept_).all()):
            raise Fail("nonfinite", "coefficients")
        return coef, float(m.intercept_[0]), self.X[idx] @ coef + m.intercept_[0]

    def fit_on(self, idx):
        """Fit on rows idx; returns {(factor, level): (AME in pp, odds ratio)}. Raises Fail with a reason."""
        coef, _, z = self._fit(idx)
        out = {}
        for f in self.factors:
            lv = self.spec[f]["levels"]
            beta = np.r_[0.0, coef[self.pos[f]]]
            zb = z - beta[self.codes[f][idx]]          # logit with this factor set to the reference
            p0 = sigmoid(zb)
            for j in range(1, len(lv)):
                out[(f, lv[j])] = (float((sigmoid(zb + beta[j]) - p0).mean() * 100), float(np.exp(beta[j])))
        return out


def fit_all(df, boot, seed=0, c=1e4, verbose=True):
    """Fit main and complete-case models on the full data, then bootstrap over matches with shared draws."""
    main = Model(df, "main", False, c)
    refs = {f: s["ref"] for f, s in main.spec.items()}   # same references, so the two models are comparable
    models = [main, Model(df, "complete-case", True, c, refs=refs)]
    points = {mod.name: mod.fit_on(np.arange(len(mod.y))) for mod in models}   # a failure here is loud
    ms = np.sort(df["match_id"].unique())
    rng = np.random.default_rng(seed)
    ok = {mod.name: [] for mod in models}
    fails = []
    for b in range(boot):
        pick = rng.choice(ms, len(ms), replace=True)
        for mod in models:
            idx = np.concatenate([mod.idx.get(m, np.array([], int)) for m in pick])
            try:
                ok[mod.name].append(mod.fit_on(idx))
            except Fail as e:
                fails.append({"draw": b, "model": mod.name, "reason": e.reason, "detail": e.detail})
        if verbose and (b + 1) % 100 == 0:
            print(f"  bootstrap {b + 1}/{boot}", flush=True)
    return models, points, ok, pd.DataFrame(fails, columns=["draw", "model", "reason", "detail"])


def summarize(models, points, ok, boot):
    rows = []
    for mod in models:
        draws = ok[mod.name]
        for (f, l), (ame, orr) in points[mod.name].items():
            a = np.array([d[(f, l)] for d in draws]) if draws else np.empty((0, 2))
            lo_a, hi_a = np.percentile(a[:, 0], [2.5, 97.5]) if len(a) > 20 else (np.nan, np.nan)
            lo_o, hi_o = np.percentile(a[:, 1], [2.5, 97.5]) if len(a) > 20 else (np.nan, np.nan)
            j = mod.spec[f]["levels"].index(l)
            sel = mod.codes[f] == j
            rows.append({"model": mod.name, "factor": f, "level": l, "ref": mod.spec[f]["ref"], "n": int(sel.sum()),
                         "level_rate": float(mod.y[sel].mean()), "ame_pp": ame, "ame_lo": lo_a, "ame_hi": hi_a,
                         "or": orr, "or_lo": lo_o, "or_hi": hi_o, "boot_ok": len(draws), "boot_requested": boot,
                         "ci_reliable": len(draws) >= (1 - FAIL_WARN) * boot})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- selftest (simulated only)
def selftest():
    rng = np.random.default_rng(5)
    M, per = 12, 900
    n = M * per
    df = pd.DataFrame({"match_id": np.repeat(np.arange(M), per)})
    df["phase"] = rng.choice(["A", "B", "C", "Z"], n, p=[.55, .2, .2, .05]).astype(object)
    df.loc[rng.choice(np.where(df["match_id"] > 0)[0], 30, replace=False), "phase"] = "R"      # rare level (30 rows)
    df.loc[np.where(df["match_id"] == 0)[0][:80], "phase"] = "D"                                 # level living in match 0 only
    df["state"] = rng.choice(["level", "lead", "trail"], n, p=[.5, .25, .25]).astype(object)
    df["line"] = rng.choice(["T1", "T2", "T3"], n, p=[.4, .35, .25]).astype(object)
    df.loc[rng.choice(n, 20, replace=False), "line"] = "missing"                                  # 20 rows
    df["pressure"] = rng.choice(["p0", "p1", "p2"], n, p=[.5, .3, .2]).astype(object)
    df.loc[rng.random(n) < (0.08 + 0.15 * (df["phase"] == "B")), "pressure"] = "missing"         # missing depends on phase
    df["channel"] = rng.choice(["c0", "c1", "c2", "c3"], n).astype(object)
    df["x_oriented"] = rng.uniform(-50, 50, n)
    df["penalty"] = ((df["x_oriented"] > 35) & (rng.random(n) < 0.3)).astype(float)
    eff = {"phase": {"A": 0, "B": 0.8, "C": -0.5, "Z": -50, "R": 0, "D": 0.3},
           "state": {"level": 0, "lead": 0.1, "trail": 0.5}, "line": {"T1": 0, "T2": 0.2, "T3": 0.6, "missing": 0.1},
           "pressure": {"p0": 0, "p1": 0.7, "p2": 0.3, "missing": 0.3}}
    lg = -3.0 + 0.04 * df["x_oriented"] + 0.5 * df["penalty"] + df["channel"].map({"c0": 0, "c1": .2, "c2": -.2, "c3": 0})
    for f, e in eff.items():
        lg = lg + df[f].map(e)
    df["true_logit"] = lg
    df["y"] = (rng.random(n) < sigmoid(lg)).astype(int)
    assert df.loc[df["phase"] == "Z", "y"].sum() == 0, "structural zero phase must have no events"

    models, points, ok, fails = fit_all(df, boot=150, seed=1, verbose=False)
    main, cc = models
    ex = {(f, l) for f, l, *_ in main.notes}
    assert ("phase", "Z") in ex and ("phase", "R") in ex and ("line", "missing") in ex, ex
    assert "missing" in main.spec["pressure"]["levels"] and "missing" not in cc.spec["pressure"]["levels"]
    assert cc.n_in < main.n_in and len(cc.d) < len(main.d)
    assert all(cc.spec[f]["ref"] == main.spec[f]["ref"] for f in main.spec), "complete-case must share the main references"
    assert "D" in main.spec["phase"]["levels"], "level present in one match only must be modelled"
    # true AME on the modelling sample (counterfactual with the true effects)
    def truth(f, l):
        d = main.d
        z = d["true_logit"].to_numpy() - d[f].map(eff[f]).to_numpy()
        return float((sigmoid(z + eff[f][l]) - sigmoid(z + eff[f][main.spec[f]["ref"]])).mean() * 100)
    s = summarize(models, points, ok, 150).set_index(["model", "factor", "level"])
    for f, l in (("phase", "B"), ("phase", "C"), ("line", "T3"), ("state", "trail"), ("pressure", "p1")):
        r, t = s.loc[("main", f, l)], truth(f, l)
        assert abs(r["ame_pp"] - t) < 2.0, (f, l, r["ame_pp"], t)
        assert r["ame_lo"] <= t <= r["ame_hi"], (f, l, r["ame_lo"], t, r["ame_hi"])
    assert abs(s.loc[("main", "phase", "B"), "ame_pp"] - s.loc[("complete-case", "phase", "B"), "ame_pp"]) < 3.0
    assert s.loc[("main", "pressure", "missing"), "n"] > 0
    # failure logging: level D exists only in match 0, so draws without match 0 must fail and be logged
    assert len(fails) > 0 and (fails["reason"] == "level absent").any(), fails["reason"].value_counts().to_dict()
    assert any(len(ok[k]) > 0 for k in ok)
    print(f"selftest ok (simulated only): AMEs match the planted truth; excluded {sorted(ex)}; "
          f"{len(fails)} logged bootstrap failures ({fails['reason'].value_counts().to_dict()}); "
          f"ok draws main {len(ok['main'])}, complete-case {len(ok['complete-case'])} of 150")


# ---------------------------------------------------------------- real data
def sh(v, lo, hi, d=1):
    return "" if not np.isfinite(v) else f"{v:+.{d}f} ({lo:+.{d}f},{hi:+.{d}f})" if np.isfinite(lo) else f"{v:+.{d}f}"


def zero_report(df, col):
    g = df.groupby(col).agg(n=("y", "size"), any_option=("n_opt", lambda s: (s > 0).mean()), mean_options=("n_opt", "mean"),
                            expo_events=("y", "sum"), expo_rate=("y", "mean"), shot_rate=("shot", "mean"))
    g["structural_zero"] = np.where(g["expo_events"] == 0, "ZERO EVENTS", "")
    print(f"\nA. Exposure by {col} (zero events => excluded from the joint model, estimates then apply to the rest):\n",
          g.round(3).to_string())


def missing_report(df):
    print("\nMissingness report")
    for col in ("pressure", "line"):
        miss = (df[col] == "missing")
        print(f"  {col}: {int(miss.sum())} missing ({miss.mean():.1%}); exposure rate {df.loc[miss, 'y'].mean():.3f} missing vs "
              f"{df.loc[~miss, 'y'].mean():.3f} observed; shot rate {df.loc[miss, 'shot'].mean():.3f} vs {df.loc[~miss, 'shot'].mean():.3f}")
        bm = miss.groupby(df["match_id"]).mean()
        print(f"    by match: share missing min {bm.min():.1%}, median {bm.median():.1%}, max {bm.max():.1%}; "
              f"matches above 50%: {int((bm > 0.5).sum())}")
        if miss.sum() > 0:
            t = pd.DataFrame({"n": df.groupby("phase").size(), "share_missing": miss.groupby(df["phase"]).mean(),
                              "expo_missing": df[miss].groupby("phase")["y"].mean(), "expo_observed": df[~miss].groupby("phase")["y"].mean()})
            print(f"    {col} missingness by phase:\n", t.round(3).to_string())
    ct = df.groupby(["phase", "pressure"])["y"].agg(["size", "sum"])
    sep = ct[(ct["sum"] == 0) & (ct["size"] >= 30)]
    print(f"  phase x pressure cells: {len(ct)}; {int((ct['size'] < 30).sum())} with n < 30; {len(sep)} with n >= 30 and zero events "
          "(an interaction model would separate there, so the main model is additive)")


def loc_adequacy(mod, g4, c):
    """Does the logistic location block capture what a flexible location model captures? (residual-confounding check)"""
    Xl, y, grp = mod.X[:, :mod.n_loc], mod.y, mod.match
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(Xl, y, grp):
        p[te] = LogisticRegression(C=c, max_iter=MAX_ITER).fit(Xl[tr], y[tr]).predict_proba(Xl[te])[:, 1]
    loc = pd.DataFrame({"x": mod.d["x_oriented"], "pen": mod.d["penalty"], "ch": mod.codes["channel"]})
    ph = g4.oof_probs(loc, y, grp, 5)
    print(f"\nLocation adequacy (out-of-fold AUC for exposure, location only): logistic {roc_auc_score(y, p):.3f} "
          f"vs flexible HGB {roc_auc_score(y, ph):.3f}. A clear gap means residual location confounding in the AMEs.")


def prepare(pp, dims, X, g4, extra=None, numeric=None):
    df = pd.DataFrame({"match_id": pp["match_id"].to_numpy(),
                       "y": (g4.as_num(pp[EXPO_COL]).fillna(0) >= 1).astype(int).to_numpy(),
                       "shot": g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy(),
                       "n_opt": g4.as_num(pp["n_passing_options"]).fillna(0).to_numpy(),
                       "x_oriented": X["x_oriented"].to_numpy(float),
                       "penalty": X["penalty_area_start"].to_numpy(float)})
    for k, name in (("phase", "defensive phase"), ("state", "defender score state"), ("line", "line height tertile"),
                    ("pressure", "overall pressure"), ("channel", "channel")):
        df[k] = dims[name].reset_index(drop=True).fillna("missing").astype(object)
    for k, s_ in (extra or {}).items():
        df[k] = s_.reset_index(drop=True).fillna("missing").astype(object)
    for k, s_ in (numeric or {}).items():                  # numeric extras stay numeric (NaN kept, not relabelled)
        df[k] = pd.to_numeric(s_.reset_index(drop=True), errors="coerce")
    bad = df[["x_oriented", "penalty"]].isna().any(axis=1)
    print(f"location NaN rows (x_oriented / penalty area): {int(bad.sum())} ({bad.mean():.2%})")
    assert bad.mean() < 0.01, "location features mostly missing: orientation or merge problem"
    return df[~bad].reset_index(drop=True)


def run(a):
    from defvuln.data import fetch
    s13 = importlib.util.spec_from_file_location("sit13", ROOT / "scripts" / "13_situation_table.py")
    g13 = importlib.util.module_from_spec(s13)
    s13.loader.exec_module(g13)
    s5 = importlib.util.spec_from_file_location("rob05", ROOT / "scripts" / "05_robustness.py")
    r5 = importlib.util.module_from_spec(s5)
    s5.loader.exec_module(r5)
    g4 = r5.g4
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in index],
                   ignore_index=True)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique
    X, _ = r5.build(pp)
    assert {"x_oriented", "penalty_area_start"} <= set(X.columns), "location features missing"
    df = prepare(pp, g13.add_dims(pp), X, g4)
    assert len(df) > 0.99 * len(pp), "rows lost in prepare"
    print(f"{len(index)} matches, {len(df)} possessions; league exposure rate {df['y'].mean():.3f} (journal ~0.083)")
    zero_report(df, "phase")
    zero_report(df, "pressure")
    missing_report(df)
    models, points, ok, fails = fit_all(df, a.boot, a.seed, a.c)
    main, cc = models
    for mod in models:
        print(f"\nModel '{mod.name}': {mod.n_in} rows in, {len(mod.d)} modelled, base exposure rate {mod.y.mean():.3f}")
        for f, l, n, e, why in sorted(set(mod.notes), key=str):
            print(f"  excluded {f}={l}: {n} rows, {e} events ({why})")
    loc_adequacy(main, g4, a.c)
    t = summarize(models, points, ok, a.boot)
    fails_n = fails.groupby(["model", "reason"]).size() if len(fails) else pd.Series(dtype=int)
    print(f"\nBootstrap draws requested {a.boot} per model; ok: main {len(ok['main'])}, complete-case {len(ok['complete-case'])}")
    print("Failures by reason:\n", fails_n.to_string() if len(fails) else "  none")
    for mod in models:
        if len(ok[mod.name]) < (1 - FAIL_WARN) * a.boot:
            print(f"WARNING: model '{mod.name}' lost more than {FAIL_WARN:.0%} of draws; its intervals are unreliable (ci_reliable=False).")
    pd.set_option("display.width", 250)
    for f in FACTORS:
        rows = []
        for l in main.spec[f]["levels"][1:]:
            r1 = t[(t.model == "main") & (t.factor == f) & (t.level == l)].iloc[0]
            c_ = t[(t.model == "complete-case") & (t.factor == f) & (t.level == l)]
            r2 = c_.iloc[0] if len(c_) else None
            rows.append({"level": l, "n": r1["n"], "level_rate": round(r1["level_rate"], 3),
                         "AME pp main": sh(r1["ame_pp"], r1["ame_lo"], r1["ame_hi"]),
                         "AME pp complete-case": sh(r2["ame_pp"], r2["ame_lo"], r2["ame_hi"]) if r2 is not None else "(no such level)",
                         "OR main": sh(r1["or"], r1["or_lo"], r1["or_hi"], 2).replace("+", ""),
                         "OR complete-case": sh(r2["or"], r2["or_lo"], r2["or_hi"], 2).replace("+", "") if r2 is not None else ""})
        print(f"\n== {f} vs reference '{main.spec[f]['ref']}' (conditional association, not causal) ==\n",
              pd.DataFrame(rows).to_string(index=False))
    OUT.parent.mkdir(exist_ok=True)
    t.to_csv(OUT, index=False)
    fails.to_csv(FAIL, index=False)
    print(f"\nwritten: {OUT}, {FAIL}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c", type=float, default=1e4, help="inverse L2 strength (large = nearly unpenalised)")
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
