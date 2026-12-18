"""Exposure model with gap (not line height), overlap, replication, and the scored clip table for script 19.

    python scripts/18_gap_model_and_replication.py --selftest        # mechanics on simulated / fake-event data only
    python scripts/18_gap_model_and_replication.py                   # real data; writes results/gap_model_*.csv, clip_candidates_scored.csv, figure 2
    python scripts/18_gap_model_and_replication.py --boot 300 --gain-boot 100    # faster

OUTCOME: exposure >= 1 (n_passing_options_dangerous_not_difficult >= 1; a SkillCorner model output from the same tracking).
Journal 17A: the 'dangerous' label is largely positional (location + option gap AUC 0.933; rate 0.0% beyond 30 m), so exposure
rising as the carrier-to-line gap shrinks is partly a label property. Everything below is conditional ASSOCIATION with that label.

DESIGN (line height is NOT in any model: given x it is the same variable as gap, journal 16/17C):
  rich location: 10-knot spline(oriented x), |y|, |y|^2, penalty area, channel, x_z x channel
  context: defensive phase (additive), defender score state, overall pressure (with 'missing')
  gap: five bins (<5, 5-10, 10-20, 20-30, 30+ m; 30-40 and 40+ pooled because both have ~0 events) additive, plus
       gap (<10 / 10-20 / 20+) x phase group (transition, chaotic vs block) interaction columns. Interaction cells with fewer
       than 10 events or non-events are dropped (printed) and then follow the additive gap effect.
  Phase groups come from script 17 (substring rule). Levels with < 10 events / < 10 non-events / < 50 rows (high_block and
  disruption have 0 events: structural zeros; direct has 5) are excluded and printed, so estimates apply to the rest.
  L2 with C=10 (mild shrinkage; interaction estimates are shrunk toward the additive ones).

PARTS
 1. Out-of-fold (by match) comparison: loc only | + context (a) | + additive gap (b) | + gap x phase group (c), paired bootstrap
    over matches for log-loss and AUC; logistic rich location vs flexible HGB location as a residual-confounding check.
 2. Conditional effects (AME, pp, same joint model; whole sample | pair rows | overlap rows with propensity in [0.1, 0.9]) with
    match bootstrap; gap effects also by phase group (whole-sample counterfactual averaged over that group's rows).
    Overlap and extreme (<1e-4) / near-deterministic (<0.01 or >0.99) propensity shares are printed per level.
 3. Replication: odd/even split by match date and leave-one-match-out (LOMO) refits for the whole-sample AMEs and for observed
    exposure contrasts (rate at gap < 10 m minus rate at 20+ m, per phase group): sign agreement and largest single-match leverage.
    The halves share teams, so this checks stability across matches, not independence across teams.
 4. results/clip_candidates_scored.csv for script 19: one row per possession, keys (match_id, event_id, period, frame_start,
    time, carrier), exposure count/flag, lead_to_shot, EPV columns, OOF p_expo_situation (model a: location + context) and
    p_expo_geometry (model c: + gap), excess = flag - p, rank within phase group, shot_no_exposure. p is NaN where the row is
    not modelled (modelled=False). 'Unexpected' means surprising given the model, not a defensive error.
 5. Figure 2 (results/gap_model_fig2.png): left, conditional effects with CIs (hollow = overlap rows); right, exposure rates by
    phase group x gap bin in odd vs even matches.
Not causal. ~100 reported estimates: some intervals exclude 0 by chance. Rules of thumb (0.1/0.9 overlap trim, 10-event
minimum) are not thresholds. Interval limits: propensity/overlap sets and OOF expectations are fixed in the bootstrap.
"""
import argparse
import importlib.util
import json
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.preprocessing import SplineTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


g16 = _load("lg16", "16_line_height_and_gap.py")
g15, g14 = g16.g15, g16.g14
Fail, sigmoid = g14.Fail, g14.sigmoid
g17 = _load("br17", "17_exposure_shot_bridge.py")
g13, r5, g4, Boot = g17.g13, g17.r5, g17.g4, g17.Boot
RES = ROOT / "results"
GAP5_EDGES = [-np.inf, 5, 10, 20, 30, np.inf]
GAP5 = ["<5 m", "5-10", "10-20", "20-30", "30+ m"]
G5TO3 = {"<5 m": "<10", "5-10": "<10", "10-20": "10-20", "20-30": "20+", "30+ m": "20+"}
INT_GROUPS, INT_G3 = ("transition", "chaotic"), ("10-20", "20+")
MAIN = ["block", "transition", "chaotic"]
FACT = ["phase", "state", "pressure", "gap5"]
C_MODEL, C_PROP, TRIM = 10.0, 100.0, (0.1, 0.9)
MIN_EVENTS, MIN_ROWS = 10, 50


# ---------------------------------------------------------------- data preparation
def prune_levels(d, factors, min_events=MIN_EVENTS, min_rows=MIN_ROWS):
    """Drop rows in levels with too few events / non-events / rows (iterated). Returns (frame, notes)."""
    d, notes = d.copy(), []
    for _ in range(8):
        again = False
        for f in factors:
            g = d.groupby(f)["y"].agg(["size", "sum"])
            bad = g[(g["sum"] < min_events) | (g["size"] - g["sum"] < min_events) | (g["size"] < min_rows)]
            if len(bad):
                notes += [(f, l, int(r["size"]), int(r["sum"])) for l, r in bad.iterrows()]
                d = d[~d[f].isin(bad.index)]
                again = True
        if not again:
            return d.reset_index(drop=True), notes
    raise AssertionError("level pruning did not converge")


def prepare(pp, X, dims, cnt, shot, gap):
    d = pd.DataFrame({"row": np.arange(len(pp)), "match_id": pp["match_id"].to_numpy(), "y": (cnt.to_numpy() >= 1).astype(int),
                      "shot": shot, "x_oriented": X["x_oriented"].to_numpy(float), "penalty": X["penalty_area_start"].to_numpy(float),
                      "abs_y": pd.to_numeric(pp["y_start"], errors="coerce").abs().to_numpy(), "gap": gap.to_numpy(float),
                      "channel": dims["channel"].reset_index(drop=True).to_numpy(object),
                      "phase": dims["defensive phase"].reset_index(drop=True).to_numpy(object),
                      "state": dims["defender score state"].reset_index(drop=True).to_numpy(object),
                      "pressure": dims["overall pressure"].reset_index(drop=True).fillna("missing").to_numpy(object)})
    d["gap5"] = pd.cut(d["gap"], GAP5_EDGES, right=False, labels=GAP5).astype(object)
    bad = d[["x_oriented", "penalty", "abs_y", "gap", "channel", "phase", "state"]].isna().any(axis=1)
    print(f"rows with missing location / gap / channel / phase / state: {int(bad.sum())} ({bad.mean():.2%}) dropped")
    assert bad.mean() < 0.02, "too many rows lack model inputs: join or orientation problem"
    d = d[~bad].reset_index(drop=True)
    return prune_levels(d, ["phase", "state", "pressure", "gap5", "channel"])


# ---------------------------------------------------------------- the model
class Design:
    """Design matrix fixed once from the full modelled data; bootstraps, halves and LOMO only index into it."""

    def __init__(self, d, c=C_MODEL, n_knots=10, min_cell_events=MIN_EVENTS):
        self.d, self.c = d.reset_index(drop=True), c
        d = self.d
        self.y, self.match, self.gapv = d["y"].to_numpy(int), d["match_id"].to_numpy(), d["gap"].to_numpy(float)
        self.pgmap = {l: g17.phase_group(l) for l in d["phase"].unique()}
        self.pg = d["phase"].map(self.pgmap).to_numpy()
        self.levels = {}
        for f in ["channel"] + FACT:
            vc = d[f].value_counts()
            pool = [l for l in vc.index if l != "missing"]
            ref = pool[0]
            rest = [l for l in GAP5 if l in vc.index and l != ref] if f == "gap5" else sorted((l for l in vc.index if l != ref), key=str)
            self.levels[f] = [ref] + rest
        self.spl = SplineTransformer(n_knots=n_knots, degree=3, knots="quantile", include_bias=False,
                                     extrapolation="constant").fit(d[["x_oriented"]])
        self.ay_mu, self.ay_sd = d["abs_y"].mean(), d["abs_y"].std()
        self.x_mu, self.x_sd = d["x_oriented"].mean(), d["x_oriented"].std()
        g3 = d["gap5"].map(G5TO3).to_numpy()
        self.int_cells, self.int_notes = [], []
        for g in INT_GROUPS:
            for l3 in INT_G3:
                m = (self.pg == g) & (g3 == l3)
                n, ev = int(m.sum()), int(self.y[m].sum())
                (self.int_cells if ev >= min_cell_events and n - ev >= min_cell_events else self.int_notes).append(
                    (g, l3) if ev >= min_cell_events and n - ev >= min_cell_events else (g, l3, n, ev))
        self.X, self.pos, self.n_loc = self.matrix(d, first=True)
        self.int_pos = list(range(self.X.shape[1] - len(self.int_cells), self.X.shape[1]))
        self.codes = {f: pd.Categorical(d[f], categories=self.levels[f]).codes.astype(int) for f in FACT}
        self.cf = {(f, l): self.matrix(d.assign(**{f: l}))[0] for f in FACT for l in self.levels[f]}

    def _dum(self, d, f):
        lv = self.levels[f]
        code = pd.Categorical(d[f], categories=lv).codes.astype(int)
        assert (code >= 0).all(), f"{f}: level outside the kept set"
        return np.eye(len(lv))[code][:, 1:]

    def matrix(self, d, first=False):
        ay = (d["abs_y"].to_numpy(float) - self.ay_mu) / self.ay_sd
        xz = (d["x_oriented"].to_numpy(float) - self.x_mu) / self.x_sd
        ch = self._dum(d, "channel")
        loc = np.hstack([self.spl.transform(d[["x_oriented"]]), ay[:, None], (ay ** 2)[:, None], d[["penalty"]].to_numpy(float),
                         ch, xz[:, None] * ch])
        cols, pos, k = [loc], {}, loc.shape[1]
        for f in FACT:
            D = self._dum(d, f)
            pos[f] = list(range(k, k + D.shape[1]))
            k += D.shape[1]
            cols.append(D)
        pg = d["phase"].map(self.pgmap).to_numpy()
        g3 = d["gap5"].map(G5TO3).to_numpy()
        for g, l3 in self.int_cells:
            cols.append(((pg == g) & (g3 == l3)).astype(float)[:, None])
        return (np.hstack(cols), pos, loc.shape[1]) if first else (np.hstack(cols),)

    def spec_cols(self, context=False, gap=False, inter=False):
        cols = list(range(self.n_loc))
        if context:
            cols += self.pos["phase"] + self.pos["state"] + self.pos["pressure"]
        if gap:
            cols += self.pos["gap5"]
        if inter:
            cols += self.int_pos
        return cols

    def _fit(self, idx):
        y = self.y[idx]
        if y.min() == y.max():
            raise Fail("separation", "outcome constant")
        for f in FACT:
            k = len(self.levels[f])
            cnt, ev = np.bincount(self.codes[f][idx], minlength=k), np.bincount(self.codes[f][idx], weights=y, minlength=k)
            for j, l in enumerate(self.levels[f]):
                if cnt[j] == 0:
                    raise Fail("level absent", f"{f}={l}")
                if ev[j] == 0 or ev[j] == cnt[j]:
                    raise Fail("separation", f"{f}={l}")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = LogisticRegression(C=self.c, max_iter=3000, tol=1e-6).fit(self.X[idx], y)
        if any(issubclass(x.category, ConvergenceWarning) for x in w):
            raise Fail("nonconvergence", "")
        if not (np.isfinite(m.coef_).all() and np.isfinite(m.intercept_).all()):
            raise Fail("nonfinite", "")
        return m.coef_[0], float(m.intercept_[0])

    def ames(self, idx, coef, b, masks=None, by_group=True):
        """{(factor, level, kind): AME in pp}; kind = all | pair | overlap | grp:<phase group> (gap only)."""
        z = {k: X @ coef + b for k, X in self.cf.items()}
        pgi, out = self.pg[idx], {}
        for f in FACT:
            lv = self.levels[f]
            p0 = sigmoid(z[(f, lv[0])][idx])
            for l in lv[1:]:
                diff = sigmoid(z[(f, l)][idx]) - p0
                out[(f, l, "all")] = float(diff.mean() * 100)
                if masks is not None:
                    mk = masks[(f, l)]
                    mp, mr = mk["pair"][idx], mk["ret"][idx]
                    out[(f, l, "pair")] = float(diff[mp].mean() * 100) if mp.any() else np.nan
                    out[(f, l, "overlap")] = float(diff[mr].mean() * 100) if mr.any() else np.nan
                if f == "gap5" and by_group:
                    for g in MAIN:
                        m = pgi == g
                        out[(f, l, "grp:" + g)] = float(diff[m].mean() * 100) if m.any() else np.nan
        return out

    def obs_contrasts(self, rows):
        out = {}
        for g in MAIN:
            m = self.pg[rows] == g
            gp, y = self.gapv[rows][m], self.y[rows][m]
            near, far = gp < 10, gp >= 20
            out[("observed", f"{g}: exposure rate gap<10 m minus gap 20+ m", "pp")] = (
                float((y[near].mean() - y[far].mean()) * 100) if near.any() and far.any() else np.nan)
        return out

    def estimates(self, rows):
        coef, b = self._fit(rows)
        out = self.ames(rows, coef, b, None)
        out.update(self.obs_contrasts(rows))
        return out

    def overlap_masks(self):
        masks, diag = {}, []
        n = len(self.y)
        for f in FACT:
            code = self.codes[f]
            excl = list(self.pos[f]) + (self.int_pos if f in ("gap5", "phase") else [])
            cols = np.setdiff1d(np.arange(self.X.shape[1]), excl)
            for j in range(1, len(self.levels[f])):
                pair = (code == 0) | (code == j)
                tgt = (code[pair] == j).astype(int)
                Xp = self.X[pair][:, cols]
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    m = LogisticRegression(C=C_PROP, max_iter=3000, tol=1e-6).fit(Xp, tgt)
                e = np.full(n, np.nan)
                e[pair] = m.predict_proba(Xp)[:, 1]
                ret = pair & (e >= TRIM[0]) & (e <= TRIM[1])
                masks[(f, self.levels[f][j])] = {"pair": pair, "ret": ret, "e": e}
                lvl, ref = code == j, code == 0
                diag.append({"factor": f, "level": self.levels[f][j], "ref": self.levels[f][0], "n_level": int(lvl.sum()),
                             "n_ref": int(ref.sum()), "kept_level": float((ret & lvl).sum() / lvl.sum()),
                             "kept_ref": float((ret & ref).sum() / ref.sum()), "prop_auc": float(roc_auc_score(tgt, e[pair])),
                             "prop_converged": not any(issubclass(x.category, ConvergenceWarning) for x in w)})
        diag = pd.DataFrame(diag).merge(g16.propensity_extremes(masks), on=["factor", "level"])
        return masks, diag

    def boot(self, masks, boot, seed, verbose=True):
        rng = np.random.default_rng(seed)
        ms = np.unique(self.match)
        im = {m: np.where(self.match == m)[0] for m in ms}
        ok, fails = [], []
        for b in range(boot):
            idx = np.concatenate([im[m] for m in rng.choice(ms, len(ms), replace=True)])
            try:
                coef, b0 = self._fit(idx)
                ok.append(self.ames(idx, coef, b0, masks))
            except Fail as e:
                fails.append({"draw": b, "reason": e.reason, "detail": e.detail})
            if verbose and (b + 1) % 100 == 0:
                print(f"  bootstrap {b + 1}/{boot}", flush=True)
        return ok, pd.DataFrame(fails, columns=["draw", "reason", "detail"])


# ---------------------------------------------------------------- 1. model comparison
def compare_specs(des, boot, seed):
    y, groups = des.y, des.match
    specs = {"loc only": des.spec_cols(), "(a) + context": des.spec_cols(True), "(b) + additive gap": des.spec_cols(True, True),
             "(c) + gap x phase group": des.spec_cols(True, True, True)}
    P, nbad = {}, {}
    for k, cols in specs.items():
        P[k], nbad[k] = g16.oof_probs(des.X[:, cols], y, groups, c=g16.C_OOF)
    models = pd.DataFrame([{"model": k, "n_cols": len(specs[k]), "AUC": roc_auc_score(y, p), "logloss": log_loss(y, p),
                            "unconverged_folds": nbad[k]} for k, p in P.items()])
    pairs = [("(a) + context", "loc only"), ("(b) + additive gap", "(a) + context"), ("(c) + gap x phase group", "(b) + additive gap"),
             ("(c) + gap x phase group", "(a) + context")]
    cmp = pd.DataFrame([{"comparison": f"{n}  vs  {b}", **g16.boot_diff(P[b], P[n], y, groups, boot, seed)} for n, b in pairs])
    loc = pd.DataFrame({"x": des.d["x_oriented"], "abs_y": des.d["abs_y"], "pen": des.d["penalty"], "ch": pd.Categorical(des.d["channel"]).codes})
    ph = g4.oof_probs(loc, y, groups, 5)
    bench = {"logistic rich location AUC": float(roc_auc_score(y, P["loc only"])), "flexible HGB location AUC": float(roc_auc_score(y, ph))}
    return models, cmp, bench, P


# ---------------------------------------------------------------- 3. replication (pure helpers are selftested)
def replication_table(full, halves, lomo):
    """full: {key: est}; halves: {'A': {...}|None, 'B': ...}; lomo: {match: {...}|None}. Sign agreement and leverage."""
    rows = []
    for k, v in full.items():
        a = (halves.get("A") or {}).get(k, np.nan)
        b = (halves.get("B") or {}).get(k, np.nan)
        lv = {m: (e or {}).get(k, np.nan) for m, e in lomo.items()}
        arr = np.array([x for x in lv.values() if np.isfinite(x)], float)
        sg = np.sign(v)
        r = {"factor": k[0], "level": k[1], "kind": k[2], "full": v, "odd": a, "even": b,
             "halves_agree": bool(np.isfinite(a) and np.isfinite(b) and sg != 0 and np.sign(a) == sg and np.sign(b) == sg),
             "lomo_n": len(arr), "lomo_min": float(arr.min()) if len(arr) else np.nan, "lomo_max": float(arr.max()) if len(arr) else np.nan,
             "lomo_sign_flips": int((np.sign(arr) != sg).sum()) if len(arr) and sg != 0 else np.nan}
        dev = {m: abs(v - x) for m, x in lv.items() if np.isfinite(x)}
        if dev:
            m_star = max(dev, key=dev.get)
            r["max_leverage"], r["leverage_match"] = dev[m_star], m_star
            r["leverage_share"] = dev[m_star] / abs(v) if abs(v) >= 0.5 else np.nan   # share is meaningless near 0
        rows.append(r)
    return pd.DataFrame(rows)


def half_cell_rates(d, A, B, min_n=100):
    """Exposure rate by phase group x gap bin in odd vs even matches; cells with n >= min_n in both halves."""
    out = []
    for g in MAIN:
        for l in GAP5:
            m = ((d["phase"].map(g17.phase_group) == g) & (d["gap5"] == l)).to_numpy()
            ra = m & d["match_id"].isin(A).to_numpy()
            rb = m & d["match_id"].isin(B).to_numpy()
            if ra.sum() >= min_n and rb.sum() >= min_n:
                out.append({"pgroup": g, "gap_bin": l, "n_odd": int(ra.sum()), "n_even": int(rb.sum()),
                            "rate_odd": float(d.loc[ra, "y"].mean()), "rate_even": float(d.loc[rb, "y"].mean())})
    return pd.DataFrame(out, columns=["pgroup", "gap_bin", "n_odd", "n_even", "rate_odd", "rate_even"])


def run_replication(des, order):
    A, B = order[0::2], order[1::2]
    rows_of = lambda ms: np.where(np.isin(des.match, ms))[0]
    safe = lambda rows: _try(des, rows)
    full = des.estimates(np.arange(len(des.y)))
    halves = {"A": safe(rows_of(A)), "B": safe(rows_of(B))}
    lomo = {m: safe(np.where(des.match != m)[0]) for m in order}
    return replication_table(full, halves, lomo), A, B


def _try(des, rows):
    try:
        return des.estimates(rows)
    except Fail as e:
        print(f"   refit failed ({e.reason}: {e.detail}); estimates NaN for that split")
        return None


# ---------------------------------------------------------------- 4. clip export, 5. figure
def clip_table(pp, d, p_sit, p_geo, meta, groups_phase):
    keys = [c for c in ["match_id", "event_id", "period", "frame_start", "frame_end", "time_start", "minute_start", "second_start",
                        "player_id", "player_name", "team_id", "team_shortname", "x_start", "y_start"] if c in pp.columns]
    out = pp[keys].copy().reset_index(drop=True)
    out["def_team"] = g13.defending_team(pp["team_id"].astype("int64").reset_index(drop=True),
                                         pp["match_id"].astype("int64").reset_index(drop=True), meta)
    dims = g13.add_dims(pp)
    out["phase"] = dims["defensive phase"].reset_index(drop=True)
    out["pgroup"] = out["phase"].map(g17.phase_group)
    out["third"], out["channel"] = dims["third"].reset_index(drop=True), dims["channel"].reset_index(drop=True)
    out["state"], out["pressure"] = dims["defender score state"].reset_index(drop=True), dims["overall pressure"].reset_index(drop=True)
    gap = pd.to_numeric(pp[g17.GAP_COL], errors="coerce").reset_index(drop=True)
    out["gap"], out["gap_bin"] = gap, pd.cut(gap, GAP5_EDGES, right=False, labels=GAP5).astype(object)
    cnt = g4.as_num(pp[g17.EXPO_COL]).fillna(0).reset_index(drop=True)
    out["expo_count"], out["expo_flag"] = cnt, (cnt >= 1).astype(int)
    out["lead_to_shot"] = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy()
    for c in ("possession_epv_for_start", "possession_epv_delta_for"):
        if c in pp.columns:
            out[c] = pd.to_numeric(pp[c], errors="coerce").to_numpy()
    out["modelled"], out["p_expo_situation"], out["p_expo_geometry"] = False, np.nan, np.nan
    r = d["row"].to_numpy()
    out.loc[r, "modelled"] = True
    out.loc[r, "p_expo_situation"], out.loc[r, "p_expo_geometry"] = p_sit, p_geo
    out["excess_situation"], out["excess_geometry"] = out["expo_flag"] - out["p_expo_situation"], out["expo_flag"] - out["p_expo_geometry"]
    mod = out["modelled"]
    out["rank_excess_geometry_in_pgroup"] = np.nan
    out.loc[mod, "rank_excess_geometry_in_pgroup"] = out[mod].groupby("pgroup")["excess_geometry"].rank(ascending=False, method="first")
    out["shot_no_exposure"] = ((out["lead_to_shot"] == 1) & (out["expo_flag"] == 0)).astype(int)
    out["dead_ball_phase"] = out["phase"].astype(str).str.contains("set_play").astype(int)
    assert len(out) == len(pp) and out["modelled"].sum() == len(d), "export rows do not match"
    return out


def make_figure2(ame, half, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("   matplotlib not installed: figure 2 skipped")
        return None
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
    s = ame[ame["kind"] == "all"].reset_index(drop=True)
    ov = ame[ame["kind"] == "overlap"].set_index(["factor", "level"])["ame"]
    ys = np.arange(len(s))[::-1]
    for y, r in zip(ys, s.itertuples()):
        a1.errorbar(r.ame, y, xerr=[[r.ame - r.lo], [r.hi - r.ame]] if np.isfinite(r.lo) else None, fmt="o", ms=4, color="C0", capsize=2)
        o = ov.get((r.factor, r.level), np.nan)
        if np.isfinite(o):
            a1.plot(o, y, "o", mfc="none", color="C1", ms=6)
    a1.axvline(0, color="grey", lw=0.8)
    a1.set_yticks(ys)
    a1.set_yticklabels([f"{r.factor}: {r.level}" for r in s.itertuples()], fontsize=7)
    a1.set_xlabel("AME on exposure >= 1 (pp) vs reference level; filled = whole sample (95% CI over matches), hollow = overlap rows")
    a1.xaxis.label.set_size(7)
    if len(half):
        for g, c in zip(MAIN, ("C0", "C1", "C2")):
            h = half[half["pgroup"] == g]
            a2.scatter(h["rate_odd"] * 100, h["rate_even"] * 100, label=g, color=c, s=25)
        hi = max(half[["rate_odd", "rate_even"]].to_numpy().max() * 100 * 1.1, 1)
        a2.plot([0, hi], [0, hi], color="grey", lw=0.8)
        r_ = np.corrcoef(half["rate_odd"], half["rate_even"])[0, 1] if len(half) > 2 else np.nan
        a2.set_title(f"cell exposure rates, odd vs even matches (r = {r_:.2f}, {len(half)} cells n>=100 in both)", fontsize=8)
        a2.legend(fontsize=8)
    a2.set_xlabel("odd matches (%)")
    a2.set_ylabel("even matches (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- orchestration
def fmt(v, lo, hi):
    return "" if not np.isfinite(v) else (f"{v:+.1f}" if not np.isfinite(lo) else f"{v:+.1f} ({lo:+.1f},{hi:+.1f})")


def analyse(ev, meta, order, boot, gain_boot, seed, res, c=C_MODEL, fig=True):
    res.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique, "possession keys not unique even with match_id"
    assert set(order) == set(pp["match_id"].unique()), "match order does not cover the matches in the events"
    print(f"{pp['match_id'].nunique()} matches, {len(pp)} possessions; sample pids {pp['pid'].head(3).tolist()}")
    X, E = r5.build(pp)
    assert {"x_oriented", "penalty_area_start"} <= set(X.columns), "location features missing"
    shot = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy()
    cnt = g4.as_num(pp[g17.EXPO_COL]).fillna(0)
    gap = pd.to_numeric(pp[g17.GAP_COL], errors="coerce")
    dims = g13.add_dims(pp)
    d, notes = prepare(pp, X, dims, cnt, shot, gap)
    print(f"modelled rows {len(d)} of {len(pp)}; exposure rate {d['y'].mean():.3f}; excluded levels (factor, level, rows, events):")
    for n_ in sorted(set(notes), key=str):
        print("   ", n_)
    des = Design(d, c)
    print("levels (reference first):", {f: l for f, l in des.levels.items() if f != "channel"})
    print("interaction cells kept (phase group, gap):", des.int_cells, "; dropped (group, gap, rows, events):", des.int_notes)
    print("matrix columns:", des.X.shape[1])
    out = {"design": des}

    # 1. comparison
    models, cmp, bench, P = compare_specs(des, gain_boot, seed)
    print(f"\n1. Out-of-fold models for exposure >= 1 (GroupKFold by match, C={g16.C_OOF}); negative dLogLoss = second model better\n",
          models.round(4).to_string(index=False))
    print("\n   paired bootstrap over matches:\n", cmp.round(4).to_string(index=False))
    print(f"   location adequacy: {bench} (a clear gap means residual location confounding)")
    models.to_csv(res / "gap_model_oof_models.csv", index=False)
    cmp.to_csv(res / "gap_model_oof_comparisons.csv", index=False)
    out["oof"] = (models, cmp)

    # 2. conditional effects
    masks, diag = des.overlap_masks()
    print("\n2a. Overlap diagnostics (propensity of level vs reference given location + other factors; overlap = propensity in "
          f"{TRIM}; extreme < 1e-4, near-deterministic < 0.01 or > 0.99):\n", diag.round(3).to_string(index=False))
    full_coef, full_b = des._fit(np.arange(len(des.y)))
    pt = des.ames(np.arange(len(des.y)), full_coef, full_b, masks)
    print(f"bootstrapping {boot} match draws ...")
    ok, fails = des.boot(masks, boot, seed)
    print(f"ok draws {len(ok)} of {boot}; failures by reason: {fails['reason'].value_counts().to_dict() if len(fails) else 'none'}")
    if len(ok) < (1 - g14.FAIL_WARN) * boot:
        print(f"WARNING: more than {g14.FAIL_WARN:.0%} of draws failed; intervals unreliable.")
    rows = []
    for k, v in pt.items():
        arr = np.array([x[k] for x in ok if k in x], float) if ok else np.array([])
        lo, hi = Boot.ci(arr)
        rows.append({"factor": k[0], "level": k[1], "kind": k[2], "ame": v, "lo": lo, "hi": hi, "boot_ok": len(ok)})
    ame = pd.DataFrame(rows)
    ame.to_csv(res / "gap_model_ame.csv", index=False)
    diag.to_csv(res / "gap_model_overlap.csv", index=False)
    fails.to_csv(res / "gap_model_failures.csv", index=False)
    wide = ame.pivot_table(index=["factor", "level"], columns="kind", values=["ame", "lo", "hi"], aggfunc="first", sort=False)
    for f in FACT:
        lv = des.levels[f][1:]
        show = []
        for l in lv:
            g = lambda kind: fmt(*(wide.loc[(f, l), (c_, kind)] if (f, l) in wide.index and (c_, kind) in wide.columns else np.nan
                                   for c_ in ("ame", "lo", "hi")))
            dg = diag[(diag.factor == f) & (diag.level == l)].iloc[0]
            row = {"level": l, "n": dg["n_level"], "kept lvl/ref": f"{dg['kept_level']:.0%}/{dg['kept_ref']:.0%}",
                   "prop AUC": round(dg["prop_auc"], 2), "extreme": round(dg["extreme"], 3), "near-det": round(dg["near_deterministic"], 3),
                   "AME whole": g("all"), "AME pair": g("pair"), "AME overlap": g("overlap")}
            if f == "gap5":
                for gname in MAIN:
                    row["whole in " + gname] = g("grp:" + gname)
            show.append(row)
        print(f"\n== {f} vs reference '{des.levels[f][0]}' (AME pp; conditional association, not causal) ==\n", pd.DataFrame(show).to_string(index=False))
    out["ame"] = ame

    # 3. replication
    print("\n3. Replication (odd/even by match date, leave-one-match-out); refits on each split")
    rep, A, B = run_replication(des, order)
    rep.to_csv(res / "gap_model_replication.csv", index=False)
    pd.set_option("display.max_rows", 200)
    sh = rep.copy()
    for c_ in ("full", "odd", "even", "lomo_min", "lomo_max", "max_leverage"):
        sh[c_] = sh[c_].round(1)
    sh["leverage_share"] = sh["leverage_share"].round(2)
    print("   odd matches:", len(A), "even matches:", len(B), "(teams appear in both halves)\n",
          sh[["factor", "level", "kind", "full", "odd", "even", "halves_agree", "lomo_min", "lomo_max", "lomo_sign_flips",
              "max_leverage", "leverage_match", "leverage_share"]].to_string(index=False))
    print(f"   whole-sample estimates with sign agreement in both halves: {int(rep['halves_agree'].sum())} of {len(rep)}; "
          f"with at least one LOMO sign flip: {int((rep['lomo_sign_flips'] > 0).sum())}")
    half = half_cell_rates(d, A, B)
    if len(half) > 2:
        print(f"   cell exposure rates odd vs even: {len(half)} cells, r = {np.corrcoef(half['rate_odd'], half['rate_even'])[0, 1]:.2f}")
    half.to_csv(res / "gap_model_half_cells.csv", index=False)
    out["rep"] = rep

    # 4. export
    clips = clip_table(pp, d, P["(a) + context"], P["(c) + gap x phase group"], meta, None)
    clips.to_csv(res / "clip_candidates_scored.csv", index=False)
    mod = clips[clips["modelled"]]
    print(f"\n4. clip_candidates_scored.csv: {len(clips)} possessions, {int(clips['modelled'].sum())} modelled; exposed {int(mod['expo_flag'].sum())}; "
          f"shots with exposure 0: {int(clips['shot_no_exposure'].sum())} (modelled {int(mod['shot_no_exposure'].sum())})")
    print("   mean p_expo_situation / geometry among exposed:", round(mod.loc[mod.expo_flag == 1, "p_expo_situation"].mean(), 3), "/",
          round(mod.loc[mod.expo_flag == 1, "p_expo_geometry"].mean(), 3), "; among not exposed:",
          round(mod.loc[mod.expo_flag == 0, "p_expo_situation"].mean(), 3), "/", round(mod.loc[mod.expo_flag == 0, "p_expo_geometry"].mean(), 3))
    out["clips"] = clips

    # 5. figure
    if fig:
        sel = ame[ame["kind"].isin(["all", "overlap"])]
        p = make_figure2(sel, half, res / "gap_model_fig2.png")
        print(f"   figure 2 written: {p}" if p else "")
    print(f"\nwritten to {res}: gap_model_*.csv, clip_candidates_scored.csv")
    return out


def run(a):
    from defvuln.data import fetch
    index = json.load(open(fetch("matches.json")))
    meta = {m["id"]: (m["home_team"]["id"], m["away_team"]["id"]) for m in index}
    order = [m["id"] for m in sorted(index, key=lambda m: m["date_time"])]
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in index],
                   ignore_index=True)
    print(f"{len(index)} matches, {len(ev)} events; match order by date_time: {order[:4]} ...")
    analyse(ev, meta, order, a.boot, a.gain_boot, a.seed, RES, a.c, fig=not a.no_fig)


# ---------------------------------------------------------------- selftest (simulated / fake events only)
def _sim(M=20, per=2000, seed=11):
    rng = np.random.default_rng(seed)
    n = M * per
    d = pd.DataFrame({"match_id": np.repeat(np.arange(M), per)})
    d["phase"] = rng.choice(["medium_block", "defending_transition", "chaotic", "defending_set_play"], n, p=[.55, .2, .2, .05]).astype(object)
    d["x_oriented"] = rng.uniform(-45, 45, n)
    d["abs_y"] = rng.uniform(0, 34, n)
    d["penalty"] = ((d["x_oriented"] > 36) & (rng.random(n) < .4)).astype(float)
    d["channel"] = rng.choice(["c0", "c1", "c2"], n).astype(object)
    d["state"] = rng.choice(["level", "lead", "trail"], n, p=[.5, .25, .25]).astype(object)
    d["pressure"] = rng.choice(["p0", "p1", "missing"], n, p=[.5, .4, .1]).astype(object)
    d["gap"] = np.clip(22 - 0.15 * d["x_oriented"] + rng.normal(0, 10, n), -4, 60)
    d["gap5"] = pd.cut(d["gap"], GAP5_EDGES, right=False, labels=GAP5).astype(object)
    main5 = {"<5 m": .9, "5-10": .6, "10-20": .3, "20-30": 0.0, "30+ m": -.3}
    inter = {"medium_block": {"<10": 0, "10-20": 0, "20+": 0}, "defending_transition": {"<10": 0, "10-20": .2, "20+": .5},
             "chaotic": {"<10": 0, "10-20": .4, "20+": .7}, "defending_set_play": {"<10": 0, "10-20": 0, "20+": 0}}
    gt = lambda g5, ph: main5[g5] + inter[ph][G5TO3[g5]]
    base = (-2.8 + 0.02 * d["x_oriented"] + 0.4 * d["penalty"] + d["channel"].map({"c0": 0, "c1": .2, "c2": -.2})
            + d["phase"].map({"medium_block": 0, "defending_transition": .8, "chaotic": -.6, "defending_set_play": .3})
            + d["state"].map({"level": 0, "lead": .1, "trail": .5}) + d["pressure"].map({"p0": 0, "p1": .4, "missing": .2})).to_numpy()
    eta = base + np.array([gt(g5, ph) for g5, ph in zip(d["gap5"], d["phase"])])
    d["y"] = (rng.random(n) < sigmoid(eta)).astype(int)
    d["shot"] = 0
    d["row"] = np.arange(n)
    return d, base, gt


def selftest():
    # 1. prune_levels
    q = pd.DataFrame({"f": ["a"] * 200 + ["b"] * 200 + ["z"] * 100 + ["r"] * 30, "y": [0] * 100 + [1] * 100 + [0] * 100 + [1] * 100 + [0] * 100 + [1] * 5 + [0] * 25})
    kept, notes = prune_levels(q, ["f"])
    assert set(kept["f"]) == {"a", "b"} and {n[1] for n in notes} == {"z", "r"}, notes   # z: zero events, r: 30 rows
    # 2. replication_table by hand
    full = {("f", "L", "all"): 4.0, ("f", "M", "all"): -2.0}
    halves = {"A": {("f", "L", "all"): 3.0, ("f", "M", "all"): 1.0}, "B": {("f", "L", "all"): 5.0, ("f", "M", "all"): -3.0}}
    lomo = {1: {("f", "L", "all"): 4.5, ("f", "M", "all"): -2.0}, 2: {("f", "L", "all"): 1.0, ("f", "M", "all"): -2.5}, 3: None}
    rt = replication_table(full, halves, lomo).set_index("level")
    assert bool(rt.loc["L", "halves_agree"]) and not bool(rt.loc["M", "halves_agree"])
    assert rt.loc["L", "max_leverage"] == 3.0 and rt.loc["L", "leverage_match"] == 2 and abs(rt.loc["L", "leverage_share"] - .75) < 1e-12
    assert rt.loc["L", "lomo_sign_flips"] == 0 and rt.loc["L", "lomo_n"] == 2 and rt.loc["M", "lomo_max"] == -2.0
    # 3. Design: AMEs against the planted truth (counterfactual with the true logit), by phase group
    d, base, gt = _sim()
    d, notes = prune_levels(d, ["phase", "state", "pressure", "gap5", "channel"])
    assert len(d) == len(base), f"simulation should keep all rows: {notes}"
    des = Design(d, c=10.0)
    assert len(des.int_cells) == 4 and not des.int_notes, (des.int_cells, des.int_notes)
    masks, diag = des.overlap_masks()
    idx = np.arange(len(des.y))
    coef, b = des._fit(idx)
    pt = des.ames(idx, coef, b, masks)
    ref = des.levels["gap5"][0]
    ph, g5 = d["phase"].to_numpy(), d["gap5"].to_numpy()
    gterm = lambda lev, i: gt(lev, ph[i])
    z0 = base
    for lev in des.levels["gap5"][1:]:
        for g in ("block", "transition", "chaotic"):
            m = np.where(des.pg == g)[0]
            diff = sigmoid(z0[m] + np.array([gterm(lev, i) for i in m])) - sigmoid(z0[m] + np.array([gterm(ref, i) for i in m]))
            want, got = diff.mean() * 100, pt[("gap5", lev, "grp:" + g)]
            assert abs(want - got) < 1.5, (lev, g, want, got)
    st = d["state"].map({"level": 0.0, "lead": .1, "trail": .5}).to_numpy()
    z_other = base - st + np.array([gt(g5_, p_) for g5_, p_ in zip(g5, ph)])
    refs = des.levels["state"][0]
    eff = {"level": 0.0, "lead": .1, "trail": .5}
    want_trail = (sigmoid(z_other + eff["trail"]) - sigmoid(z_other + eff[refs])).mean() * 100
    assert abs(want_trail - pt[("state", "trail", "all")]) < 1.5, (want_trail, pt[("state", "trail", "all")])
    # overlap bookkeeping and observed contrast by hand
    assert ((diag["kept_level"] >= 0) & (diag["kept_level"] <= 1)).all() and (diag["prop_auc"] > 0.5).all()
    oc = des.obs_contrasts(idx)
    g_ = des.gapv[des.pg == "block"]
    yb = des.y[des.pg == "block"]
    assert abs(oc[("observed", "block: exposure rate gap<10 m minus gap 20+ m", "pp")] - (yb[g_ < 10].mean() - yb[g_ >= 20].mean()) * 100) < 1e-9
    # 4. bootstrap with logged failures: a level that lives in match 0 only must fail the draws without match 0
    d2 = d.copy()
    d2.loc[np.where(d2["match_id"] == 0)[0][:200], "state"] = "special"
    d2.loc[d2["state"] == "special", "y"] = (np.arange((d2["state"] == "special").sum()) % 4 == 0).astype(int)
    d2, _ = prune_levels(d2, ["phase", "state", "pressure", "gap5", "channel"])
    des2 = Design(d2, c=10.0)
    ok, fails = des2.boot(des2.overlap_masks()[0], 25, 1, verbose=False)
    assert len(fails) > 0 and (fails["reason"] == "level absent").any() and len(ok) > 0, fails["reason"].value_counts().to_dict()
    # 5. replication run on the simulation: planted effects replicate, LOMO runs
    order = list(range(20))
    rep, A, B = run_replication(des, order)
    r_ = rep.set_index(["factor", "level", "kind"])
    assert r_.loc[("gap5", "<5 m", "all"), "halves_agree"] and r_.loc[("gap5", "<5 m", "all"), "lomo_sign_flips"] == 0
    print(f"selftest part 1 ok (prune, replication by hand, planted gap x phase-group AMEs recovered within 1.5 pp, state AME, overlap, "
          f"{len(fails)} logged failures, odd/even + LOMO on simulation)")
    # 6. end to end on FAKE events
    ev = g17.fake_events(M=10, per=900, n_opt=50, seed=3)
    pos = ev["event_type"] == "player_possession"
    ev.loc[pos, "period"] = 1
    ev.loc[pos, "frame_start"] = np.arange(int(pos.sum()))
    ev.loc[pos, "player_id"] = 7
    meta = {m: (1, 2) for m in ev["match_id"].unique()}
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp)
        out = analyse(ev, meta, sorted(meta), boot=15, gain_boot=15, seed=1, res=res, fig=True)
        cl = out["clips"]
        assert cl["modelled"].sum() > 0.7 * len(cl) and (cl.loc[~cl["modelled"], "p_expo_geometry"].isna()).all()
        mod = cl[cl["modelled"]]
        assert mod.loc[mod.expo_flag == 1, "p_expo_geometry"].mean() > mod.loc[mod.expo_flag == 0, "p_expo_geometry"].mean()
        assert {"p_expo_situation", "p_expo_geometry", "shot_no_exposure", "def_team", "frame_start", "player_id"} <= set(cl.columns)
        ame = out["ame"].set_index(["factor", "level", "kind"])
        assert ame.loc[("gap5", "<5 m", "all"), "ame"] > 0, "planted: exposure higher at small gaps"
        assert (res / "clip_candidates_scored.csv").exists() and (res / "gap_model_fig2.png").exists()
    print("selftest ok: part 2 end-to-end on FAKE events (all parts, files written). No real data was used.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--boot", type=int, default=1000, help="match-bootstrap draws for the conditional effects")
    ap.add_argument("--gain-boot", dest="gain_boot", type=int, default=300, help="draws for the out-of-fold comparisons")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--c", type=float, default=C_MODEL, help="inverse L2 strength of the main model")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
