"""Exposure -> shot bridge: is the 'dangerous' label geometric, how much shot excess does exposure carry, what does gap add.

    python scripts/17_exposure_shot_bridge.py --selftest              # mechanics on simulated / fake-event data only
    python scripts/17_exposure_shot_bridge.py                         # real data; writes results/bridge_*.csv and a figure
    python scripts/17_exposure_shot_bridge.py --parts ae --boot 500   # subset of parts, fewer bootstrap draws

Parts (all events only; tracking is not used):
 A. PROVENANCE PROBE on passing_option rows. Option gap = last_defensive_line_x_start - x_start of the option's own row (the
    identity with delta_to_last_defensive_line_start is CHECKED first and the script stops if it does not hold). Reports the
    dangerous / dangerous-not-difficult rate by gap bin, the largest jump between adjacent 2 m bins, and out-of-fold (by match)
    AUC of 'dangerous' from: a one-split stump on gap, a flexible model on gap, location (x, |y|), location + gap. A label that is
    a geometric threshold shows a stump AUC close to the flexible AUC and a visible step. A high AUC from location + gap alone
    says the label is mostly geometry, not that it is meaningless: SkillCorner's xthreat/danger model is itself positional.
 B. SHOT-EXCESS ACCOUNTING per situation cell (cells and labels from script 13). Descriptive, NOT mediation (exposure is
    contemporaneous, lead_to_shot labels whole sequences, exposure and phase come from the same tracking). For each cell:
      shot rate - league rate = (location-expected - league) + (location+exposure-expected - location-expected) + remaining
    Expectations are out-of-fold by match, from location (r5.LOC) and then location + the five exposure counts (no phase types:
    they nearly encode the outcome). Bootstrap over matches for every piece. The expectation models' own error is not propagated.
    Shares are given only where |total| >= 1 pp and its CI excludes 0 (ratios of small numbers are unstable).
 C. GAP FOR SHOTS. Does gap (delta_to_last_defensive_line_start) add out-of-fold AUC for lead_to_shot beyond context + exposure?
    Also: does it replace line height, and how much of the exposure gain survives once gap is in the baseline? By 16, height +
    gap + x_start is about 52.5, so a gain from gap over a baseline that has height and x can only be re-parametrisation.
 D. EPV ECHO (secondary; possession_epv_* are SkillCorner model outputs from the same tracking, NOT independent validation).
    Per column: coverage, mean by exposure count, out-of-fold R2 from context vs context + exposure (paired bootstrap), and
    AUC gains for lead_to_shot with EPV at possession start in the baseline.
 E. GAP CURVES (candidate Figure 1). Exposure rate and shot rate by carrier-to-last-line gap bin (fixed metre edges), within x-thirds
    and phase groups, bootstrap over matches. Cells below 100 possessions or 8 matches are SMALL and get no interval or point in the
    figure. Also per stratum: rate at the largest-gap non-small bin minus the smallest-gap one, with CI.
Rules of thumb (0.02 AUC, 1 pp, n >= 100) are not thresholds. Many contrasts are reported; some CIs exclude 0 by chance.
Phase groups are matched by SUBSTRING on the label text (low_block / medium_block -> block; transition / quick_break ->
transition; chaotic -> chaotic; everything else -> other); the mapping is printed and the script stops if block or transition is empty.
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
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


g13 = _load("sit13", "13_situation_table.py")
r5 = _load("rob05", "05_robustness.py")
g4 = r5.g4
RES = ROOT / "results"
EXPO_COL, GAP_COL, LX_COL = g13.EXPO_COL, "delta_to_last_defensive_line_start", "last_defensive_line_x_start"
EPV_COLS = ["possession_epv_for_start", "possession_epv_for_end", "possession_epv_total", "possession_epv_delta_for"]
GAP_EDGES = [-np.inf, 5, 10, 20, 30, 40, np.inf]
GAP_LABELS = ["<5 m", "5-10", "10-20", "20-30", "30-40", "40+ m"]
FINE_EDGES = np.r_[-np.inf, np.arange(-10, 50.1, 2.0), np.inf]
MAIN_GROUPS = ["block", "transition", "chaotic"]
MIN_N, MIN_M, MIN_EFFECT = 100, 8, 0.01


# ---------------------------------------------------------------- bootstrap helper (shared draws, over matches)
class Boot:
    def __init__(self, match_ids, boot, seed):
        mid = np.asarray(match_ids)
        self.ms = np.unique(mid)
        self.M = len(self.ms)
        self.mi = np.searchsorted(self.ms, mid)
        self.boot = boot
        if boot > 0:
            draws = np.random.default_rng(seed).integers(0, self.M, size=(boot, self.M))
            self.W = np.stack([np.bincount(r, minlength=self.M) for r in draws]).astype(float)
        else:
            self.W = np.ones((1, self.M))

    def per_match(self, v, mask=None):
        v = np.asarray(v, float)
        if mask is None:
            return np.bincount(self.mi, weights=v, minlength=self.M)
        return np.bincount(self.mi[mask], weights=v[mask], minlength=self.M)

    @staticmethod
    def ci(x, enough=20):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) > enough else (np.nan, np.nan)

    def ratio(self, num, den):
        """per-match numerator / denominator arrays -> (point, lo, hi)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            pt = num.sum() / den.sum() if den.sum() > 0 else np.nan
            return (pt, *self.ci((self.W @ num) / (self.W @ den)))


def pp_(v, lo, hi, d=1):
    """percentage-point string from fractions."""
    if not np.isfinite(v):
        return ""
    return f"{v * 100:+.{d}f}" if not np.isfinite(lo) else f"{v * 100:+.{d}f} ({lo * 100:+.{d}f},{hi * 100:+.{d}f})"


def pct_(v, lo, hi, d=1):
    if not np.isfinite(v):
        return ""
    return f"{v * 100:.{d}f}" if not np.isfinite(lo) else f"{v * 100:.{d}f} ({lo * 100:.{d}f},{hi * 100:.{d}f})"


# ---------------------------------------------------------------- A. provenance probe
def option_table(ev):
    po = ev[ev["event_type"] == "passing_option"]
    need = ["match_id", "x_start", "y_start", LX_COL, GAP_COL, "dangerous", "difficult_pass_target", "xthreat"]
    miss = [c for c in need if c not in po.columns]
    assert not miss, f"passing_option columns missing: {miss}"
    num = lambda c: pd.to_numeric(po[c], errors="coerce").to_numpy()
    d = pd.DataFrame({"match_id": po["match_id"].to_numpy(), "x": num("x_start"), "abs_y": np.abs(num("y_start")),
                      "lx": num(LX_COL), "dl": num(GAP_COL), "xthreat": num("xthreat"),
                      "dang_raw": po["dangerous"].notna().to_numpy(),
                      "dang": g4.is_true(po["dangerous"]).to_numpy(), "diff": g4.is_true(po["difficult_pass_target"]).to_numpy()})
    print(f"A. passing_option rows {len(d)}; dangerous label non-null {d['dang_raw'].mean():.1%}; sample match ids {d['match_id'].head(2).tolist()}")
    assert len(d) > 1000, "too few passing_option rows"
    assert d["dang_raw"].mean() > 0.9, "dangerous label mostly missing on passing_option rows"
    d = d[d["dang_raw"]].copy()
    d["gap"] = d["lx"] - d["x"]
    ok = d[["gap", "dl"]].notna().all(axis=1)
    cands = {"line_x - x_start": d["gap"], "x_start - line_x": -d["gap"], "|line_x - x_start|": d["gap"].abs()}
    sh = {k: float(((d.loc[ok, "dl"] - v[ok]).abs() < 0.5).mean()) for k, v in cands.items()}
    print("   identity of delta_to_last_defensive_line_start on option rows (within 0.5 m):", {k: round(v, 4) for k, v in sh.items()})
    if sh["line_x - x_start"] < 0.9:
        raise SystemExit("STOP: delta on passing_option rows is not line_x - x_start (the option's own position); "
                         "inspect the column definition before reading the probe.")
    d = d[d[["gap", "x", "abs_y"]].notna().all(axis=1)].reset_index(drop=True)
    d["dnd"] = d["dang"] & ~d["diff"]
    print(f"   rows used {len(d)}; dangerous {d['dang'].mean():.3f}, dangerous-not-difficult {d['dnd'].mean():.3f}; "
          f"option gap quantiles 0/5/50/95/100%: {np.round(d['gap'].quantile([0, .05, .5, .95, 1]).to_numpy(), 1).tolist()}")
    return d


def option_bins(d, edges, B):
    cut = pd.cut(d["gap"], edges, right=False)
    rows = []
    for iv in cut.cat.categories:
        m = (cut == iv).to_numpy()
        n = B.per_match(np.ones(len(d)), m)
        if n.sum() == 0:
            continue
        r = {"bin": str(iv), "gap_lo": iv.left, "n": int(n.sum()), "matches": int((n > 0).sum())}
        for name in ("dang", "dnd", "diff"):
            r[name], r[name + "_lo"], r[name + "_hi"] = B.ratio(B.per_match(d[name].to_numpy(float), m), n)
        r["xthreat_mean"] = float(d.loc[m, "xthreat"].mean())
        rows.append(r)
    return pd.DataFrame(rows)


def probe_aucs(d, folds=5):
    """OOF (by match) AUC of 'dangerous' from stump(gap), flexible(gap), flexible(location), flexible(location+gap)."""
    y, groups = d["dang"].astype(int).to_numpy(), d["match_id"].to_numpy()

    def oof(cols, kind):
        X, p = d[cols].to_numpy(float), np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
            m = (DecisionTreeClassifier(max_depth=1, min_samples_leaf=50, random_state=0) if kind == "stump" else
                 HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0))
            m.fit(X[tr], y[tr])
            p[te] = m.predict_proba(X[te])[:, 1]
        return float(roc_auc_score(y, p))
    out = {"stump on gap": oof(["gap"], "stump"), "flexible on gap": oof(["gap"], "hgb"),
           "flexible on location (x, |y|)": oof(["x", "abs_y"], "hgb"), "flexible on location + gap": oof(["x", "abs_y", "gap"], "hgb")}
    thr = DecisionTreeClassifier(max_depth=1, min_samples_leaf=50, random_state=0).fit(d[["gap"]].to_numpy(float), y).tree_.threshold[0]
    out["stump_threshold_m"] = float(thr)
    return out


def part_a(ev, B_boot, seed, res):
    d = option_table(ev)
    B = Boot(d["match_id"], B_boot, seed)
    coarse = option_bins(d, [-np.inf, 0, 5, 10, 20, 30, 40, np.inf], B)
    fine = option_bins(d, FINE_EDGES, B)
    show = lambda t: pd.DataFrame({"gap bin (m)": t["bin"], "n": t["n"], "matches": t["matches"],
                                   "dangerous %": [pct_(*r) for r in zip(t["dang"], t["dang_lo"], t["dang_hi"])],
                                   "danger & easy %": [pct_(*r) for r in zip(t["dnd"], t["dnd_lo"], t["dnd_hi"])],
                                   "difficult %": [pct_(*r) for r in zip(t["diff"], t["diff_lo"], t["diff_hi"])],
                                   "mean xthreat": t["xthreat_mean"].round(4)}).to_string(index=False)
    print("\n   Option gap = last line x - option x (positive: the option is behind the last line; negative: beyond it)\n", show(coarse))
    big = fine[fine["n"] >= 100].reset_index(drop=True)
    jumps = big["dang"].diff().abs().to_numpy()
    k = int(np.nanargmax(jumps))
    print(f"\n   2 m bins with n >= 100: {len(big)}; largest jump in dangerous rate between adjacent bins: {jumps[k] * 100:.1f} pp "
          f"({big.loc[k - 1, 'bin']} -> {big.loc[k, 'bin']}, n {big.loc[k - 1, 'n']} / {big.loc[k, 'n']}); median adjacent jump {np.nanmedian(jumps) * 100:.1f} pp")
    au = probe_aucs(d)
    print("\n   OOF AUC for 'dangerous' (GroupKFold by match):")
    for kk, v in au.items():
        if kk != "stump_threshold_m":
            print(f"     {kk:32s} {v:.3f}")
    gap_step = au["flexible on gap"] - au["stump on gap"]
    print(f"   stump threshold {au['stump_threshold_m']:.1f} m; flexible minus stump AUC on gap {gap_step:+.3f}. Rule of thumb, not a verdict: "
          f"{'step-like (stump within 0.02 of flexible and gap alone >= 0.85)' if gap_step < 0.02 and au['stump on gap'] >= 0.85 else 'not a pure geometric step on gap alone'}; "
          f"location + gap AUC {au['flexible on location + gap']:.3f} (near 1 would mean the label is almost fully positional).")
    coarse.to_csv(res / "bridge_option_gap_bins.csv", index=False)
    fine.to_csv(res / "bridge_option_gap_bins_fine.csv", index=False)
    pd.DataFrame([{"model": k, "auc": v} for k, v in au.items()]).to_csv(res / "bridge_option_probe_auc.csv", index=False)
    return {"coarse": coarse, "fine": fine, "auc": au, "jump_pp": float(jumps[k] * 100)}


# ---------------------------------------------------------------- B. shot-excess accounting
def decompose(df, dims, B, min_n=MIN_N, min_m=MIN_M, min_eff=MIN_EFFECT):
    need = {"match_id", "shot", "p_loc", "p_both"}
    assert need <= set(df.columns), f"missing columns {need - set(df.columns)}"
    assert np.isfinite(df[["p_loc", "p_both"]].to_numpy()).all(), "non-finite expectations"
    shot, pl, pb = (df[c].to_numpy(float) for c in ("shot", "p_loc", "p_both"))
    one = np.ones(len(df))
    Ln, Ls = B.per_match(one), B.per_match(shot)
    lg = Ls.sum() / Ln.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        lg_b = (B.W @ Ls) / (B.W @ Ln)
    rows = []
    for dim, s in dims.items():
        s = s.reset_index(drop=True)
        assert len(s) == len(df), f"dimension {dim}: length mismatch"
        for cell in sorted(s.dropna().unique(), key=str):
            mask = s.eq(cell).to_numpy(bool)
            n, so, l_, b_ = (B.per_match(v, mask) for v in (one, shot, pl, pb))
            N = n.sum()
            obs, loc, both = so.sum() / N, l_.sum() / N, b_.sum() / N
            pieces = {"total": obs - lg, "by_location": loc - lg, "by_exposure": both - loc, "remaining": obs - both}
            with np.errstate(divide="ignore", invalid="ignore"):
                Wn = B.W @ n
                ob, lb, bb = (B.W @ so) / Wn, (B.W @ l_) / Wn, (B.W @ b_) / Wn
            bp = {"total": ob - lg_b, "by_location": lb - lg_b, "by_exposure": bb - lb, "remaining": ob - bb}
            r = {"dimension": dim, "cell": cell, "n": int(N), "matches": int((n > 0).sum()), "shot_rate": obs, "league_shot": lg,
                 "loc_expected": loc, "loc_expo_expected": both}
            for k, v in pieces.items():
                r[k] = v
                r[k + "_lo"], r[k + "_hi"] = B.ci(bp[k])
            r["small"] = bool(N < min_n or r["matches"] < min_m)
            ok = abs(r["total"]) >= min_eff and np.isfinite(r["total_lo"]) and (r["total_lo"] > 0 or r["total_hi"] < 0)
            for k in ("by_location", "by_exposure", "remaining"):
                r["share_" + k] = r[k] / r["total"] if ok else np.nan
            rows.append(r)
    t = pd.DataFrame(rows)
    assert np.allclose(t["total"], t["by_location"] + t["by_exposure"] + t["remaining"]), "decomposition does not add up"
    return t


def part_b(pp, X, E, dims, shot, groups, B_boot, seed, res):
    loc = [c for c in r5.LOC if c in X.columns]
    assert loc, "no location features"
    p_loc = g4.oof_probs(X[loc], shot, groups, 5)
    p_both = g4.oof_probs(pd.concat([X[loc], E], axis=1), shot, groups, 5)
    from sklearn.metrics import log_loss
    print(f"\nB. Expectations for lead_to_shot (OOF by match; shot rate {shot.mean():.4f}; features {loc} [+ {list(E.columns)}])")
    for nm, p in (("location", p_loc), ("location + exposure", p_both)):
        print(f"   {nm:20s} mean p {p.mean():.4f}, AUC {roc_auc_score(shot, p):.3f}, logloss {log_loss(shot, p):.4f}")
    B = Boot(groups, B_boot, seed)
    df = pd.DataFrame({"match_id": groups, "shot": shot, "p_loc": p_loc, "p_both": p_both})
    t = decompose(df, dims, B)
    t.to_csv(res / "bridge_shot_decomposition.csv", index=False)
    for dim, g in t.groupby("dimension", sort=False):
        v = pd.DataFrame({"cell": g["cell"], "n": g["n"], "shot %": (g["shot_rate"] * 100).round(1),
                          "total pp": [pp_(*r) for r in zip(g["total"], g["total_lo"], g["total_hi"])],
                          "by location": [pp_(*r) for r in zip(g["by_location"], g["by_location_lo"], g["by_location_hi"])],
                          "by exposure": [pp_(*r) for r in zip(g["by_exposure"], g["by_exposure_lo"], g["by_exposure_hi"])],
                          "remaining": [pp_(*r) for r in zip(g["remaining"], g["remaining_lo"], g["remaining_hi"])],
                          "share loc/expo/rem": [("" if not np.isfinite(a) else f"{a:.2f}/{b:.2f}/{c:.2f}") for a, b, c in
                                                 zip(g["share_by_location"], g["share_by_exposure"], g["share_remaining"])],
                          "small": g["small"].map({True: "SMALL", False: ""})})
        print(f"\n== {dim} (league shot rate {g['league_shot'].iloc[0] * 100:.1f}%; pieces in pp) ==\n", v.to_string(index=False))
    use = t[~t["small"] & t["share_remaining"].notna() & ~t["dimension"].isin(g13.LOCATION_DIMS)]
    if len(use):
        print(f"\n   {len(use)} non-small, non-location cells with a defined share: median share explained by location {use['share_by_location'].median():.2f}, "
              f"by exposure {use['share_by_exposure'].median():.2f}, remaining {use['share_remaining'].median():.2f} "
              "(shares can leave [0,1] when pieces have opposite signs; read the pp columns).")
    else:
        print("\n   no non-small, non-location cell has |total| >= 1 pp with a CI excluding 0: shares not defined.")
    return {"table": t, "p_loc": p_loc, "p_both": p_both}


# ---------------------------------------------------------------- C. gap for shots
def part_c(pp, X, E, gap, shot, groups, gain_boot, res, check_ref=True):
    Xn = X[[c for c in X.columns if c not in r5.PHASE]]
    Xh = Xn.drop(columns=["last_defensive_line_height_start"])
    G = pd.DataFrame({"gap": gap.to_numpy(float)}, index=X.index)
    cat = lambda *p: pd.concat(list(p), axis=1)
    cmp = [("exposure over context (reference, 06 value +0.024)", Xn, cat(Xn, E)),
           ("gap over context + exposure", cat(Xn, E), cat(Xn, E, G)),
           ("gap REPLACES line height, over context + exposure", cat(Xn, E), cat(Xh, E, G)),
           ("exposure over context + gap", cat(Xn, G), cat(Xn, G, E)),
           ("gap over FULL context (phase types) + exposure", cat(X, E), cat(X, E, G))]
    rows = []
    for name, A, Bm in cmp:
        a, b, d, lo, hi, _ = r5.gain(A, Bm, shot, groups, boot=gain_boot)
        rows.append({"comparison": name, "AUC_base": a, "AUC_with": b, "gain": d, "ci_lo": lo, "ci_hi": hi})
        print(f"  done: {name}", flush=True)
    t = pd.DataFrame(rows)
    print("\nC. Out-of-fold AUC for lead_to_shot (by match; bootstrap over matches; 0.02 is a rule of thumb)\n", t.round(3).to_string(index=False))
    print("   height + gap + x_start is about 52.5 (journal 16): given x, gap and height are the same variable, so a 'gain' from gap "
          "is a parametrisation effect, not new information.")
    if check_ref and abs(t.loc[0, "gain"] - 0.024) > 0.01:
        print(f"WARNING: reference exposure gain {t.loc[0, 'gain']:+.3f} differs from +0.024: rows or features not aligned with 06; "
              "do not interpret the other rows until explained.")
    t.to_csv(res / "bridge_gap_gain.csv", index=False)
    return t


# ---------------------------------------------------------------- D. EPV echo
def oof_reg(X, y, groups, folds=5):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0)
        m.fit(X.iloc[tr], y[tr])
        p[te] = m.predict(X.iloc[te])
    return p


def r2(y, p):
    sst = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - p) ** 2).sum() / sst) if sst > 0 else np.nan


def paired_r2(y, pa, pb, groups, boot, seed):
    ms = np.unique(groups)
    idx = {m: np.where(groups == m)[0] for m in ms}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(boot):
        i = np.concatenate([idx[m] for m in rng.choice(ms, len(ms), replace=True)])
        d.append(r2(y[i], pb[i]) - r2(y[i], pa[i]))
    lo, hi = Boot.ci(d, enough=5)
    return r2(y, pa), r2(y, pb), r2(y, pb) - r2(y, pa), lo, hi


def part_d(pp, X, E, cnt, shot, groups, gain_boot, seed, res):
    Xn = X[[c for c in X.columns if c not in r5.PHASE]]
    cols = [c for c in EPV_COLS if c in pp.columns]
    print(f"\nD. EPV echo (SkillCorner model outputs from the same tracking; secondary, not independent validation). Columns present: {cols}")
    if not cols:
        print("   none of the EPV columns found; part skipped")
        return None
    cb = np.minimum(cnt.to_numpy(), 4)
    rows = []
    for c in cols:
        v = pd.to_numeric(pp[c], errors="coerce")
        ok = v.notna().to_numpy()
        print(f"   {c}: non-null {ok.mean():.1%}, mean {v.mean():.4f}, SD {v.std():.4f}, sample {v.dropna().head(3).round(4).tolist()}")
        if ok.mean() < 0.5 or v.std() == 0:
            print("     skipped (coverage < 50% or constant)")
            continue
        by = v.groupby(cb).mean()
        r = {"column": c, "nonnull": float(ok.mean()), "spearman_with_exposure_count": float(pd.Series(cnt.to_numpy()[ok]).corr(v[ok].reset_index(drop=True), method="spearman"))}
        for k in by.index:
            r[f"mean_at_count_{int(k)}"] = float(by.loc[k])
        yv, gg = v.to_numpy(float)[ok], groups[ok]
        XA, XB = Xn[ok].reset_index(drop=True), pd.concat([Xn, E], axis=1)[ok].reset_index(drop=True)
        pa, pb = oof_reg(XA, yv, gg), oof_reg(XB, yv, gg)
        a, b, d, lo, hi = paired_r2(yv, pa, pb, gg, gain_boot, seed)
        r.update(R2_context=a, R2_with_exposure=b, dR2=d, dR2_lo=lo, dR2_hi=hi)
        rows.append(r)
    t = pd.DataFrame(rows)
    if len(t):
        print("\n   Out-of-fold R2 of each EPV column from context (no phase types) vs context + exposure; paired bootstrap over matches\n",
              t.round(3).to_string(index=False))
    sc = [("exposure over context + epv_for_start", "A"), ("epv_for_start over context + exposure", "B")]
    g_rows = []
    if "possession_epv_for_start" in pp and pp["possession_epv_for_start"].notna().mean() >= 0.5:
        Ev = pd.DataFrame({"epv_start": pd.to_numeric(pp["possession_epv_for_start"], errors="coerce").to_numpy()}, index=X.index)
        for name, kind in sc:
            A, Bm = ((pd.concat([Xn, Ev], axis=1), pd.concat([Xn, Ev, E], axis=1)) if kind == "A"
                     else (pd.concat([Xn, E], axis=1), pd.concat([Xn, E, Ev], axis=1)))
            a, b, d, lo, hi, _ = r5.gain(A, Bm, shot, groups, boot=gain_boot)
            g_rows.append({"comparison": name, "AUC_base": a, "AUC_with": b, "gain": d, "ci_lo": lo, "ci_hi": hi})
        gt = pd.DataFrame(g_rows)
        print("\n   lead_to_shot AUC with EPV at possession start (a model output, so a consistency check only)\n", gt.round(3).to_string(index=False))
        gt.to_csv(res / "bridge_epv_shot_gain.csv", index=False)
    t.to_csv(res / "bridge_epv.csv", index=False)
    return {"r2": t, "gain": pd.DataFrame(g_rows)}


# ---------------------------------------------------------------- E. gap curves
def phase_group(label):
    s = str(label).lower()
    if "low_block" in s or "medium_block" in s or "low block" in s or "medium block" in s:
        return "block"
    if "transition" in s or "quick_break" in s or "quick break" in s:
        return "transition"
    if "chaotic" in s:
        return "chaotic"
    return "other"


def strata_table(df, B, min_n=MIN_N, min_m=MIN_M):
    """df: match_id, expo, shot, gap, third, pgroup, x_oriented. Returns (cells, contrasts)."""
    cut = pd.cut(df["gap"], GAP_EDGES, right=False, labels=GAP_LABELS)
    order = df.groupby("third")["x_oriented"].mean().sort_values().index.tolist()
    groups = [g for g in MAIN_GROUPS + ["other"] if (df["pgroup"] == g).any()]
    allm, one = np.ones(len(df), bool), np.ones(len(df))
    expo, shot = df["expo"].to_numpy(float), df["shot"].to_numpy(float)
    rows, cons = [], []
    for t in order + ["all"]:
        mt = allm if t == "all" else (df["third"] == t).to_numpy()
        for g in groups + ["all"]:
            mg = mt & (allm if g == "all" else (df["pgroup"] == g).to_numpy())
            per = []
            for k, lab in enumerate(GAP_LABELS):
                m = mg & (cut == lab).to_numpy()
                n, e, s = B.per_match(one, m), B.per_match(expo, m), B.per_match(shot, m)
                small = bool(n.sum() < min_n or (n > 0).sum() < min_m)
                r = {"third": t, "pgroup": g, "gap_bin": lab, "gap_order": k, "n": int(n.sum()), "matches": int((n > 0).sum()), "small": small}
                if n.sum() > 0:
                    r["expo"], r["expo_lo"], r["expo_hi"] = B.ratio(e, n)
                    r["shot"], r["shot_lo"], r["shot_hi"] = B.ratio(s, n)
                    if small:
                        for c in ("expo_lo", "expo_hi", "shot_lo", "shot_hi"):
                            r[c] = np.nan
                rows.append(r)
                if not small:
                    per.append((lab, n, e, s))
            if len(per) >= 2:
                (la, na, ea, sa), (lb, nb, eb, sb) = per[0], per[-1]
                c = {"third": t, "pgroup": g, "from_bin": la, "to_bin": lb, "n_from": int(na.sum()), "n_to": int(nb.sum())}
                for nm, (xa, xb) in (("expo", (ea, eb)), ("shot", (sa, sb))):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pt = xb.sum() / nb.sum() - xa.sum() / na.sum()
                        bt = (B.W @ xb) / (B.W @ nb) - (B.W @ xa) / (B.W @ na)
                    c[nm + "_diff"], c[nm + "_lo"], c[nm + "_hi"] = pt, *B.ci(bt)
                cons.append(c)
    return pd.DataFrame(rows), pd.DataFrame(cons), order, groups


def make_figure(tab, order, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("   matplotlib not installed: figure skipped (the CSV has everything)")
        return None
    groups = [g for g in MAIN_GROUPS if (tab["pgroup"] == g).any()]
    fig, axes = plt.subplots(2, len(groups), figsize=(4.2 * len(groups), 6.2), sharex=True, squeeze=False)
    for j, g in enumerate(groups):
        for i, (col, ttl) in enumerate((("expo", "exposure >= 1 (% of possessions)"), ("shot", "led to a shot (% of possessions)"))):
            ax = axes[i, j]
            for k, t in enumerate(order):
                s = tab[(tab["third"] == t) & (tab["pgroup"] == g) & ~tab["small"] & tab[col].notna()].sort_values("gap_order")
                if s.empty:
                    continue
                err = np.vstack([(s[col] - s[col + "_lo"]).to_numpy(), (s[col + "_hi"] - s[col]).to_numpy()]) * 100
                ax.errorbar(s["gap_order"] + 0.08 * (k - 1), s[col] * 100, yerr=err, marker="o", ms=4, capsize=2, lw=1.2, label=str(t))
            ax.set_ylim(bottom=0)
            if i == 0:
                ax.set_title(f"defending phase: {g}")
            if j == 0:
                ax.set_ylabel(ttl)
            if i == 1:
                ax.set_xticks(range(len(GAP_LABELS)))
                ax.set_xticklabels(GAP_LABELS, fontsize=8)
                ax.set_xlabel("carrier-to-last-line distance (m)")
    axes[0, 0].legend(title="x-third", fontsize=8)
    fig.suptitle("Exposure and shots by gap, within x-third and phase (95% CI over matches; cells with n<100 or <8 matches omitted)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def part_e(pp, X, dims, cnt, shot, gap, B_boot, seed, res, fig=True):
    labs = dims["defensive phase"].reset_index(drop=True)
    mapping = pd.DataFrame({"label": labs.value_counts().index, "n": labs.value_counts().to_numpy()})
    mapping["group"] = mapping["label"].map(phase_group)
    print("\nE. Phase label -> group mapping (substring rule):\n", mapping.to_string(index=False))
    assert {"block", "transition"} <= set(mapping["group"]), "phase mapping found no block or no transition: fix phase_group()"
    df = pd.DataFrame({"match_id": pp["match_id"].to_numpy(), "expo": (cnt.to_numpy() >= 1).astype(int), "shot": shot,
                       "gap": gap.to_numpy(float), "third": dims["third"].reset_index(drop=True).to_numpy(),
                       "pgroup": labs.map(phase_group).to_numpy(), "x_oriented": X["x_oriented"].to_numpy(float)})
    miss = df[["gap", "third"]].isna().any(axis=1)
    print(f"   rows dropped for missing gap or third: {int(miss.sum())} of {len(df)}")
    assert miss.mean() < 0.02, "too many rows lack gap or third"
    df = df[~miss].reset_index(drop=True)
    B = Boot(df["match_id"].to_numpy(), B_boot, seed)
    tab, con, order, groups = strata_table(df, B)
    tab.to_csv(res / "bridge_gap_strata.csv", index=False)
    con.to_csv(res / "bridge_gap_strata_contrasts.csv", index=False)
    print(f"   x-thirds ordered by mean oriented x: {order}; phase groups present: {groups}")
    for g in groups + ["all"]:
        s = tab[tab["pgroup"] == g]
        v = pd.DataFrame({"x-third": s["third"], "gap": s["gap_bin"], "n": s["n"], "matches": s["matches"],
                          "exposure %": [pct_(*r) for r in zip(s.get("expo", np.nan), s.get("expo_lo", np.nan), s.get("expo_hi", np.nan))],
                          "shot %": [pct_(*r) for r in zip(s.get("shot", np.nan), s.get("shot_lo", np.nan), s.get("shot_hi", np.nan))],
                          "small": s["small"].map({True: "SMALL", False: ""})})
        print(f"\n== phase group: {g} (SMALL cells show points without intervals) ==\n", v.to_string(index=False))
    cv = pd.DataFrame({"x-third": con["third"], "phase group": con["pgroup"], "from -> to": con["from_bin"] + " -> " + con["to_bin"],
                       "n from/to": con["n_from"].astype(str) + "/" + con["n_to"].astype(str),
                       "exposure diff pp": [pp_(*r) for r in zip(con["expo_diff"], con["expo_lo"], con["expo_hi"])],
                       "shot diff pp": [pp_(*r) for r in zip(con["shot_diff"], con["shot_lo"], con["shot_hi"])]})
    print("\n   Rate at the largest-gap non-small bin minus the smallest-gap one (negative = more at small gaps)\n", cv.to_string(index=False))
    figp = make_figure(tab, order, res / "bridge_fig_gap_curves.png") if fig else None
    if figp:
        print(f"   figure written: {figp}")
    return {"cells": tab, "contrasts": con}


# ---------------------------------------------------------------- orchestration
def analyse(ev, boot, gain_boot, seed, parts, res, fig=True, check_ref=True):
    res.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    out = {}
    if "a" in parts:
        out["a"] = part_a(ev, boot, seed, res)
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].reset_index(drop=True).copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique, "possession keys not unique even with match_id"
    print(f"\n{pp['match_id'].nunique()} matches, {len(pp)} possessions; sample pids {pp['pid'].head(3).tolist()}")
    X, E = r5.build(pp)
    assert len(X) == len(pp) and len(E) == len(pp), "feature rows changed"
    assert {"x_oriented", "last_defensive_line_height_start"} <= set(X.columns), "expected context columns missing"
    shot = g4.is_true(pp["lead_to_shot"]).astype(int).to_numpy()
    groups = pp["match_id"].to_numpy()
    cnt = g4.as_num(pp[EXPO_COL]).fillna(0)
    gap = pd.to_numeric(pp[GAP_COL], errors="coerce")
    print(f"shot rate {shot.mean():.4f}; exposure >= 1 in {(cnt >= 1).mean():.1%}; gap non-missing {gap.notna().mean():.1%}")
    assert gap.notna().mean() > 0.9, "gap column mostly missing on possession rows"
    dims = g13.add_dims(pp)
    if "b" in parts:
        out["b"] = part_b(pp, X, E, dims, shot, groups, boot, seed, res)
    if "c" in parts:
        out["c"] = part_c(pp, X, E, gap, shot, groups, gain_boot, res, check_ref)
    if "d" in parts:
        out["d"] = part_d(pp, X, E, cnt, shot, groups, gain_boot, seed, res)
    if "e" in parts:
        out["e"] = part_e(pp, X, dims, cnt, shot, gap, boot, seed, res, fig)
    print(f"\nwritten to {res}: bridge_*.csv" + (" and bridge_fig_gap_curves.png" if "e" in parts and fig else ""))
    return out


def run(a):
    from defvuln.data import fetch
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in index],
                   ignore_index=True)
    print(f"{len(index)} matches, {len(ev)} events")
    analyse(ev, a.boot, a.gain_boot, a.seed, a.parts, RES, fig=not a.no_fig)


# ---------------------------------------------------------------- selftest (simulated / fake events only)
def fake_events(M=8, per=700, n_opt=1500, seed=0):
    rng = np.random.default_rng(seed)
    phases = ["low_block", "medium_block", "defending_transition", "defending_quick_break", "chaotic", "high_block"]
    pid = {p: i + 1 for i, p in enumerate(phases)}
    parts = []
    for m in range(M):
        mid = 100 + m
        x = rng.uniform(-45, 45, per)
        gap = np.clip(25 - 0.3 * x + rng.normal(0, 8, per), -5, 60)
        ph = rng.choice(phases, per, p=[.2, .3, .1, .05, .2, .15])
        lam = np.where(ph == "high_block", 0.0, 0.03 + 0.5 * np.exp(-gap / 12) * (ph != "chaotic") * (x > -10))
        dnd = rng.poisson(lam)
        shot = rng.random(per) < 0.02 + 0.18 * (dnd >= 1)
        tid = np.digitize(x, [-15, 15]) + 1
        press = rng.integers(1, 5, per).astype(float)
        press[rng.random(per) < 0.1] = np.nan
        pos = pd.DataFrame({
            "event_type": "player_possession", "match_id": mid, "event_id": [f"{i}" for i in range(per)],
            "team_id": rng.choice([1, 2], per), "attacking_side": rng.choice(["left_to_right", "right_to_left"], per),
            "x_start": x, "y_start": rng.uniform(-34, 34, per), "third_id_start": tid,
            "third_start": np.array(["def", "mid", "att"])[tid - 1], "channel_id_start": rng.integers(0, 5, per),
            "channel_start": rng.choice(["c0", "c1", "c2", "c3", "c4"], per), "penalty_area_start": ((x > 36) & (rng.random(per) < .4)).astype(float),
            "game_state_id": rng.integers(1, 4, per), "team_score": rng.integers(0, 3, per), "opponent_team_score": rng.integers(0, 3, per),
            "team_in_possession_phase_type_id": rng.integers(1, 6, per), "team_out_of_possession_phase_type_id": [pid[p] for p in ph],
            "team_out_of_possession_phase_type": ph, "overall_pressure_start_id": press,
            "overall_pressure_start": np.where(np.isnan(press), None, "p" + pd.Series(press).fillna(0).astype(int).astype(str).to_numpy()),
            "last_defensive_line_height_start": 52.5 - (x + gap), LX_COL: x + gap, GAP_COL: gap,
            "n_passing_options": dnd + rng.poisson(3, per), "n_passing_options_ahead": dnd + rng.poisson(1, per),
            "n_passing_options_last_line_break": rng.poisson(.3, per), EXPO_COL: dnd,
            "n_passing_options_dangerous_difficult": rng.poisson(.2, per),
            "lead_to_shot": np.where(shot, "True", "False"),
            "possession_epv_for_start": 0.01 + 0.0004 * x + rng.normal(0, .004, per),
            "possession_epv_for_end": 0.01 + 0.0004 * x + 0.01 * dnd + rng.normal(0, .004, per),
            "possession_epv_total": rng.normal(0, .01, per), "possession_epv_delta_for": 0.01 * dnd + rng.normal(0, .004, per)})
        ox = rng.uniform(-45, 45, n_opt)
        og = np.clip(20 - 0.25 * ox + rng.normal(0, 10, n_opt), -8, 60)
        dang = (og < 5) & (ox > -5)
        dang = np.where(rng.random(n_opt) < 0.05, ~dang, dang)
        opt = pd.DataFrame({"event_type": "passing_option", "match_id": mid, "event_id": [f"o{i}" for i in range(n_opt)],
                            "x_start": ox, "y_start": rng.uniform(-34, 34, n_opt), LX_COL: ox + og, GAP_COL: og,
                            "dangerous": np.where(dang, "True", "False"),
                            "difficult_pass_target": np.where(rng.random(n_opt) < .3, "True", "False"), "xthreat": rng.random(n_opt) * .1})
        parts += [pos, opt]
    return pd.concat(parts, ignore_index=True)


def selftest():
    rng = np.random.default_rng(7)
    # 1. Boot + decompose by hand (boot=0): cells X = rows 0,1,4,5; league shot 2/8
    df = pd.DataFrame({"match_id": [1] * 4 + [2] * 4, "shot": [1, 0, 0, 0, 0, 1, 0, 0],
                       "p_loc": [.25] * 8, "p_both": [.5, .1, .1, .1, .1, .5, .1, .1]})
    dims = {"d": pd.Series(["X", "X", "Y", "Y", "X", "X", "Y", "Y"])}
    t = decompose(df, dims, Boot(df["match_id"], 0, 0)).set_index("cell")
    want = {"X": (.25, 0.0, .05, .20), "Y": (-.25, 0.0, -.15, -.10)}
    for c, (tot, bl, be, rem) in want.items():
        for k, v in zip(("total", "by_location", "by_exposure", "remaining"), (tot, bl, be, rem)):
            assert abs(t.loc[c, k] - v) < 1e-12, (c, k, t.loc[c, k], v)
    assert t["small"].all() and t["share_remaining"].isna().all()   # no CI at boot=0 -> no shares
    # 2. planted: shots depend on exposure only; cell a2 has more exposure -> excess is carried by exposure, remaining ~ 0
    n = 20 * 600
    sim = pd.DataFrame({"match_id": np.repeat(np.arange(20), 600)})
    cell = rng.choice(["a1", "a2", "a3"], n)
    ex = (rng.random(n) < np.where(cell == "a2", 0.30, 0.08)).astype(int)
    sim["shot"] = (rng.random(n) < 0.04 + 0.35 * ex).astype(int)
    sim["p_loc"] = sim["shot"].mean()
    sim["p_both"] = 0.04 + 0.35 * ex
    r = decompose(sim, {"A": pd.Series(cell)}, Boot(sim["match_id"], 400, 1)).set_index("cell").loc["a2"]
    assert r["total_lo"] > 0 and abs(r["remaining"]) < 0.01 and r["by_exposure"] > 0.04, r.to_dict()
    assert r["share_by_exposure"] > 0.8 and r["remaining_lo"] < 0 < r["remaining_hi"], (r["share_by_exposure"], r["remaining_lo"], r["remaining_hi"])
    # 3. probe: geometric step vs smooth label
    K = 6000
    d = pd.DataFrame({"match_id": np.repeat(np.arange(10), K // 10), "gap": rng.uniform(-10, 50, K), "x": rng.uniform(-45, 45, K),
                      "abs_y": rng.uniform(0, 34, K)})
    step = (d["gap"] < 5).to_numpy()
    d["dang"] = np.where(rng.random(K) < 0.05, ~step, step)
    s_au = probe_aucs(d)
    assert s_au["flexible on gap"] - s_au["stump on gap"] < 0.01 and s_au["stump on gap"] > 0.9 and abs(s_au["stump_threshold_m"] - 5) < 1.5, s_au
    d["dang"] = rng.random(K) < 1 / (1 + np.exp((d["gap"].to_numpy() - 20) / 8))
    m_au = probe_aucs(d)
    assert m_au["flexible on gap"] - m_au["stump on gap"] > 0.02 and m_au["stump on gap"] < 0.85, m_au
    # 4. phase groups and paired R2
    assert [phase_group(s) for s in ("low_block", "medium_block", "defending_transition", "defending_quick_break", "chaotic", "high_block", "disruption", "defending_set_play")] == \
           ["block", "block", "transition", "transition", "chaotic", "other", "other", "other"]
    yv, gg = rng.normal(size=3000), np.repeat(np.arange(10), 300)
    assert abs(r2(yv, np.full(3000, yv.mean()))) < 1e-12 and abs(r2(yv, yv) - 1) < 1e-12
    # 5. strata by hand: one match-pair, 2 bins
    sd = pd.DataFrame({"match_id": np.repeat([1, 2], 200), "expo": np.r_[np.ones(20), np.zeros(180), np.zeros(200)], "shot": np.zeros(400, int),
                       "gap": np.r_[np.full(100, 3.0), np.full(100, 35.0), np.full(100, 3.0), np.full(100, 35.0)],
                       "third": "t", "pgroup": "block", "x_oriented": 0.0})
    sd.loc[:19, "expo"] = 1.0                                   # 20 events in match 1 small-gap rows (first 100 rows)
    cells, cons, order, groups = strata_table(sd, Boot(sd["match_id"], 0, 0), min_n=100, min_m=2)
    c = cells[(cells["third"] == "t") & (cells["pgroup"] == "block")].set_index("gap_bin")
    assert c.loc["<5 m", "n"] == 200 and abs(c.loc["<5 m", "expo"] - 0.1) < 1e-12 and c.loc["30-40", "expo"] == 0.0, c
    cc = cons[(cons["third"] == "t") & (cons["pgroup"] == "block")].iloc[0]
    assert cc["from_bin"] == "<5 m" and cc["to_bin"] == "30-40" and abs(cc["expo_diff"] + 0.1) < 1e-12
    print("selftest part 1 ok (hand-computed decomposition and strata, planted exposure-only shots, step vs smooth probe, helpers)")
    # 6. end-to-end on fake events (column plumbing, joins, every part), written to a temp dir
    ev = fake_events()
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp)
        out = analyse(ev, boot=40, gain_boot=30, seed=1, parts="abcde", res=res, fig=True, check_ref=False)
        a, b, e = out["a"], out["b"], out["e"]
        assert a["auc"]["flexible on location + gap"] > 0.8 and a["auc"]["stump on gap"] > 0.75, a["auc"]
        tb = b["table"]
        assert np.isfinite(tb["total"]).all() and len(tb) > 20 and len(b["p_both"]) == len(ev[ev["event_type"] == "player_possession"])
        allc = e["contrasts"].query("third == 'all' and pgroup == 'block'").iloc[0]
        assert allc["expo_diff"] < 0, allc.to_dict()                # planted: exposure rises as the gap shrinks
        assert not out["c"].empty and out["d"]["r2"]["dR2"].notna().all()
        assert (res / "bridge_gap_strata.csv").exists() and (res / "bridge_fig_gap_curves.png").exists()
    print("selftest ok: part 2 end-to-end on FAKE events (all parts, planted gap effect recovered). No real data was used.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--parts", default="abcde", help="subset of letters a-e")
    ap.add_argument("--boot", type=int, default=1000, help="match-bootstrap draws for parts A, B, E")
    ap.add_argument("--gain-boot", dest="gain_boot", type=int, default=300, help="draws for AUC / R2 comparisons (parts C, D)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    assert set(a.parts) <= set("abcde"), "--parts takes letters a-e"
    selftest() if a.selftest else run(a)
