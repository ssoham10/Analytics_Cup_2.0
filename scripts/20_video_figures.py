"""Figures for the 3-minute VIDEO (not the README), built only from results/*.csv. No tracking, no events, nothing is refitted.

    python scripts/20_video_figures.py --selftest      # figure code on simulated CSVs only
    python scripts/20_video_figures.py                 # writes results/video/v*.png and results/readme_fig2_candidate.png

Needs the CSVs written by scripts 17, 18 and 19. A figure whose input file is missing is skipped with a message.
  v1_shot_excess_by_phase     where each phase's shot excess comes from: location / exposure / remaining (17B)
  v2_option_danger_by_gap     'dangerous' rate of a passing option by its own distance to the last line (17A): the label is positional
  v3_shots_by_exposure        shot rate by exposure count, bootstrap over matches (clip_candidates_scored.csv; whole sample)
  v4_what_adds_signal         AUC gains for lead_to_shot over context: exposure vs everything else tried. VALUES ARE COPIED from run
                              outputs (journal sections 4, 06, 11, 12 and the script 17C output), not recomputed here
  v5_gap_curves               exposure and shot rate by carrier-to-line gap, by phase group (17E, all thirds pooled)
  v6_conditional_effects      conditional effects of phase, score state and gap on exposure (18), thin-overlap levels greyed
  v7_clip_lists               the clip lists with the 8-clip cap, rules and bullets (19)
  ../readme_fig2_candidate    two-panel README Figure 2 candidate: left v6, right odd vs even estimates (18 replication table)
Pressure is left out of v6 and Figure 2 on purpose (a SkillCorner model output with non-monotone levels). Phase levels whose
overlap with the reference is thin (kept share of reference rows < 10% or extreme-propensity share > 10%) are greyed and labelled.
"""
import argparse
import sys
import tempfile
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MAIN = ["block", "transition", "chaotic"]
COL = {"block": "#2c7fb8", "transition": "#d95f0e", "chaotic": "#41ab5d"}
# (label, gain, lo, hi, source). Copied from pasted run outputs; the 0.02 line is a rule of thumb, not a threshold.
SIGNAL = [("exposure counts over context", 0.024, 0.019, 0.029, "journal 06 / 11 / 12 reference"),
          ("engagement over context + exposure", 0.004, 0.002, 0.006, "journal 06"),
          ("local tracking geometry over context + exposure + detection", -0.001, -0.002, 0.000, "journal 11"),
          ("team shape over context + exposure + detection", 0.003, 0.000, 0.007, "journal 12"),
          ("carrier-to-line gap over context + exposure", 0.002, 0.000, 0.005, "script 17C output")]


def _need(res, name):
    p = Path(res) / name
    if not p.exists():
        print(f"   skipped: {name} not found")
        return None
    return pd.read_csv(p, low_memory=False)


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"   wrote {path}")


# ---------------------------------------------------------------- v1
def v1(res, out):
    t = _need(res, "bridge_shot_decomposition.csv")
    if t is None:
        return
    t = t[(t["dimension"] == "defensive phase") & ~t["small"].astype(bool)].copy()
    assert len(t), "no non-small phase cells in the decomposition"
    t = t.sort_values("total")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    parts = [("by_location", "explained by field position", "#9ecae1"), ("by_exposure", "extra explained by exposure", "#e6550d"),
             ("remaining", "remaining", "#bdbdbd")]
    for k, (_, r) in enumerate(t.iterrows()):
        pos = neg = 0.0
        for col, _, c in parts:
            v = r[col] * 100
            left = pos if v >= 0 else neg
            ax.barh(k, v, left=left, color=c, edgecolor="white", height=0.7)
            pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
        ax.text(max(pos, 0) + 1, k, f"{r['total'] * 100:+.1f} pp  (n {int(r['n'])})", va="center", fontsize=8)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t["cell"], fontsize=9)
    ax.axvline(0, color="k", lw=0.8)
    for col, lab, c in parts:
        ax.barh([], [], color=c, label=lab)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel("shot rate minus league rate (pp)")
    ax.set_title("Where each defensive phase's extra shots come from (out-of-fold expectations; descriptive, not causal)", fontsize=10)
    _save(fig, out / "v1_shot_excess_by_phase.png")


# ---------------------------------------------------------------- v2
def v2(res, out):
    t = _need(res, "bridge_option_gap_bins.csv")
    if t is None:
        return
    t = t.sort_values("gap_lo").reset_index(drop=True)
    lo = t["gap_lo"].to_numpy(float)
    labs = ["beyond the line"] + [f"{lo[i]:g}-{lo[i + 1]:g}" for i in range(1, len(t) - 1)] + [f"{lo[-1]:g}+"]
    fig, ax = plt.subplots(figsize=(9.5, 5))
    for col, lab, c in (("dang", "dangerous", "#d73027"), ("dnd", "dangerous and easy", "#1a9850"), ("diff", "difficult target", "#4575b4")):
        y = t[col] * 100
        lo_, hi_ = t.get(col + "_lo"), t.get(col + "_hi")
        err = [(y - lo_ * 100).clip(lower=0), (hi_ * 100 - y).clip(lower=0)] if lo_ is not None else None
        ax.errorbar(range(len(t)), y, yerr=err, marker="o", capsize=3, label=lab, color=c)
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels(labs, fontsize=9)
    ax.set_xlabel("passing option's own distance to the last defender, metres (x of last line minus x of option)")
    ax.set_ylabel("% of options")
    ax.legend()
    ax.set_title("SkillCorner's 'dangerous' label is mostly about closeness to the last line (95% CI over matches)", fontsize=10)
    _save(fig, out / "v2_option_danger_by_gap.png")


# ---------------------------------------------------------------- v3
def v3(res, out, boot=500, seed=0):
    c = _need(res, "clip_candidates_scored.csv")
    if c is None:
        return
    k = np.minimum(c["expo_count"].to_numpy(float), 4).astype(int)
    shot = c["lead_to_shot"].to_numpy(float)
    ms = np.unique(c["match_id"])
    mi = np.searchsorted(ms, c["match_id"].to_numpy())
    N = np.zeros((len(ms), 5))
    S = np.zeros((len(ms), 5))
    np.add.at(N, (mi, k), 1)
    np.add.at(S, (mi, k), shot)
    rng = np.random.default_rng(seed)
    W = np.stack([np.bincount(rng.integers(0, len(ms), len(ms)), minlength=len(ms)) for _ in range(boot)]).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        bs = (W @ S) / (W @ N)
    n_k = N.sum(0)
    pt = np.where(n_k > 0, S.sum(0) / np.maximum(n_k, 1), 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanpercentile(np.where(np.isfinite(bs), bs, np.nan), 2.5, axis=0), np.nanpercentile(np.where(np.isfinite(bs), bs, np.nan), 97.5, axis=0)
    lo, hi = np.where(np.isfinite(lo), lo, pt), np.where(np.isfinite(hi), hi, pt)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(range(5), pt * 100, yerr=[(pt - lo) * 100, (hi - pt) * 100], capsize=4, color="#e6550d")
    for i in range(5):
        ax.text(i, pt[i] * 100 + 3, f"n={int(N.sum(0)[i])}", ha="center", fontsize=8)
    ax.set_xticks(range(5))
    ax.set_xticklabels(["0", "1", "2", "3", "4+"])
    ax.set_xlabel("dangerous, easy passing options at the possession (SkillCorner model output)")
    ax.set_ylabel("% of possessions that lead to a shot")
    ax.set_title("More exposure, more shots (all 20 matches; whole possessions; 95% CI over matches)", fontsize=10)
    _save(fig, out / "v3_shots_by_exposure.png")


# ---------------------------------------------------------------- v4
def v4(res, out):
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ys = np.arange(len(SIGNAL))[::-1]
    for y, (lab, g, lo, hi, src) in zip(ys, SIGNAL):
        ax.errorbar(g, y, xerr=[[g - lo], [hi - g]], fmt="o", color="#e6550d" if g >= 0.02 else "#636363", capsize=3)
        ax.text(0.0335, y, src, va="center", fontsize=7, color="grey")
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(0.02, color="grey", ls=":", lw=1)
    ax.text(0.0205, len(SIGNAL) - 0.45, "0.02 rule of thumb", fontsize=7, color="grey")
    ax.set_yticks(ys)
    ax.set_yticklabels([s[0] for s in SIGNAL], fontsize=9)
    ax.set_xlim(-0.01, 0.045)
    ax.set_xlabel("out-of-fold AUC gain for lead_to_shot (95% bootstrap over matches)")
    ax.set_title("What carried signal beyond SkillCorner's context columns, and what did not", fontsize=10)
    fig.text(0.01, 0.005, "Values copied from the project's run outputs; not recomputed by this script.", fontsize=7, color="grey")
    _save(fig, out / "v4_what_adds_signal.png")


# ---------------------------------------------------------------- v5
def v5(res, out):
    t = _need(res, "bridge_gap_strata.csv")
    if t is None:
        return
    t = t[(t["third"] == "all") & t["pgroup"].isin(MAIN) & ~t["small"].astype(bool)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)
    for ax, (col, ttl) in zip(axes, (("expo", "possessions with a dangerous, easy option (%)"), ("shot", "possessions that lead to a shot (%)"))):
        for g in MAIN:
            s = t[t["pgroup"] == g].sort_values("gap_order")
            if s.empty:
                continue
            err = [(s[col] - s[col + "_lo"]) * 100, (s[col + "_hi"] - s[col]) * 100]
            ax.errorbar(s["gap_order"], s[col] * 100, yerr=err, marker="o", capsize=3, color=COL[g], label=g)
        ax.set_ylabel(ttl)
        ax.set_xticks(range(6))
        ax.set_xticklabels(["<5", "5-10", "10-20", "20-30", "30-40", "40+"])
        ax.set_xlabel("distance from the ball carrier to the last defender (m)")
    axes[0].legend(title="defending phase")
    fig.suptitle("Closer to the last line, more exposure and more shots (descriptive; field position not removed; 95% CI over matches)", fontsize=10)
    _save(fig, out / "v5_gap_curves.png")


# ---------------------------------------------------------------- v6 and README Figure 2
def thin_levels(ov):
    """{(factor, level)} whose overlap with the reference is thin."""
    if ov is None:
        return set()
    t = ov[(ov["kept_ref"] < 0.10) | (ov["extreme"] > 0.10)]
    return set(zip(t["factor"], t["level"]))


def forest(ax, ame, thin, diag=None):
    s = ame[(ame["kind"] == "all") & (ame["factor"] != "pressure")].reset_index(drop=True)
    ov = ame[ame["kind"] == "overlap"].set_index(["factor", "level"])["ame"]
    ys = np.arange(len(s))[::-1]
    for y, r in zip(ys, s.itertuples()):
        isthin = (r.factor, r.level) in thin
        c = "#9e9e9e" if isthin else "#2c7fb8"
        err = [[r.ame - r.lo], [r.hi - r.ame]] if np.isfinite(r.lo) else None
        ax.errorbar(r.ame, y, xerr=err, fmt="o", color=c, capsize=2, ms=5)
        o = ov.get((r.factor, r.level), np.nan)
        if np.isfinite(o):
            ax.plot(o, y, "o", mfc="none", mec="#e6550d", ms=8)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r.factor}: {r.level}" + ("  (thin overlap)" if (r.factor, r.level) in thin else "") for r in s.itertuples()], fontsize=8)
    ref = ""
    if diag is not None and "ref" in diag.columns:
        r_ = diag[diag["factor"] != "pressure"].groupby("factor")["ref"].first()
        ref = "\nreference levels: " + "; ".join(f"{k} = {v}" for k, v in r_.items())
    ax.set_xlabel("change in P(exposure >= 1), percentage points, vs the reference level\nfilled = whole sample (95% CI over matches); hollow = overlap rows" + ref, fontsize=8)


def v6(res, out):
    a, ov = _need(res, "gap_model_ame.csv"), _need(res, "gap_model_overlap.csv")
    if a is None:
        return
    fig, ax = plt.subplots(figsize=(9, 5.5))
    forest(ax, a, thin_levels(ov), ov)
    ax.set_title("What stays associated with exposure when location and everything else is held fixed", fontsize=10)
    _save(fig, out / "v6_conditional_effects.png")


def readme_fig2(res, out):
    a, ov, rep = _need(res, "gap_model_ame.csv"), _need(res, "gap_model_overlap.csv"), _need(res, "gap_model_replication.csv")
    if a is None or rep is None:
        return
    rep = rep[(rep["factor"] != "pressure") & rep["odd"].notna() & rep["even"].notna()]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1.35, 1]})
    forest(a1, a, thin_levels(ov), ov)
    a1.set_title("Conditional effects on exposure", fontsize=10)
    fac = {"phase": "#2c7fb8", "state": "#d95f0e", "gap5": "#41ab5d", "observed": "#756bb1"}
    for f, c in fac.items():
        s = rep[rep["factor"] == f]
        a2.scatter(s["odd"], s["even"], s=22, color=c, label={"gap5": "gap (incl. by phase group)", "observed": "observed contrasts"}.get(f, f))
    lim = [min(rep[["odd", "even"]].min()) - 2, max(rep[["odd", "even"]].max()) + 2]
    a2.plot(lim, lim, color="grey", lw=0.8)
    a2.axhline(0, color="grey", lw=0.5)
    a2.axvline(0, color="grey", lw=0.5)
    agree = int(rep["halves_agree"].sum())
    a2.set_title(f"Odd vs even matches: sign kept in both halves\nfor {agree} of {len(rep)} estimates", fontsize=10)
    a2.set_xlabel("odd matches (pp)")
    a2.set_ylabel("even matches (pp)")
    a2.legend(fontsize=8)
    _save(fig, Path(res) / "readme_fig2_candidate.png")


# ---------------------------------------------------------------- v7
def _clk(r):
    c = r.get("clock")
    return c if isinstance(c, str) else f"P{int(r['period'])} {str(r['time_start'])[:8]}"


def v7_coach(s, out):
    cats = ["Organized defence", "Defensive transitions", "Set pieces"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, cat in zip(axes, cats):
        g = s[s["category"] == cat]
        ax.axis("off")
        ax.set_title(f"{cat}  ({len(g)} clips)", loc="left", fontsize=11, fontweight="bold")
        lines = []
        for _, r in g.iterrows():
            p = f"p {r['p_expo_geometry']:.2f}" if pd.notna(r["p_expo_geometry"]) else ""
            tag = f" [{r['role']}]" if isinstance(r.get("role"), str) else ""
            q = "  [low expectation]" if "low expectation" in str(r.get("caveat")) else ""
            lines += [f"{r['role_label']}{tag}{q}", f"   match {r['match_id']}  {_clk(r)}", f"   {r['phase']}, gap {r['gap']:.0f} m {p}", ""]
        ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.3)
    fig.suptitle("Film list: 10 clips, one per match, fixed rules and seed. Category names are SkillCorner phase labels, not a verdict on the defence", fontsize=10)
    _save(fig, out / "v7_clip_lists.png")


def v7(res, out):
    coach = Path(res) / "clip_selection_coach.csv"
    if coach.exists():
        return v7_coach(pd.read_csv(coach, low_memory=False), out)
    s = _need(res, "clip_selection.csv")
    if s is None:
        return
    rules = {"expected": "exposed, highest expected exposure\n(location + phase + state + gap)",
             "unexpected": "exposed, lowest expected exposure\n(unexplained by the model, not 'a mistake')",
             "no_option": "shot sequences with NO exposure\n(random draw, stratified by phase)",
             "contrast": "same match, same phase and third, gap within 3 m:\nexposed vs not exposed"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, name in zip(axes.ravel(), rules):
        g = s[s["list"] == name]
        ax.axis("off")
        ax.set_title(f"{name}  ({len(g)} of max 8)", loc="left", fontsize=11, fontweight="bold")
        lines = [rules[name], ""]
        for _, r in g.iterrows():
            tag = f"pair {int(r['pair_id'])} {r['role']:<11}" if name == "contrast" else f"#{int(r['rank'])}"
            p = f"p {r['p_expo_geometry']:.2f}" if pd.notna(r["p_expo_geometry"]) else "not modelled"
            lines.append(f"{tag} {r['match_id']} {_clk(r)}  {r['phase']}, gap {r['gap']:.0f} m, {p}")
        ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
    fig.suptitle("Film list: at most 8 clips per list, fixed rules and seed; the full eligible set stays in the results tables", fontsize=10)
    _save(fig, out / "v7_clip_lists.png")


def main(res):
    res = Path(res)
    out = res / "video"
    for f in (v1, v2, v3, v4, v5, v6, v7):
        print(f.__name__)
        f(res, out)
    print("readme_fig2")
    readme_fig2(res, out)


# ---------------------------------------------------------------- selftest (simulated CSVs only)
def selftest():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp)
        ph = ["medium_block", "low_block", "chaotic", "defending_transition", "defending_quick_break", "defending_set_play"]
        rows = []
        for p in ph:
            a, b, c = rng.normal(0, 3, 3)
            rows.append({"dimension": "defensive phase", "cell": p, "n": 500, "by_location": a, "by_exposure": abs(b) / 4, "remaining": c,
                         "small": False})
        d = pd.DataFrame(rows)
        d["total"] = d["by_location"] + d["by_exposure"] + d["remaining"]
        d[["by_location", "by_exposure", "remaining", "total"]] /= 100
        d.to_csv(res / "bridge_shot_decomposition.csv", index=False)
        lo = [-np.inf, 0, 5, 10, 20, 30, 40]
        o = pd.DataFrame({"gap_lo": lo, "dang": [.3, .38, .25, .09, .01, 0, 0], "dnd": [.08, .09, .1, .06, .01, 0, 0], "diff": [.6, .55, .3, .15, .05, .02, .01]})
        for c in ("dang", "dnd", "diff"):
            o[c + "_lo"], o[c + "_hi"] = o[c] * .9, o[c] * 1.1 + .01
        o.to_csv(res / "bridge_option_gap_bins.csv", index=False)
        n = 4000
        c = pd.DataFrame({"match_id": rng.integers(0, 20, n), "expo_count": rng.poisson(.15, n)})
        c["lead_to_shot"] = (rng.random(n) < .05 + .12 * np.minimum(c["expo_count"], 3)).astype(int)
        c.to_csv(res / "clip_candidates_scored.csv", index=False)
        st = []
        for g in MAIN:
            for k in range(6):
                e = max(.3 * np.exp(-k / 1.5), 0)
                st.append({"third": "all", "pgroup": g, "gap_order": k, "small": False, "expo": e, "expo_lo": e * .8, "expo_hi": e * 1.2,
                           "shot": e * .6 + .03, "shot_lo": e * .5 + .02, "shot_hi": e * .7 + .04})
        pd.DataFrame(st).to_csv(res / "bridge_gap_strata.csv", index=False)
        ame, ovr, rep = [], [], []
        for f, lv in (("phase", ["chaotic", "defending_set_play", "low_block"]), ("state", ["defender leading", "defender trailing"]),
                      ("pressure", ["high_pressure"]), ("gap5", ["<5 m", "5-10", "20-30"])):
            for l in lv:
                v = rng.normal(0, 8)
                ame.append({"factor": f, "level": l, "kind": "all", "ame": v, "lo": v - 2, "hi": v + 2})
                ame.append({"factor": f, "level": l, "kind": "overlap", "ame": v * 1.1, "lo": v, "hi": v + 3})
                ovr.append({"factor": f, "ref": "ref_" + f, "level": l, "kept_ref": .02 if l == "defending_set_play" else .5, "extreme": .6 if l == "defending_set_play" else 0})
                o_, e_ = v + rng.normal(0, 1), v + rng.normal(0, 1)
                rep.append({"factor": f, "level": l, "kind": "all", "full": v, "odd": o_, "even": e_, "halves_agree": np.sign(o_) == np.sign(e_) == np.sign(v)})
        pd.DataFrame(ame).to_csv(res / "gap_model_ame.csv", index=False)
        pd.DataFrame(ovr).to_csv(res / "gap_model_overlap.csv", index=False)
        pd.DataFrame(rep).to_csv(res / "gap_model_replication.csv", index=False)
        sel = []
        for name in ("expected", "unexpected", "no_option", "contrast"):
            for k in range(1, 9 if name != "contrast" else 9):
                sel.append({"list": name, "rank": (k + 1) // 2 if name == "contrast" else k, "pair_id": (k + 1) // 2 if name == "contrast" else np.nan,
                            "role": ("exposed" if k % 2 else "not_exposed") if name == "contrast" else np.nan, "match_id": 2000000 + k, "period": 1,
                            "time_start": "00:12:34.50", "phase": "low_block", "gap": 12.0, "p_expo_geometry": .3})
        pd.DataFrame(sel).to_csv(res / "clip_selection.csv", index=False)
        cs = pd.DataFrame([{"category": cat, "role_label": f"role {k}", "role": np.nan, "match_id": 2000000 + 10 * i + k, "period": 1,
                            "time_start": "12:34.5", "clock": "P1 12:34", "caveat": "low expectation" if k == 0 else np.nan, "phase": "low_block", "gap": 9.0, "p_expo_geometry": .4}
                           for i, (cat, n) in enumerate((("Organized defence", 5), ("Defensive transitions", 3), ("Set pieces", 2))) for k in range(n)])
        cs.to_csv(res / "clip_selection_coach.csv", index=False)
        main(res)
        made = sorted(p.name for p in (res / "video").glob("*.png"))
        assert len(made) == 7 and (res / "readme_fig2_candidate.png").exists(), made
        assert all(p.stat().st_size > 15000 for p in (res / "video").glob("*.png"))
        # a missing input is skipped, not fatal
        v7(res, res / "video")            # coach file present: coach layout
        (res / "clip_selection_coach.csv").unlink()
        v7(res, res / "video")            # falls back to the full-profile file
        (res / "clip_selection.csv").unlink()
        v7(res, res / "video")            # missing input is skipped, not fatal
    print("selftest ok: all figure functions ran on SIMULATED CSVs; this checks the plotting code only, not any result.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else main(RES)
