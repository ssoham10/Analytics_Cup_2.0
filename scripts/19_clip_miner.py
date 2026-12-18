"""Clip miner: stated-rule selection of moments from results/clip_candidates_scored.csv, rendered from tracking frames.

    python scripts/19_clip_miner.py --selftest
    python scripts/19_clip_miner.py --no-render                      # selection only
    python scripts/19_clip_miner.py                                  # coach cut (default 5 / 3 / 2 clips), PNG + GIF
    python scripts/19_clip_miner.py --n-organized 6 --n-transitions 4 --n-setpieces 2
    python scripts/19_clip_miner.py --match-id 1899585 [--defending-team 867]   # single game (coach profile only)
    python scripts/19_clip_miner.py --keep-old | --no-gif | --gif-speed 0.5 | --seed N | --min-gap-s 60
    python scripts/19_clip_miner.py --profile full                   # the four 8-clip lists (expected, unexpected, no_option, contrast)

Needs results/clip_candidates_scored.csv from script 18.

TERMS (one spelling in code, file names, titles and CSV columns; see GLOSSARY.md): exposed / not_exposed, expected, unexpected,
no_option, contrast, set_piece_shot.
CLIP COUNTS (--n-*) are CLIPS per category. Roles fill in the order expected, unexpected, no_option, contrast (a pair = 2 clips) and
repeat round-robin; set pieces are shot-ending set plays. Underfilled slots are logged.
OUTPUT FOLDER is deleted and rewritten at the start of every render (--keep-old disables it), so no stale clips remain.
CLOCK: every clip carries the event match clock (period + mm:ss from time_start) in the title, file name and CSV ('clock'). Its offset to
broadcast footage is UNVERIFIED: check it on one known event.
CAVEAT column: 'unexpected' clips with gap >= 20 m or p < 0.05 are flagged as possible label quirks; contrast pairs are matched on
situation, not outcome.
SINGLE GAME (--match-id): candidates of that match only; the one-clip-per-match rule becomes spacing (--min-gap-s, same period) plus one
clip per phase_index; p comes from the out-of-fold models of script 18 (trained on other matches), so ranks are relative to the league
distribution, not to that game; only the 20 scored matches are available; underfilled slots are logged.


PROFILES. --profile coach (default) is the SHORT list for people with little time: 10 clips in three SkillCorner phase categories,
at most one clip per match (a contrast pair counts once), each candidate checked against the tracking before it is accepted:
  Organized defence (low / medium / high block): expected exposure 1, unexpected exposure 1, shot without a dangerous option 1,
      contrast pair 1 (2 clips)
  Defensive transitions (defending_transition, quick break): expected 1, unexpected 1, shot without a dangerous option 1
  Set pieces (defending_set_play): 2 shots from defended set pieces (the exposure lens does not apply to dead balls, so exposure is ignored)
  'Other phases' (chaotic, direct, disruption) stay in the tables, not in this cut. The category names are SkillCorner's phase labels,
  NOT a judgment of how well the defence was organised.
  Candidates are walked in rule order (ranked, or seeded random) and skipped, with the reason logged, when the carrier is > 1 m from the
  event position, fewer than 50% of the outfield defenders are detected in the window, or the match already has a clip.
--profile full keeps the four 8-clip lists below (analysis and video material). Nothing is hidden: the full eligible set stays in that CSV and the printed
eligible counts; the lists below are a stated rule applied with a fixed seed. CAP = 8 clips per list.

LISTS (one expectation model per list, stated; 'p' = out-of-fold P(exposure >= 1) from script 18):
  expected    exposed (expo >= 1), HIGHEST p_expo_geometry: dangerous-easy options in situations where the model expects them
               (location + phase + score state + carrier-to-line gap). Quotas block 3 / transition 3 / chaotic 2.
  unexpected   exposed, LOWEST p_expo_geometry: exposure despite a low expectation even after the gap. Same quotas. p_expo_situation
               (no gap) is shown in the table, not used for ranking. 'Surprising' = unexplained by the model, not a defensive error.
  no_option  lead_to_shot = 1 but exposure 0 ("what the exposure lens misses"). Seeded RANDOM draw, quotas block 2 / transition 2 /
               chaotic 1 / dead_ball 1 / not_modelled 2 (not_modelled = phases where SkillCorner never sets the label, or levels
               excluded in 18). If end_type contains 'shot' values, only those possessions are eligible (the possession that ends in
               the shot); otherwise the caveat is printed: lead_to_shot labels the whole sequence.
  contrast     4 pairs (8 clips): within the SAME match, same defending team, same phase group and x-third, |gap difference| <= 3 m,
               one possession exposed, one not. Nearest-gap partner, one pair per match, quotas block 2 / transition 1 / chaotic 1,
               seeded random draw among eligible pairs. No cross-match fallback.
  DEAD BALL (defending_set_play) is excluded from expected / unexpected / contrast (the exposure lens does not apply, journal 13) and
  kept as its own stratum in no_option. At most 2 clips per match per list; leftover quota is filled from the other strata.

RENDERING (attacker-oriented frame, attackers go +x; orientation = tracking x,y times the sign of the event's attacking_side, journal 09):
  filled = detected by tracking, hollow = extrapolated; dashed line = second-deepest of the 11 defenders (GK included); green rings =
  dangerous-not-difficult passing options linked to the possession (match_id + associated_player_possession_event_id); black ring =
  carrier. Checks printed: carrier position at the possession start vs the event x_start / y_start (share within 1 m), tracking line vs
  last_defensive_line_x_start, share of outfield defenders detected in the clip window. Window: 1 s before the possession start to 1 s
  after its end (at most 8 s). Clips come from the provided tracking, not video. Options are SkillCorner model outputs.
"""
import argparse
import importlib.util
import json
import sys
import shutil
import tempfile
import textwrap
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


g17 = _load("br17", "17_exposure_shot_bridge.py")
g4 = g17.g4
RES = ROOT / "results"
CAP, PER_MATCH, GAP_TOL = 8, 2, 3.0
QUOTA_EXPO = {"block": 3, "transition": 3, "chaotic": 2}
QUOTA_SHOT = {"block": 2, "transition": 2, "chaotic": 1, "dead_ball": 1, "not_modelled": 2}
QUOTA_PAIR = {"block": 2, "transition": 1, "chaotic": 1}
MIN_DETECT, DEPTH = 0.5, 40
UNEXPECTED_MAX_GAP = 20.0   # unexpected clips only below this carrier-to-line gap (larger gaps are mostly label quirks)
ROLE_LABEL = {"expected": "Expected exposure: dangerous option where they usually occur",
              "unexpected": "Unexpected exposure: the model expected none",
              "no_option": "Shot without a dangerous passing option",
              "set_piece_shot": "Shot from a defended set piece",
              "contrast_exposed": "Same situation, WITH a dangerous option", "contrast_not_exposed": "Same situation, WITHOUT one"}
DEFAULT_N = {"Organized defence": 5, "Defensive transitions": 3, "Set pieces": 2}      # CLIPS per category
ROLE_ORDER = [("expected", 1), ("unexpected", 1), ("no_option", 1), ("contrast", 2)]       # (role, clips it uses; a pair = 2)


def alloc(n):
    """Spread n clips over the roles in fixed order, round-robin; a contrast pair costs 2 and is skipped when 1 clip is left."""
    out, rem = {k: 0 for k, _ in ROLE_ORDER}, int(n)
    while rem > 0:
        moved = False
        for k, cost in ROLE_ORDER:
            if cost <= rem:
                out[k] += 1
                rem -= cost
                moved = True
            if rem == 0:
                break
        if not moved:
            break
    return out


def make_slots(counts=None):
    n = {**DEFAULT_N, **(counts or {})}
    assert set(n) == set(DEFAULT_N) and all(v >= 0 for v in n.values()), n
    slots = []
    for cat in ("Organized defence", "Defensive transitions"):
        slots += [(cat, role, k) for role, k in alloc(n[cat]).items() if k]
    if n["Set pieces"]:
        slots.append(("Set pieces", "set_piece_shot", n["Set pieces"]))
    return slots


SIDE = {"left_to_right": 1, "right_to_left": -1}
LX = "last_defensive_line_x_start"
SHOW = ["list", "rank", "pair_id", "role", "match_id", "event_id", "period", "time_start", "stratum", "phase", "third", "gap",
        "expo_count", "lead_to_shot", "p_expo_situation", "p_expo_geometry", "def_team", "team_id", "player_id", "frame_start"]


# ---------------------------------------------------------------- selection
def add_stratum(c):
    c = c.copy()
    c["stratum"] = np.where(c["dead_ball_phase"] == 1, "dead_ball", np.where(~c["modelled"].astype(bool), "not_modelled", c["pgroup"]))
    return c


def _scale_quotas(quotas, n_total):
    """Take quotas in order until n_total is used up (so a cap below the quota sum keeps the first strata whole)."""
    out, rem = {}, n_total
    for k, v in quotas.items():
        out[k] = min(v, rem)
        rem -= out[k]
    return out


def quota_pick(d, quotas, n_total, per_match, sort_col=None, ascending=True, rng=None):
    """Row labels of d, chosen by stratum quota then filled from the rest; at most per_match per match. Deterministic."""
    quotas = _scale_quotas(quotas, n_total)
    if sort_col:
        d = d.sort_values([sort_col, "match_id", "event_id"], ascending=[ascending, True, True], kind="mergesort")
    else:
        d = d.iloc[rng.permutation(len(d))]
    chosen, cm = [], Counter()
    seen = set()
    for s, q in quotas.items():
        n = 0
        sub = d[d["stratum"] == s]
        for i, m in zip(sub.index, sub["match_id"]):
            if n >= q:
                break
            if cm[m] >= per_match:
                continue
            chosen.append(i), seen.add(i)
            cm[m] += 1
            n += 1
    for i, m in zip(d.index, d["match_id"]):
        if len(chosen) >= n_total:
            break
        if i in seen or cm[m] >= per_match:
            continue
        chosen.append(i), seen.add(i)
        cm[m] += 1
    return chosen[:n_total]


def contrast_pairs(d, tol=GAP_TOL):
    """Exposed / not-exposed possessions of the same match, defending team, phase group and third, nearest gap within tol."""
    rows = []
    for (m, dt, pg, th), g in d.groupby(["match_id", "def_team", "pgroup", "third"], sort=True):
        E, N = g[g["expo_flag"] == 1], g[g["expo_flag"] == 0]
        if E.empty or N.empty:
            continue
        used = set()
        for i in E.index:
            cand = N[~N.index.isin(used)]
            dg = (cand["gap"] - E.loc[i, "gap"]).abs()
            dg = dg[dg <= tol]
            if len(dg):
                j = dg.idxmin()
                used.add(j)
                rows.append({"e": i, "n": j, "match_id": m, "stratum": pg, "gap_diff": float(dg[j]), "event_id": E.loc[i, "event_id"]})
    return pd.DataFrame(rows, columns=["e", "n", "match_id", "stratum", "gap_diff", "event_id"])


def select_all(c, seed=0, cap=CAP):
    c = add_stratum(c.reset_index(drop=True))
    rng = np.random.default_rng(seed)
    ok = c["modelled"].astype(bool) & (c["dead_ball_phase"] == 0) & c["gap"].notna()
    parts, elig = [], {}

    def add(idx, name, **extra):
        t = c.loc[idx].copy()
        t["list"], t["rank"] = name, np.arange(1, len(t) + 1)
        for k, v in extra.items():
            t[k] = v
        parts.append(t)

    ex = c[ok & (c["expo_flag"] == 1)]
    elig["expected"] = elig["unexpected"] = ex["stratum"].value_counts().to_dict()
    add(quota_pick(ex, QUOTA_EXPO, cap, PER_MATCH, "p_expo_geometry", ascending=False), "expected")
    add(quota_pick(ex[ex["gap"] < UNEXPECTED_MAX_GAP], QUOTA_EXPO, cap, PER_MATCH, "p_expo_geometry", ascending=True), "unexpected")
    ms = c[(c["lead_to_shot"] == 1) & (c["expo_flag"] == 0)]
    note = ""
    if "end_type" in c.columns and c["end_type"].astype(str).str.contains("shot", case=False).any():
        ms = ms[ms["end_type"].astype(str).str.contains("shot", case=False)]
        note = "restricted to possessions whose end_type contains 'shot'"
    else:
        note = "NO end_type value contains 'shot': lead_to_shot labels the whole sequence, so clips need not show the shooter's possession"
    elig["no_option"] = ms["stratum"].value_counts().to_dict()
    add(quota_pick(ms, QUOTA_SHOT, cap, PER_MATCH, rng=rng), "no_option")
    pairs = contrast_pairs(c[ok])
    elig["contrast (pairs)"] = pairs["stratum"].value_counts().to_dict() if len(pairs) else {}
    if len(pairs):
        pairs = pairs.reset_index(drop=True)
        pairs["match_id"] = pairs["match_id"].astype(int)
        pick = quota_pick(pairs.assign(event_id=pairs["event_id"].astype(str)), QUOTA_PAIR, cap // 2, 1, rng=rng)
        for k, pi in enumerate(pick, 1):
            p = pairs.loc[pi]
            for role, idx in (("exposed", p["e"]), ("not_exposed", p["n"])):
                add([idx], "contrast", pair_id=k, role=role)
                parts[-1]["rank"] = k
    sel = pd.concat(parts, ignore_index=True)
    for col in ("pair_id", "role"):
        if col not in sel:
            sel[col] = np.nan
    return sel, elig, note


def attach_event_fields(clips, ev):
    pp = ev[(ev["event_type"] == "player_possession") & ev["lead_to_shot"].notna()].copy()
    pp["pid"] = pp["match_id"].astype(str) + "|" + pp["event_id"].astype(str)
    assert pp["pid"].is_unique, "possession keys not unique"
    c = clips.copy()
    c["pid"] = c["match_id"].astype(str) + "|" + c["event_id"].astype(str)
    assert c["pid"].is_unique, "clip table keys not unique"
    add = [x for x in ["attacking_side", LX, "end_type", "phase_index", "frame_end"] if x in pp.columns and x not in c.columns]
    assert "attacking_side" in add or "attacking_side" in c.columns, "attacking_side missing"
    m = c.merge(pp[["pid"] + add], on="pid", how="left", validate="one_to_one")
    assert len(m) == len(c), "merge changed the row count"
    assert m["attacking_side"].notna().all(), f"{int(m['attacking_side'].isna().sum())} clip rows lack attacking_side after the merge"
    assert set(m["attacking_side"].unique()) <= set(SIDE), f"unknown attacking_side values {m['attacking_side'].unique()}"
    return m


def coach_category(phase):
    s = str(phase).lower()
    if "set_play" in s or "set play" in s:
        return "Set pieces"
    if "transition" in s or "quick_break" in s or "quick break" in s:
        return "Defensive transitions"
    if "block" in s:
        return "Organized defence"
    return "Other phases"


def select_coach(c, seed=0, counts=None):
    """Ordered candidate units per coach slot. A unit is a list of row labels (a contrast pair has two)."""
    c = add_stratum(c.reset_index(drop=True))
    c["category"] = c["phase"].map(coach_category)
    rng = np.random.default_rng(seed)
    ok = c["modelled"].astype(bool) & (c["dead_ball_phase"] == 0) & c["gap"].notna()
    if "end_type" in c.columns and c["end_type"].astype(str).str.contains("shot", case=False).any():
        shot_end = c["end_type"].astype(str).str.contains("shot", case=False)
        note = "shots restricted to possessions whose end_type contains 'shot'"
    else:
        shot_end = pd.Series(True, index=c.index)
        note = "NO end_type value contains 'shot': lead_to_shot labels the whole sequence"
    pairs = contrast_pairs(c[ok])
    if len(pairs):
        pairs["category"] = c.loc[pairs["e"], "category"].to_numpy()
    slots = []
    for cat, kind, n in make_slots(counts):
        if kind in ("expected", "unexpected"):
            d = c[ok & (c["expo_flag"] == 1) & (c["category"] == cat)].sort_values(
                ["p_expo_geometry", "match_id", "event_id"], ascending=[kind == "unexpected", True, True], kind="mergesort")
            if kind == "unexpected":
                d = d[d["gap"] < UNEXPECTED_MAX_GAP]
            units, elig = [[i] for i in d.index[:DEPTH]], len(d)
        elif kind == "no_option":
            d = c[(c["lead_to_shot"] == 1) & (c["expo_flag"] == 0) & (c["category"] == cat) & shot_end]
            d = d.iloc[rng.permutation(len(d))]
            units, elig = [[i] for i in d.index[:DEPTH]], len(d)
        elif kind == "set_piece_shot":
            d = c[(c["category"] == cat) & (c["lead_to_shot"] == 1) & shot_end]
            d = d.iloc[rng.permutation(len(d))]
            units, elig = [[i] for i in d.index[:DEPTH]], len(d)
        else:
            pp_ = pairs[pairs["category"] == cat] if len(pairs) else pairs
            pp_ = pp_.iloc[rng.permutation(len(pp_))] if len(pp_) else pp_
            units, elig = [[int(r["e"]), int(r["n"])] for _, r in pp_.head(DEPTH).iterrows()], len(pp_)
        slots.append({"category": cat, "kind": kind, "n": n, "units": units, "eligible": elig})
    return c, slots, note


def _unit_key(rows):
    secs = [to_sec(t) for t in rows["time_start"]]
    return int(rows["period"].iloc[0]), min(secs), max(secs)


def finalise(c, slots, check, single=False, min_gap_s=60.0):
    """Walk each slot's candidates in order; accept the first units that pass check.
    Whole league: at most one clip per match. Single game: no unit within min_gap_s of an accepted one (same period)
    and no phase_index (phase sequence) already used."""
    used, taken, phases = set(), [], set()
    picks, log, rank, pair_id = [], [], 0, 0
    for sl in slots:
        got = 0
        for unit in sl["units"]:
            if got >= sl["n"]:
                break
            rows = c.loc[unit]
            m = rows["match_id"].iloc[0]
            why, ph = None, set()
            if not single:
                why = "match already has a clip" if m in used else None
            else:
                per, t0, t1 = _unit_key(rows)
                if not (np.isfinite(t0) and np.isfinite(t1)):
                    why = "no usable match clock"
                elif any(p == per and t0 < b + min_gap_s and t1 > a - min_gap_s for p, a, b in taken):
                    why = f"spacing: within {min_gap_s:.0f} s of an accepted clip"
                if why is None and "phase_index" in rows.columns:
                    ph = {(m, v) for v in rows["phase_index"].dropna()}
                    if ph & phases:
                        why = "phase sequence already has a clip"
            if why:
                log.append({"category": sl["category"], "kind": sl["kind"], "match_id": m, "event_id": rows["event_id"].iloc[0], "reason": why})
                continue
            items = []
            for k, (_, r) in enumerate(rows.iterrows()):
                r = r.copy()
                role = ("contrast_exposed" if k == 0 else "contrast_not_exposed") if sl["kind"] == "contrast" else sl["kind"]
                r["list"], r["category"], r["role_label"] = sl["kind"], sl["category"], ROLE_LABEL[role]
                r["role"] = ("exposed" if k == 0 else "not_exposed") if sl["kind"] == "contrast" else np.nan
                r["clock"], r["caveat"] = clock_label(r), caveat(r)
                items.append(r)
            try:
                ok_, payload = check(items)
            except AssertionError as e:
                ok_, payload = False, f"data problem: {e}"
            if not ok_:
                log.append({"category": sl["category"], "kind": sl["kind"], "match_id": m, "event_id": rows["event_id"].iloc[0], "reason": payload})
                continue
            rank += 1
            pair_id += sl["kind"] == "contrast"
            for r, pl in zip(items, payload):
                r["rank"], r["pair_id"] = rank, (pair_id if sl["kind"] == "contrast" else np.nan)
                picks.append((r, pl))
            used.add(m)
            if single:
                taken.append(_unit_key(rows))
                phases |= ph
            got += 1
        if got < sl["n"]:
            log.append({"category": sl["category"], "kind": sl["kind"], "match_id": np.nan, "event_id": np.nan,
                        "reason": f"slot underfilled: {got} of {sl['n']} (eligible {sl['eligible']}, candidates walked {len(sl['units'])})"})
    return picks, pd.DataFrame(log, columns=["category", "kind", "match_id", "event_id", "reason"])


# ---------------------------------------------------------------- rendering
def _norm(s):
    return s.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)


def option_index(ev):
    """{(match_id, possession event_id): passing_option rows that are dangerous and not difficult}."""
    po = ev[ev["event_type"] == "passing_option"]
    po = po[g4.is_true(po["dangerous"]) & ~g4.is_true(po["difficult_pass_target"])].copy()
    po["k"] = po["match_id"].astype(str) + "|" + _norm(po["associated_player_possession_event_id"])
    cols = ["player_id", "frame_start", "frame_end"]
    for c in cols:
        po[c] = pd.to_numeric(po[c], errors="coerce")
    return {k: g[cols].dropna().astype(int) for k, g in po.groupby("k")}


def to_sec(ts):
    """'HH:MM:SS.ff' or 'MM:SS.f' -> seconds; NaN if unparseable."""
    if ts is None or pd.isna(ts):
        return np.nan
    try:
        parts = [float(x) for x in str(ts).split(":")]
    except ValueError:
        return np.nan
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec


def clip_data(assets, r, opts):
    """Everything needed to draw a clip: per-frame oriented positions, last line, option players. Fail loud on bad joins."""
    s = SIDE[r["attacking_side"]]
    per, f0 = int(r["period"]), int(r["frame_start"])
    f1 = int(r["frame_end"]) if pd.notna(r.get("frame_end", np.nan)) else f0 + 20
    pre = 50 if str(r.get("phase")) in ("defending_transition", "defending_quick_break", "defending_set_play") else 10   # frames at 10 Hz: 5 s pre-roll for transitions, 1 s otherwise
    a, b = f0 - pre, min(max(f1, f0 + 20) + 10, f0 + 150)
    P = assets["players"]
    sub = P[(P["period"] == per) & (P["frame"] >= a) & (P["frame"] <= b)].copy()
    assert len(sub), f"no tracking frames for period {per}, frames {a}-{b}"
    sub["team"] = sub["player_id"].map(assets["team"])
    assert sub["team"].notna().all(), "tracking players missing from lineup"
    sub["xo"], sub["yo"] = sub["x"] * s, sub["y"] * s
    sub["det"] = sub["is_detected"].map(lambda v: 1.0 if v is True or v == 1 else 0.0)
    sub["gk"] = sub["player_id"].isin(assets["gk"])
    att_team = int(r["team_id"])
    ball = assets["ball"]
    ball = ball[(ball["period"] == per) & (ball["frame"] >= a) & (ball["frame"] <= b)].set_index("frame")
    frames = []
    for f, g in sub.groupby("frame", sort=True):
        at, de = g[g["team"] == att_team], g[g["team"] != att_team]
        assert len(de) >= 2, "fewer than 2 defenders in a frame"
        line = float(np.sort(de["xo"].to_numpy())[-2])       # defenders' own goal is at +x: second-deepest = second largest
        on = opts[(opts["frame_start"] <= f) & (opts["frame_end"] >= f)]["player_id"].tolist() if len(opts) else []
        bx = ball["bx"].get(f, np.nan) if len(ball) else np.nan
        by = ball["by"].get(f, np.nan) if len(ball) else np.nan
        frames.append({"frame": int(f), "att": at[["player_id", "xo", "yo", "det"]].reset_index(drop=True),
                       "def": de[["player_id", "xo", "yo", "det", "gk"]].reset_index(drop=True), "line": line,
                       "options": set(int(x) for x in on), "ball": (bx * s, by * s)})
    f0row = next((x for x in frames if x["frame"] == f0), None)
    assert f0row is not None, "possession start frame not in tracking window"
    car = f0row["att"][f0row["att"]["player_id"] == int(r["player_id"])]
    chk = {"carrier_err_m": float(np.hypot(car["xo"].iloc[0] - r["x_start"], car["yo"].iloc[0] - r["y_start"])) if len(car) else np.nan,
           "line_err_m": float(abs(f0row["line"] - r[LX])) if LX in r and pd.notna(r[LX]) else np.nan}
    bx0, by0 = f0row["ball"]
    chk["ball_carrier_m"] = float(np.hypot(bx0 - car["xo"].iloc[0], by0 - car["yo"].iloc[0])) if len(car) and np.isfinite(bx0) and np.isfinite(by0) else np.nan
    ts = sub.loc[sub["frame"] == f0, "timestamp"].dropna() if "timestamp" in sub.columns else []
    chk["t_track_s"] = to_sec(ts.iloc[0]) if len(ts) else np.nan
    chk["t_event_s"], chk["period"] = to_sec(r.get("time_start", np.nan)), per
    outf = sub[(sub["team"] != att_team) & ~sub["gk"]]
    chk["def_detected_share"] = float(outf["det"].mean()) if len(outf) else np.nan
    return {"frames": frames, "f0": f0, "carrier": int(r["player_id"]), "check": chk, "pitch": assets["pitch"]}


def draw_pitch(ax, L, W):
    from matplotlib.patches import Circle, Rectangle
    ax.set_facecolor("#f4f4f0")
    ax.add_patch(Rectangle((-L / 2, -W / 2), L, W, fill=False, lw=1, ec="grey"))
    ax.plot([0, 0], [-W / 2, W / 2], color="grey", lw=0.8)
    ax.add_patch(Circle((0, 0), 9.15, fill=False, ec="grey", lw=0.8))
    for sgn in (-1, 1):
        x0 = L / 2 - 16.5 if sgn > 0 else -L / 2
        ax.add_patch(Rectangle((x0, -20.15), 16.5, 40.3, fill=False, ec="grey", lw=0.8))
        x1 = L / 2 - 5.5 if sgn > 0 else -L / 2
        ax.add_patch(Rectangle((x1, -9.16), 5.5, 18.32, fill=False, ec="grey", lw=0.8))
    ax.set_xlim(-L / 2 - 2, L / 2 + 2)
    ax.set_ylim(-W / 2 - 2, W / 2 + 2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_frame(ax, fr, data, label="", k=None, trail=10):
    """k = index of fr in data['frames']; if given, the last `trail` frames of the carrier and the ball are drawn as thin trails."""
    L, W = data["pitch"]
    draw_pitch(ax, L, W)
    if k is not None and k > 0:
        past = data["frames"][max(0, k - trail):k + 1]
        cp = [(f["att"].loc[f["att"]["player_id"] == data["carrier"], ["xo", "yo"]].to_numpy()) for f in past]
        cp = np.vstack([x for x in cp if len(x)]) if any(len(x) for x in cp) else np.empty((0, 2))
        if len(cp) > 1:
            ax.plot(cp[:, 0], cp[:, 1], color="black", lw=1.0, alpha=0.5, zorder=2)
        bp = np.array([f["ball"] for f in past], float)
        bp = bp[np.isfinite(bp).all(axis=1)]
        if len(bp) > 1:
            ax.plot(bp[:, 0], bp[:, 1], color="grey", lw=1.0, ls=":", alpha=0.8, zorder=2)
    for key, col in (("att", "tab:blue"), ("def", "tab:red")):
        d = fr[key]
        det = d["det"].to_numpy() > 0.5
        ax.scatter(d["xo"][det], d["yo"][det], c=col, s=55, zorder=3)
        ax.scatter(d["xo"][~det], d["yo"][~det], facecolors="white", edgecolors=col, s=55, linewidths=1.3, zorder=3)
    at = fr["att"]
    c = at[at["player_id"] == data["carrier"]]
    if len(c):
        ax.scatter(c["xo"], c["yo"], facecolors="none", edgecolors="black", s=190, linewidths=1.8, zorder=4)
    o = at[at["player_id"].isin(fr["options"])]
    if len(o):
        ax.scatter(o["xo"], o["yo"], facecolors="none", edgecolors="#1a9850", s=260, linewidths=2.2, zorder=4)
    ax.axvline(fr["line"], color="tab:red", ls="--", lw=1.1, alpha=0.8, zorder=2)
    bx, by = fr["ball"]
    if np.isfinite(bx) and np.isfinite(by):
        ax.scatter([bx], [by], c="black", s=18, zorder=5)
    ax.set_title(f"{label}t = {(fr['frame'] - data['f0']) / 10:+.1f} s", fontsize=8)


def render_png(data, head, foot, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fr = data["frames"]
    i0 = next(i for i, x in enumerate(fr) if x["frame"] == data["f0"])
    picks = sorted({0, i0, (i0 + len(fr) - 1) // 2, len(fr) - 1})
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, i in zip(axes.ravel(), picks):
        ax.axis("on")
        draw_frame(ax, fr[i], data, "possession start, " if i == i0 else "", k=i)
    ck = data["check"]
    fig.suptitle(head, fontsize=10, y=0.985, va="top")
    legend = ("filled = detected, hollow = extrapolated | dashed line = 2nd-deepest of the 11 defenders | green rings = dangerous, easy options "
              "(SkillCorner model output) | black ring = carrier | attackers move left to right | "
              f"defenders detected in window: {ck['def_detected_share']:.0%} | clock = event match clock, broadcast offset unverified")
    fig.text(0.5, 0.01, wrap(foot, 170) + "\n" + wrap(legend, 170), ha="center", va="bottom", fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.subplots_adjust(hspace=0.35, top=0.86)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def render_gif(data, title, path, step=2, speed=1.0):
    """step = take every step-th frame (10 Hz tracking); speed 1.0 = real time, 0.5 = half speed. title may have several lines."""
    fps = (10.0 / step) * speed
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fr = data["frames"][::step]
    fig, ax = plt.subplots(figsize=(9, 6.4))
    fig.subplots_adjust(top=0.80, bottom=0.03, left=0.03, right=0.97)

    def upd(k):
        ax.clear()
        draw_frame(ax, fr[k], data, k=k * step)
        ax.set_title(f"{title}\nt = {(fr[k]['frame'] - data['f0']) / 10:+.1f} s", fontsize=8)
    FuncAnimation(fig, upd, frames=len(fr)).save(str(path), writer=PillowWriter(fps=fps))
    plt.close(fig)


def wrap(text, width):
    return "\n".join(sum((textwrap.wrap(p, width, break_long_words=False) or [""] for p in str(text).split("\n")), []))


def clock_label(r):
    """'P2 82:04' = period + match clock (mm:ss) from the event time_start. Offset to broadcast footage is UNVERIFIED."""
    t = to_sec(r.get("time_start", np.nan))
    return "n/a" if not np.isfinite(t) else f"P{int(r['period'])} {int(t // 60):02d}:{int(t % 60):02d}"


def clock_slug(r):
    t = to_sec(r.get("time_start", np.nan))
    return "Pxx_na" if not np.isfinite(t) else f"P{int(r['period'])}_{int(t // 60):02d}m{int(t % 60):02d}s"


def caveat(r):
    out = []
    if r.get("list") == "unexpected":
        g, p = r.get("gap", np.nan), r.get("p_expo_geometry", np.nan)
        if pd.notna(p) and p < 0.05:
            out.append("low expectation (p < 0.05): the model expected no dangerous option here; check the clip before reading it as a defensive error")
    if r.get("list") == "contrast":
        out.append("pair matched on situation, not on outcome")
    return "; ".join(out)


def clip_head(r):
    return f"{r['category']} | {r['role_label']}" if isinstance(r.get("role_label"), str) else f"{r['list']} #{int(r['rank'])}"


def clip_where(r):
    gap = f"{r['gap']:.0f} m" if pd.notna(r["gap"]) else "n/a"
    return f"match {r['match_id']} | {clock_label(r)} (event clock) | {r['phase']} | {r['third']} | gap {gap}"


def clip_foot(r):
    ps = f"p_situation {r['p_expo_situation']:.2f} / p_geometry {r['p_expo_geometry']:.2f}" if pd.notna(r["p_expo_geometry"]) else "not modelled"
    cv = caveat(r)
    return f"exposure count {int(r['expo_count'])} | shot {int(r['lead_to_shot'])} | {ps}" + (f" | CAVEAT: {cv}" if cv else "")


def _slug(x):
    return str(x).lower().replace(" ", "_")


def render_one(r, data, opts, outdir, gif=False, speed=1.0):
    sub = _slug(r["category"]) if isinstance(r.get("category"), str) else r["list"]
    role = f"_{r['role']}" if isinstance(r.get("role"), str) else ""
    name = f"{int(r['rank']):02d}{role}_{r['list']}_{r['match_id']}_{clock_slug(r)}_{str(r['event_id']).replace('|', '_')}"
    png = Path(outdir) / sub / f"{name}.png"
    render_png(data, wrap(clip_head(r), 120) + "\n" + wrap(clip_where(r), 120), clip_foot(r), png)
    if gif:
        render_gif(data, wrap(clip_head(r), 105) + "\n" + wrap(clip_where(r), 105), png.with_suffix(".gif"), speed=speed)
    return {"list": r["list"], "category": r.get("category", ""), "rank": r["rank"], "match_id": r["match_id"], "event_id": r["event_id"],
            "clock": clock_label(r), "caveat": caveat(r), "png": str(png), "options_linked": len(opts), "expo_count": r["expo_count"], **data["check"]}


def opts_for(opts_idx, r):
    return opts_idx.get(f"{r['match_id']}|{str(r['event_id']).replace('.0', '')}", pd.DataFrame(columns=["player_id", "frame_start", "frame_end"]))


def render_selected(sel, assets_for, opts_idx, outdir, gif=False, speed=1.0):
    rows = []
    for _, r in sel.iterrows():
        opts = opts_for(opts_idx, r)
        data = clip_data(assets_for(int(r["match_id"])), r, opts)
        rows.append(render_one(r, data, opts, outdir, gif, speed))
    return pd.DataFrame(rows)


def make_check(assets_for, opts_idx, min_detect=MIN_DETECT):
    """check(items) for finalise: every clip of the unit must align (carrier within 1 m) and be mostly observed."""
    def check(items):
        out = []
        for r in items:
            opts = opts_for(opts_idx, r)
            data = clip_data(assets_for(int(r["match_id"])), r, opts)
            ck = data["check"]
            if not ck["carrier_err_m"] < 1.0:
                return False, f"carrier {ck['carrier_err_m']:.1f} m from the event position"
            if not ck["def_detected_share"] >= min_detect:
                return False, f"only {ck['def_detected_share']:.0%} of outfield defenders detected"
            out.append((data, opts))
        return True, out
    return check


def report_checks(man):
    c = man["carrier_err_m"]
    print(f"   carrier position vs event x_start/y_start: {int((c < 1).sum())} of {int(c.notna().sum())} within 1 m (median {c.median():.2f} m)")
    l = man["line_err_m"]
    print(f"   tracking line (2nd-deepest of 11 defenders) vs last_defensive_line_x_start: median abs diff {l.median():.2f} m, "
          f"90th pct {l.quantile(.9):.2f} m, {int((l > 3).sum())} of {int(l.notna().sum())} above 3 m")
    e = man[man["expo_count"] > 0]
    print(f"   linked dangerous-easy options vs exposure count (exposed clips): equal in {int((e['options_linked'] == e['expo_count']).sum())} of {len(e)}, "
          f"at least one linked in {int((e['options_linked'] > 0).sum())}; non-exposed clips with a linked option: "
          f"{int(((man['expo_count'] == 0) & (man['options_linked'] > 0)).sum())} of {int((man['expo_count'] == 0).sum())}")
    b = man["ball_carrier_m"]
    print(f"   ball-to-carrier distance at the possession start: median {b.median():.1f} m, {int((b > 3).sum())} of {int(b.notna().sum())} above 3 m "
          f"({int(b.isna().sum())} without a ball position)")
    d = (man["t_event_s"] - man["t_track_s"]).dropna()
    if len(d):
        for per, g in d.groupby(man.loc[d.index, "period"]):
            q = g.quantile([.25, .5, .75])
            print(f"   event time_start minus tracking timestamp, period {int(per)}: median {q[.5]:.1f} s, IQR {q[.75] - q[.25]:.2f} s over {len(g)} clips "
                  "(a constant offset = different clock origin; a spread above ~0.5 s = misalignment)")
    else:
        print("   event time vs tracking timestamp: not comparable (no timestamps)")
    print(f"   defenders detected in window: median {man['def_detected_share'].median():.0%}, clips below 50%: {int((man['def_detected_share'] < .5).sum())}")
    if (c > 1).mean() > 0.1:
        print("WARNING: more than 10% of carriers are >1 m from the event position: orientation or frame alignment is suspect; do not use the clips.")


# ---------------------------------------------------------------- real data
def load_assets(mid, cache={}, keep=6):
    from defvuln.data import fetch, load_match_meta, parse_tracking, players_table
    if mid not in cache:
        meta = load_match_meta(mid)
        lu = players_table(meta)
        players, ball = parse_tracking(fetch(f"matches/{mid}/{mid}_tracking_extrapolated.jsonl"))
        L, W = float(meta.get("pitch_length", 105.0)), float(meta.get("pitch_width", 68.0))
        while len(cache) >= keep:
            cache.pop(next(iter(cache)))
        cache[mid] = {"players": players, "ball": ball, "pitch": (L, W),
                      "team": dict(zip(lu["id"].astype(int), lu["team_id"].astype(int))),
                      "gk": set(lu.loc[lu["player_role.acronym"] == "GK", "id"].astype(int))}
    return cache[mid]


def restrict(clips, match_id=None, team=None):
    c = clips
    if match_id is not None:
        c = c[c["match_id"].astype(int) == int(match_id)]
        assert len(c), (f"match {match_id} is not in clip_candidates_scored.csv: only the 20 scored matches are available "
                        "(a new match needs script 18's fitted models, which are not saved yet)")
    if team is not None:
        c = c[c["def_team"].astype(int) == int(team)]
        assert len(c), f"no possessions with defending team {team}"
    return c.reset_index(drop=True)


def prepare_outdir(path, keep_old=False):
    """Delete the old clip folder (R1: no stale 'organised'/'organized' leftovers) unless keep_old."""
    path = Path(path)
    assert path.name.startswith("clips"), f"refusing to clear {path}: folder name must start with 'clips'"
    if path.exists() and not keep_old:
        n = sum(1 for f in path.rglob("*") if f.is_file())
        shutil.rmtree(path)
        print(f"   cleared {path} ({n} old files); --keep-old keeps them")
    path.mkdir(parents=True, exist_ok=True)


def run(a):
    from defvuln.data import fetch
    single = a.match_id is not None
    assert a.profile == "coach" or not single, "--match-id needs --profile coach"
    assert a.defending_team is None or single, "--defending-team needs --match-id"
    path = RES / "clip_candidates_scored.csv"
    assert path.exists(), "run scripts/18_gap_model_and_replication.py first"
    clips = pd.read_csv(path, low_memory=False)
    index = json.load(open(fetch("matches.json")))
    ev = pd.concat([pd.read_csv(fetch(f"matches/{m['id']}/{m['id']}_dynamic_events.csv"), low_memory=False) for m in index], ignore_index=True)
    clips = attach_event_fields(clips, ev)
    assert "frame_end" in clips.columns and clips["frame_end"].notna().mean() > 0.99, "frame_end missing: clip windows would stop 3 s after the possession start"
    print(f"{len(clips)} possessions, modelled {int(clips['modelled'].sum())}; end_type values: "
          f"{clips['end_type'].value_counts().head(8).to_dict() if 'end_type' in clips else 'column absent'}; "
          f"phase_index {'present' if 'phase_index' in clips else 'ABSENT (no phase-sequence rule)'}")
    clips = restrict(clips, a.match_id, a.defending_team)
    if single:
        print(f"single game: match {a.match_id}, {len(clips)} possessions, exposed {int(clips['expo_flag'].sum())}, "
              f"shot-leading {int(clips['lead_to_shot'].sum())}")
    sfx = f"_match_{a.match_id}" if single else ""
    pd.set_option("display.width", 250)
    gif = a.gif if a.gif is not None else (a.profile == "coach")
    opts_idx = None if a.no_render else option_index(ev)
    if a.profile == "coach":
        counts = {"Organized defence": a.n_organized, "Defensive transitions": a.n_transitions, "Set pieces": a.n_setpieces}
        c, slots, note = select_coach(clips, a.seed, counts)
        print(f"\n{note}\nSlots (category / role x units):", [f"{s_['category']} / {s_['kind']} x{s_['n']}" for s_ in slots])
        print("Eligible per slot:", {f"{s_['category']} / {s_['kind']}": s_["eligible"] for s_ in slots})
        check = (lambda items: (True, [(None, None)] * len(items))) if a.no_render else make_check(load_assets, opts_idx)
        picks, log = finalise(c, slots, check, single=single, min_gap_s=a.min_gap_s)
        log.to_csv(RES / f"clip_selection_coach{sfx}_skipped.csv", index=False)
        print(f"\nskipped or underfilled ({len(log)}):\n", log.to_string(index=False) if len(log) else "  none")
        if not picks:
            raise SystemExit("no clip passed the rules; see the skipped list above")
        sel = pd.DataFrame([r for r, _ in picks])
        sel.to_csv(RES / f"clip_selection_coach{sfx}.csv", index=False)
        cols = ["category", "role_label", "rank", "pair_id", "match_id", "event_id", "clock", "phase", "third", "gap",
                "expo_count", "lead_to_shot", "p_expo_geometry", "def_team", "team_id", "caveat"]
        print(f"\n== coach cut: {len(sel)} clips from {sel['match_id'].nunique()} matches ==\n", sel[cols].round(3).to_string(index=False))
        print(f"written: {RES / f'clip_selection_coach{sfx}.csv'}")
        if a.no_render:
            return
        outdir = RES / f"clips_coach{sfx}"
        prepare_outdir(outdir, a.keep_old)
        rows = [render_one(r, pl[0], pl[1], outdir, gif, a.gif_speed) for r, pl in picks]
        man = pd.DataFrame(rows)
        man.to_csv(RES / f"clip_manifest_coach{sfx}.csv", index=False)
        report_checks(man)
        print(f"clips written under {outdir}; manifest {RES / f'clip_manifest_coach{sfx}.csv'}")
        return
    sel, elig, note = select_all(clips, a.seed, a.per_list)
    sel["clock"], sel["caveat"] = sel.apply(clock_label, axis=1), sel.apply(caveat, axis=1)
    print("\nEligible counts by stratum:", elig, f"\nno_option: {note}")
    sel.to_csv(RES / "clip_selection.csv", index=False)
    for name, g in sel.groupby("list", sort=False):
        print(f"\n== {name} ({len(g)} clips) ==\n", g[[c for c in SHOW if c in g.columns and c != 'list']].round(3).to_string(index=False))
    print(f"\nwritten: {RES / 'clip_selection.csv'}")
    if a.no_render:
        return
    prepare_outdir(RES / "clips", a.keep_old)
    man = render_selected(sel, load_assets, opts_idx, RES / "clips", gif, a.gif_speed)
    man.to_csv(RES / "clip_manifest.csv", index=False)
    report_checks(man)
    print(f"clips written under {RES / 'clips'}; manifest {RES / 'clip_manifest.csv'}")


# ---------------------------------------------------------------- selftest (simulated only)
def _fake_clips(M=10, per=400, seed=2):
    rng = np.random.default_rng(seed)
    n = M * per
    c = pd.DataFrame({"match_id": np.repeat(np.arange(M) + 100, per), "event_id": [f"{i}_{j}" for j in range(M) for i in range(per)]})
    c["def_team"] = np.where(rng.random(n) < .5, 1, 2)
    c["team_id"] = 3 - c["def_team"]
    c["phase"] = rng.choice(["low_block", "medium_block", "defending_transition", "chaotic", "defending_set_play", "high_block"], n,
                            p=[.2, .3, .1, .15, .1, .15]).astype(object)
    c["pgroup"] = c["phase"].map(g17.phase_group)
    c["dead_ball_phase"] = (c["phase"] == "defending_set_play").astype(int)
    c["modelled"] = c["phase"] != "high_block"
    c["third"] = rng.choice(["def", "mid", "att"], n)
    c["gap"] = rng.uniform(0, 50, n)
    p = np.where(c["modelled"], 0.4 * np.exp(-c["gap"] / 15), np.nan)
    c["p_expo_geometry"], c["p_expo_situation"] = p, p * rng.uniform(.7, 1.3, n)
    c["expo_flag"] = (rng.random(n) < np.nan_to_num(p)).astype(int)
    c["expo_count"] = c["expo_flag"] * rng.integers(1, 4, n)
    c["lead_to_shot"] = (rng.random(n) < 0.05 + 0.2 * c["expo_flag"]).astype(int)
    c["period"], c["time_start"], c["player_id"], c["frame_start"] = 1, "00:10:00.00", 7, 100
    return c


def selftest():
    c = _fake_clips()
    sel, elig, note = select_all(c, seed=1)
    sel2, _, _ = select_all(c, seed=1)
    pd.testing.assert_frame_equal(sel.reset_index(drop=True), sel2.reset_index(drop=True))          # deterministic given the seed
    sel3, _, _ = select_all(c, seed=2)
    assert not sel["event_id"].equals(sel3["event_id"]), "seed should change the random lists"
    assert set(sel["list"]) == {"expected", "unexpected", "no_option", "contrast"}
    for name, g in sel.groupby("list"):
        assert len(g) <= CAP, (name, len(g))
        if name != "contrast":
            assert g["match_id"].value_counts().max() <= PER_MATCH, name
    a, s_ = sel[sel["list"] == "expected"], sel[sel["list"] == "unexpected"]
    assert (a["expo_flag"] == 1).all() and (s_["expo_flag"] == 1).all() and (a["dead_ball_phase"] == 0).all() and (s_["dead_ball_phase"] == 0).all()
    assert a["p_expo_geometry"].min() > s_["p_expo_geometry"].max(), "expected must outrank unexpected on p_expo_geometry"
    assert a.groupby("stratum").size().to_dict() == QUOTA_EXPO and s_.groupby("stratum").size().to_dict() == QUOTA_EXPO
    m = sel[sel["list"] == "no_option"]
    assert (m["lead_to_shot"] == 1).all() and (m["expo_flag"] == 0).all() and "dead_ball" in set(m["stratum"]) and "not_modelled" in set(m["stratum"])
    ct = sel[sel["list"] == "contrast"]
    assert len(ct) == CAP and ct["pair_id"].nunique() == CAP // 2
    for _, g in ct.groupby("pair_id"):
        e, n = g[g["role"] == "exposed"].iloc[0], g[g["role"] == "not_exposed"].iloc[0]
        assert (e["match_id"], e["def_team"], e["pgroup"], e["third"]) == (n["match_id"], n["def_team"], n["pgroup"], n["third"])
        assert abs(e["gap"] - n["gap"]) <= GAP_TOL and e["expo_flag"] == 1 and n["expo_flag"] == 0 and e["dead_ball_phase"] == 0 and n["dead_ball_phase"] == 0
    assert ct.groupby("pair_id")["match_id"].first().is_unique, "one pair per match"
    assert "end_type" in note or "NO end_type" in note
    # end_type restriction
    c2 = c.copy()
    c2["end_type"] = np.where(c2.index % 3 == 0, "shot", "pass")
    s2, _, note2 = select_all(c2, seed=1)
    assert s2[s2["list"] == "no_option"]["end_type"].eq("shot").all() and "restricted" in note2
    assert _scale_quotas({"a": 2, "b": 1, "c": 1}, 3) == {"a": 2, "b": 1, "c": 0} and _scale_quotas({"a": 1}, 5) == {"a": 1}
    s_small, _, _ = select_all(c, seed=1, cap=4)
    assert s_small.groupby("list").size().max() <= 4
    print(f"selftest part 1 ok (quotas, per-match cap, determinism, expectation ordering, dead-ball exclusion, contrast-pair rules, end_type rule; eligible {elig})")

    # renderer on a simulated match: oriented positions mirrored into raw coordinates by attacking_side = right_to_left
    rng = np.random.default_rng(4)
    s = -1
    rows, ball = [], []
    for f in range(60, 260):
        for pid in range(1, 23):
            team1 = pid <= 11
            if team1:      # attackers (oriented frame): spread over the pitch, GK deep at -45
                xo = -45 if pid == 1 else -30 + 4 * pid + 0.02 * (f - 100)
            else:          # defenders, own goal at +x; GK at +45
                xo = 45 if pid == 12 else 5 + 3 * (pid - 12) + 0.01 * (f - 100)
            yo = ((pid * 7) % 40) - 20 + rng.normal(0, 0.05)
            rows.append({"period": 1, "frame": f, "player_id": pid, "x": xo * s, "y": yo * s, "is_detected": bool(pid % 3 != 0),
                         "timestamp": f"{int(f / 10 // 3600):02d}:{int((f / 10 % 3600) // 60):02d}:{(f / 10) % 60:05.2f}"})
        ball.append({"period": 1, "frame": f, "bx": (-30 + 4 * 5) * s, "by": ((5 * 7) % 40 - 20) * s})
    players = pd.DataFrame(rows)
    assets = {"players": players, "ball": pd.DataFrame(ball), "pitch": (105.0, 68.0),
              "team": {p: (1 if p <= 11 else 2) for p in range(1, 23)}, "gk": {1, 12}}
    f0 = 100
    car = players[(players["frame"] == f0) & (players["player_id"] == 5)].iloc[0]
    de = players[(players["frame"] == f0) & (players["player_id"] > 11)]
    r = pd.Series({"attacking_side": "right_to_left", "period": 1, "frame_start": f0, "frame_end": f0 + 25, "player_id": 5, "team_id": 1,
                   "x_start": car["x"] * s, "y_start": car["y"] * s, LX: float(np.sort((de["x"] * s).to_numpy())[-2]),
                   "list": "expected", "rank": 1, "match_id": 100, "event_id": "x_1", "period_": 1, "time_start": "00:00:10.00",
                   "phase": "low_block", "third": "mid", "gap": 12.0, "expo_count": 2, "lead_to_shot": 0,
                   "p_expo_situation": .2, "p_expo_geometry": .3, "role": np.nan})
    opts = pd.DataFrame({"player_id": [8], "frame_start": [f0 - 3], "frame_end": [f0 + 5]})
    data = clip_data(assets, r, opts)
    ck = data["check"]
    assert ck["carrier_err_m"] < 1e-6 and ck["line_err_m"] < 1e-6, ck                # orientation by attacking_side works
    f_first = data["frames"][0]
    assert f_first["att"]["xo"].max() < 20 and f_first["def"]["xo"].min() > 0, "oriented frame: attackers on the left half, defenders' goal at +x"
    assert any(8 in fr["options"] for fr in data["frames"]) and not any(8 in fr["options"] for fr in data["frames"][-5:])
    assert 0.3 < ck["def_detected_share"] < 1.0
    bad = r.copy()
    bad["x_start"] = bad["x_start"] + 5.0
    assert clip_data(assets, bad, opts)["check"]["carrier_err_m"] > 4.5, "a wrong event position must show up in the carrier check"
    with tempfile.TemporaryDirectory() as tmp:
        sel_r = pd.DataFrame([r])
        man = render_selected(sel_r, lambda mid: assets, {"100|x_1": opts}, Path(tmp), gif=True)
        png = Path(man["png"].iloc[0])
        assert png.exists() and png.stat().st_size > 20000 and png.with_suffix(".gif").exists(), man
        report_checks(man)
        r3 = r.copy()
        r3["category"], r3["role_label"], r3["list"], r3["gap"], r3["time_start"] = "Defensive transitions", ROLE_LABEL["unexpected"], "unexpected", 26.6, "82:04.1"
        r3["p_expo_geometry"] = 0.01
        r3["clock"], r3["caveat"] = clock_label(r3), caveat(r3)
        m3 = render_selected(pd.DataFrame([r3]), lambda mid: assets, {"100|x_1": opts}, Path(tmp), gif=True)
        assert "P1_82m04s" in m3["png"].iloc[0] and Path(m3["png"].iloc[0]).with_suffix(".gif").exists() and "low expectation" in m3["caveat"].iloc[0], m3.iloc[0].to_dict()
        assert Path(m3["png"].iloc[0]).parent.name == "defensive_transitions" and m3["clock"].iloc[0] == "P1 82:04"
    assert abs(ck["t_track_s"] - 10.0) < 1e-9 and abs(ck["t_event_s"] - 10.0) < 1e-9 and ck["ball_carrier_m"] < 5, ck
    assert to_sec("00:01:02.50") == 62.5 and abs(to_sec("82:04.1") - 4924.1) < 1e-9 and np.isnan(to_sec(np.nan)) and np.isnan(to_sec("x"))
    print("selftest part 2 ok: renderer on a SIMULATED match (orientation, line, option rings, carrier / ball / clock checks, PNG + GIF written)")

    # 3. coach profile: categories, one clip per match, rule order, detection walk, underfill logging
    assert [coach_category(x) for x in ("low_block", "medium_block", "high_block", "defending_transition", "defending_quick_break",
                                         "defending_set_play", "chaotic", "defending_direct", "disruption")] == \
           ["Organized defence"] * 3 + ["Defensive transitions"] * 2 + ["Set pieces"] + ["Other phases"] * 3
    c2 = _fake_clips(M=14, per=500)
    c2["end_type"] = np.where(c2["lead_to_shot"] == 1, "shot", "pass")
    cc, slots, note = select_coach(c2, seed=1)
    trivial = lambda items: (True, [(None, None)] * len(items))
    picks, log = finalise(cc, slots, trivial)
    sel = pd.DataFrame([r for r, _ in picks])
    assert len(sel) == 10 and sel["match_id"].nunique() == 9 and set(log["reason"]) <= {"match already has a clip"} and "restricted" in note, (len(sel), sel["match_id"].nunique(), log)
    assert sel.groupby("category").size().to_dict() == {"Defensive transitions": 3, "Organized defence": 5, "Set pieces": 2}
    assert not (sel["category"] == "Other phases").any() and (sel[sel["category"] == "Set pieces"]["dead_ball_phase"] == 1).all()
    top = cc[(cc["modelled"]) & (cc["dead_ball_phase"] == 0) & (cc["expo_flag"] == 1) & (cc["category"] == "Organized defence")]["p_expo_geometry"].max()
    assert abs(sel[(sel["list"] == "expected") & (sel["category"] == "Organized defence")]["p_expo_geometry"].iloc[0] - top) < 1e-12
    assert (sel[sel["list"] == "unexpected"]["gap"] < UNEXPECTED_MAX_GAP).all(), "unexpected clips must have gap < 20 m"
    lo_ = cc[(cc["modelled"]) & (cc["dead_ball_phase"] == 0) & (cc["expo_flag"] == 1) & (cc["category"] == "Organized defence") & (cc["gap"] < UNEXPECTED_MAX_GAP)]["p_expo_geometry"].min()
    assert abs(sel[(sel["list"] == "unexpected") & (sel["category"] == "Organized defence")]["p_expo_geometry"].iloc[0] - lo_) < 1e-12
    sh = sel[sel["list"].isin(["no_option", "set_piece_shot"])]
    assert (sh["lead_to_shot"] == 1).all() and (sh[sh["list"] == "no_option"]["expo_flag"] == 0).all()
    pr = sel[sel["list"] == "contrast"]
    assert len(pr) == 2 and pr["match_id"].nunique() == 1 and set(pr["role"]) == {"exposed", "not_exposed"} and pr["pair_id"].nunique() == 1
    assert abs(pr["gap"].iloc[0] - pr["gap"].iloc[1]) <= GAP_TOL and (pr["category"] == "Organized defence").all()
    first_match = cc.loc[slots[0]["units"][0][0], "match_id"]
    def reject_first(items):
        if items[0]["match_id"] == first_match and items[0]["list"] == "expected" and items[0]["category"] == "Organized defence":
            return False, "only 30% of outfield defenders detected"
        return True, [(None, None)] * len(items)
    picks2, log2 = finalise(cc, slots, reject_first)
    sel2 = pd.DataFrame([r for r, _ in picks2])
    got = sel2[(sel2["list"] == "expected") & (sel2["category"] == "Organized defence")]["event_id"].iloc[0]
    assert got != cc.loc[slots[0]["units"][0][0], "event_id"] and log2["reason"].str.contains("detected").any() and len(sel2) == 10
    picks3, log3 = finalise(cc, slots, lambda items: (False, "never passes") if items[0]["category"] == "Set pieces" else (True, [(None, None)] * len(items)))
    assert log3["reason"].str.contains("slot underfilled: 0 of 2").any() and len(picks3) == 8, (len(picks3), log3["reason"].unique())
    pd.testing.assert_frame_equal(sel.reset_index(drop=True), pd.DataFrame([r for r, _ in finalise(*select_coach(c2, seed=1)[:2], trivial)[0]]).reset_index(drop=True))
    print("selftest ok: part 3 coach profile (categories, 10 clips from 9 matches, rule order, one clip per match, detection walk, underfill log, determinism). "
          "No real data was used.")
    selftest_v2()


def selftest_v2():
    # R3: allocation of clips over roles
    assert alloc(5) == {"expected": 1, "unexpected": 1, "no_option": 1, "contrast": 1}
    assert alloc(3) == {"expected": 1, "unexpected": 1, "no_option": 1, "contrast": 0}
    assert alloc(8) == {"expected": 2, "unexpected": 2, "no_option": 2, "contrast": 1} and alloc(1) == {"expected": 1, "unexpected": 0, "no_option": 0, "contrast": 0}
    assert all(sum(k * (2 if r == "contrast" else 1) for r, k in alloc(n).items()) == n for n in range(0, 15) if n != 0) and sum(alloc(0).values()) == 0
    assert make_slots() == [("Organized defence", "expected", 1), ("Organized defence", "unexpected", 1), ("Organized defence", "no_option", 1),
                            ("Organized defence", "contrast", 1), ("Defensive transitions", "expected", 1), ("Defensive transitions", "unexpected", 1),
                            ("Defensive transitions", "no_option", 1), ("Set pieces", "set_piece_shot", 2)]
    trivial = lambda items: (True, [(None, None)] * len(items))
    c = _fake_clips(M=30, per=300)
    c["end_type"] = np.where(c["lead_to_shot"] == 1, "shot", "pass")
    want = {"Organized defence": 8, "Defensive transitions": 2, "Set pieces": 4}
    cc, slots, _ = select_coach(c, 1, want)
    sel = pd.DataFrame([r for r, _ in finalise(cc, slots, trivial)[0]])
    assert sel.groupby("category").size().to_dict() == want, sel.groupby("category").size().to_dict()
    assert sel["match_id"].nunique() == len(sel) - 1                       # one clip per match; the pair shares a match
    # R6 / R8 helpers
    r = pd.Series({"period": 2, "time_start": "82:04.1", "list": "unexpected", "gap": 23.4, "p_expo_geometry": 0.003})
    assert clock_label(r) == "P2 82:04" and clock_slug(r) == "P2_82m04s"
    assert clock_label(pd.Series({"period": 1, "time_start": "00:10:00.00"})) == "P1 10:00" and clock_label(pd.Series({"period": 1, "time_start": np.nan})) == "n/a"
    assert "low expectation" in caveat(r)   # low p alone flags
    ok = pd.Series({"period": 1, "time_start": "10:00.0", "list": "unexpected", "gap": 8.0, "p_expo_geometry": 0.2})
    assert caveat(ok) == "" and "situation, not on outcome" in caveat(pd.Series({"list": "contrast"})) and caveat(pd.Series({"list": "expected", "gap": 30.0})) == ""
    # R2: wrapping keeps lines short
    long = "Defensive transitions | " + ROLE_LABEL["unexpected"] + " | " + "x" * 30 + " " + "y " * 60
    assert max(len(l) for l in wrap(long, 120).split("\n")) <= 120 and wrap("a\nb", 10) == "a\nb"
    # R1: output folder cleared / kept / protected
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "clips_coach"
        (d / "organised_defence").mkdir(parents=True)
        (d / "organised_defence" / "old.png").write_bytes(b"x")
        prepare_outdir(d, keep_old=True)
        assert (d / "organised_defence" / "old.png").exists()
        prepare_outdir(d)
        assert d.exists() and not (d / "organised_defence").exists()
        try:
            prepare_outdir(Path(tmp) / "results")
            raise SystemExit("selftest failed: unsafe folder name accepted")
        except AssertionError:
            pass
    # single game: restrict, spacing, phase_index, strict spacing is not vacuous
    rng = np.random.default_rng(9)
    c = _fake_clips(M=3, per=1500)
    c["end_type"] = np.where(c["lead_to_shot"] == 1, "shot", "pass")
    c["period"] = rng.integers(1, 3, len(c))
    c["time_start"] = [f"{int(t // 60)}:{t % 60:04.1f}" for t in rng.uniform(0, 2700, len(c))]
    c["phase_index"] = rng.integers(0, 400, len(c))
    c1 = restrict(c, 101)
    assert set(c1["match_id"]) == {101} and len(restrict(c, 101, int(c1["def_team"].iloc[0]))) < len(c1)
    for bad in (dict(match_id=999), dict(match_id=101, team=12345)):
        try:
            restrict(c, **bad)
            raise SystemExit("selftest failed: empty restriction accepted")
        except AssertionError:
            pass
    cc, slots, _ = select_coach(c1, 1)
    picks, log = finalise(cc, slots, trivial, single=True, min_gap_s=60)
    sel = pd.DataFrame([r for r, _ in picks])
    assert len(sel) >= 8 and sel["match_id"].nunique() == 1, len(sel)
    units = {k: g for k, g in sel.groupby("rank")}
    keys = {k: _unit_key(g.assign(time_start=g["time_start"])) for k, g in units.items()}
    ks = list(keys)
    for i in ks:
        for j in ks:
            if i < j and keys[i][0] == keys[j][0]:
                (_, a0, a1), (_, b0, b1) = keys[i], keys[j]
                assert a0 >= b1 + 60 or b0 >= a1 + 60, (keys[i], keys[j])
    seen = [set(g["phase_index"]) for g in units.values()]
    assert all(not (seen[i] & seen[j]) for i in range(len(seen)) for j in range(i + 1, len(seen))), "phase sequence reused"
    strict, log2 = finalise(cc, slots, trivial, single=True, min_gap_s=1500)
    assert len({r["rank"] for r, _ in strict}) < len(units) and log2["reason"].str.contains("spacing").any(), "strict spacing must bite"
    print("selftest v2 ok (simulated only): clip allocation, custom counts, clock labels, label-quirk caveat, title wrapping, output-folder clearing, "
          "single-game restriction + spacing + phase-sequence rule. Real data not used.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--profile", choices=["coach", "full"], default="coach")
    ap.add_argument("--gif", action=argparse.BooleanOptionalAction, default=None,
                    help="animated GIF next to every PNG (default: on for --profile coach, off for full); --no-gif to skip")
    ap.add_argument("--gif-speed", dest="gif_speed", type=float, default=1.0, help="1.0 = real time, 0.5 = half speed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-organized", dest="n_organized", type=int, default=DEFAULT_N["Organized defence"], help="clips (a contrast pair = 2)")
    ap.add_argument("--n-transitions", dest="n_transitions", type=int, default=DEFAULT_N["Defensive transitions"])
    ap.add_argument("--n-setpieces", dest="n_setpieces", type=int, default=DEFAULT_N["Set pieces"])
    ap.add_argument("--keep-old", dest="keep_old", action="store_true", help="do not clear the clip folder before rendering")
    ap.add_argument("--match-id", dest="match_id", type=int, default=None, help="single game (coach profile)")
    ap.add_argument("--defending-team", dest="defending_team", type=int, default=None, help="with --match-id: only this defending team")
    ap.add_argument("--min-gap-s", dest="min_gap_s", type=float, default=60.0, help="single game: minimum spacing between clips (same period)")
    ap.add_argument("--per-list", dest="per_list", type=int, default=CAP)
    a = ap.parse_args()
    selftest() if a.selftest else run(a)
