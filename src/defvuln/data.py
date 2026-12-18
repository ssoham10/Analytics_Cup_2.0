"""Loading and validating SkillCorner open data.

Design rules (from the earlier project):
- Key everything on ("period", "frame"); frame numbers reset at half time.
- Fail loud: assertions on duplicates, NaNs, periods, one ball row per frame.
- Data is fetched into a gitignored cache, never committed.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAW_URL = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
MEDIA_URL = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"
CACHE_DIR = Path(__file__).resolve().parents[2] / "data_cache"
KEYS = ["period", "frame"]


def _is_lfs_pointer(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(40).startswith(b"version https://git-lfs")


def fetch(rel_path: str, cache_dir: Path = CACHE_DIR) -> Path:
    """Download data/<rel_path> into the cache (handles git-LFS pointers)."""
    dest = cache_dir / rel_path
    if dest.exists() and not _is_lfs_pointer(dest):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(f"{RAW_URL}/{rel_path}", tmp)
    if _is_lfs_pointer(tmp):
        urllib.request.urlretrieve(f"{MEDIA_URL}/{rel_path}", tmp)
    assert not _is_lfs_pointer(tmp), f"still an LFS pointer: {rel_path}"
    tmp.replace(dest)
    return dest


def load_match_meta(match_id: int) -> dict:
    with open(fetch(f"matches/{match_id}/{match_id}_match.json")) as f:
        return json.load(f)


def players_table(meta: dict) -> pd.DataFrame:
    """Lineup table straight from the match json (columns inspected by the explore script)."""
    return pd.json_normalize(meta["players"])


def timestamp_to_seconds(ts) -> float:
    """Accepts numeric seconds or 'HH:MM:SS.ff'."""
    if isinstance(ts, (int, float, np.integer, np.floating)):
        return float(ts)
    h, m, s = str(ts).split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_tracking(path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse a tracking .jsonl into (players, ball) long tables."""
    prow, brow = [], []
    skipped = 0
    with open(path) as f:
        for line in f:
            fr = json.loads(line)
            period = fr.get("period")
            if period is None:
                skipped += 1
                continue
            base = {"period": period, "frame": fr["frame"], "timestamp": fr.get("timestamp")}
            for p in fr.get("player_data") or []:
                prow.append({**base, "player_id": p["player_id"], "x": p["x"], "y": p["y"],
                             "is_detected": p.get("is_detected")})
            b = fr.get("ball_data") or {}
            poss = fr.get("possession") or {}
            brow.append({**base, "bx": b.get("x"), "by": b.get("y"), "bz": b.get("z"),
                         "poss_player_id": poss.get("player_id"), "poss_group": poss.get("group")})
    players, ball = pd.DataFrame(prow), pd.DataFrame(brow)
    players.attrs["n_frames_no_period"] = skipped
    return players, ball


def validate_tracking(players: pd.DataFrame, ball: pd.DataFrame, pitch_len=105.0, pitch_wid=68.0,
                      tol=10.0) -> None:
    """Loud sanity checks; raises AssertionError with a specific message."""
    assert len(players) > 0 and len(ball) > 0, "empty tracking tables"
    assert set(players["period"].unique()) <= {1, 2}, f"unexpected periods: {players['period'].unique()}"
    dup = players.duplicated(KEYS + ["player_id"]).sum()
    assert dup == 0, f"{dup} duplicate (period, frame, player_id) rows"
    assert not ball.duplicated(KEYS).any(), "more than one ball row per (period, frame)"
    assert np.isfinite(players[["x", "y"]].to_numpy(dtype=float)).all(), "non-finite player x/y"
    assert players["x"].abs().max() <= pitch_len / 2 + tol, "x outside pitch (+tol): wrong coordinate scale?"
    assert players["y"].abs().max() <= pitch_wid / 2 + tol, "y outside pitch (+tol): wrong coordinate scale?"
