"""Coordinate frames, attack direction and shape metrics.

Convention: in a team's own frame it attacks toward +x, so its own goal is at -L/2.
Attack direction is never guessed from mean(x); it must come from explicit metadata
or the function raises ValueError (lesson from the earlier project).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["period", "frame"]
_SIDE = {"left_to_right": 1, "right_to_left": -1}


def direction_from_meta(meta: dict) -> dict[tuple[int, int], int]:
    """{(team_id, period): +1 if that team attacks toward +x else -1}.

    ASSUMES meta has home_team.id, away_team.id and home_team_side (one entry per period).
    Verify with scripts/00_explore_schema.py; raises ValueError if anything is missing.
    """
    try:
        home, away = meta["home_team"]["id"], meta["away_team"]["id"]
        sides = meta["home_team_side"]
        out = {}
        for i, side in enumerate(sides[:2]):
            d = _SIDE[side]
            out[(home, i + 1)] = d
            out[(away, i + 1)] = -d
    except (KeyError, TypeError, IndexError) as e:
        raise ValueError(f"cannot derive attack direction from metadata ({e!r}); "
                         "inspect the match json and derive it explicitly") from e
    if len(out) != 4:
        raise ValueError(f"expected 2 periods x 2 teams, got {len(out)} entries")
    return out


def to_team_frame(x, y, attack_dir):
    """Flip x and y (keeps handedness) so the team attacks toward +x."""
    return np.asarray(x) * attack_dir, np.asarray(y) * attack_dir


def offside_line_x(xs) -> float:
    """Second-deepest x of a defending team's 11 (GK included) in its own frame."""
    xs = np.sort(np.asarray(xs, dtype=float))
    assert len(xs) >= 2, "need at least 2 players for an offside-line proxy"
    return float(xs[1])


def line_height_by_frame(df: pd.DataFrame) -> pd.Series:
    """Vectorised offside-line proxy. df: period, frame, x (own frame), one team, GK included.

    Returns one value per (period, frame); asserts that is the case.
    """
    d = df.sort_values(KEYS + ["x"])
    rank = d.groupby(KEYS, sort=False).cumcount()
    out = d.loc[rank == 1].set_index(KEYS)["x"]
    assert out.index.is_unique, "line height: duplicate frame keys"
    return out.rename("line_height")
