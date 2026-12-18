import pandas as pd
import pytest

from defvuln.geometry import direction_from_meta, line_height_by_frame, offside_line_x, to_team_frame


def test_offside_line_second_deepest():
    assert offside_line_x([-50, -30, -20, 0, 5]) == -30


def test_line_height_by_frame_two_halves_not_blended():
    df = pd.DataFrame({
        "period": [1, 1, 1, 2, 2, 2],
        "frame": [10, 10, 10, 10, 10, 10],
        "x": [-50, -30, -10, -50, -40, -10],
    })
    out = line_height_by_frame(df)
    assert out.loc[(1, 10)] == -30 and out.loc[(2, 10)] == -40 and len(out) == 2


def test_direction_from_meta_and_fail_loud():
    meta = {"home_team": {"id": 1}, "away_team": {"id": 2},
            "home_team_side": ["left_to_right", "right_to_left"]}
    d = direction_from_meta(meta)
    assert d[(1, 1)] == 1 and d[(2, 1)] == -1 and d[(1, 2)] == -1 and d[(2, 2)] == 1
    with pytest.raises(ValueError):
        direction_from_meta({})


def test_to_team_frame_flips_both_axes():
    x, y = to_team_frame([10.0], [5.0], -1)
    assert x[0] == -10.0 and y[0] == -5.0
