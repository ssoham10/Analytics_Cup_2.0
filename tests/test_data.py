import json

import pytest

from defvuln.data import parse_tracking, timestamp_to_seconds, validate_tracking


def _write(tmp_path, frames):
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(f) for f in frames))
    return p


def _frame(period, frame, pids=(1, 2)):
    return {"frame": frame, "timestamp": "00:00:01.00", "period": period,
            "ball_data": {"x": 0, "y": 0, "z": 0},
            "possession": {"player_id": None, "group": None},
            "player_data": [{"x": 1.0 * i, "y": 0.0, "player_id": i, "is_detected": True} for i in pids]}


def test_parse_and_validate_ok(tmp_path):
    p, b = parse_tracking(_write(tmp_path, [_frame(1, 1), _frame(2, 1)]))
    validate_tracking(p, b)
    assert len(p) == 4 and len(b) == 2  # same frame number in both halves is fine


def test_duplicate_rows_fail_loud(tmp_path):
    p, b = parse_tracking(_write(tmp_path, [_frame(1, 1, pids=(1, 1))]))
    with pytest.raises(AssertionError):
        validate_tracking(p, b)


def test_timestamp_parser():
    assert timestamp_to_seconds("00:01:02.50") == 62.5 and timestamp_to_seconds(3) == 3.0
