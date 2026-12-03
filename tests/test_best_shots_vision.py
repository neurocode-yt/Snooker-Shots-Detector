"""Check visual evidence from sparse calibrated table samples."""

import numpy as np

from snooker_ai.best_shots.vision import _Ball, _measure, _Sample


def _samples(white, target, *, color="yellow", blocker=None):
    def at(t, keyframes):
        clock, x, y = zip(*keyframes)
        return np.array([np.interp(t, clock, x), np.interp(t, clock, y)])

    return [
        _Sample(
            10 + t,
            [
                _Ball("white", at(t, white)),
                _Ball(color, at(t, target)),
                *([_Ball("brown", np.asarray(blocker))] if blocker else []),
            ],
        )
        for t in np.arange(-1.1, 4.1, 0.08)
    ]


def test_measured_safety_requires_a_visible_blocked_leave():
    white = [(0, 0.83, 0.30), (0.53, 0.32, 0.28), (1.15, 0.12, 0.42), (2, 0.04, 0.25)]
    yellow = [(0.53, 0.31, 0.28), (1.4, 0.04, 0.18), (3, 0.88, 0.25)]

    blocked = _measure(_samples(white, yellow, blocker=(0.16, 0.25)), 10)
    open_leave = _measure(_samples(white, yellow, blocker=(0.16, 0.10)), 10)

    assert blocked.contact is True
    assert blocked.approach > 0.50
    assert blocked.object_travel > 0.80
    assert blocked.safety is True
    assert blocked.settled_at is not None
    assert "cue_ball_left_behind_blocker" in blocked.reasons
    assert open_leave.contact is True
    assert open_leave.safety is False


def test_rolling_object_without_a_cue_launch_is_not_a_new_stroke():
    white = [(0, 0.78, 0.24)]
    green = [(-1.1, 0.19, 0.30), (1.8, 0.50, 0.30)]

    result = _measure(_samples(white, green, color="green"), 10, "green")

    assert result.contact is False
    assert result.pocketed is False


def test_expected_scoring_color_still_requires_visible_motion():
    white = [(0, 0.83, 0.30), (0.53, 0.32, 0.28), (1.2, 0.12, 0.42)]
    yellow = [(0.53, 0.31, 0.28), (1.4, 0.04, 0.18), (3, 0.88, 0.25)]
    samples = _samples(white, yellow)

    result = _measure(samples, 10, "red")

    assert result.contact is True
    assert result.approach == 0
    assert result.pocketed is False
