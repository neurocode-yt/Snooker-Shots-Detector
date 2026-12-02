"""Regression frames from the qualifying broadcast, cropped to the visual evidence."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from snooker_ai.pot_detection.recall import scoring_gap_proposals
from snooker_ai.pot_detection.scoreboard import ScoreboardReader, ScoreReading
from snooker_ai.pot_detection.wide_score_contact import _WideLaunch


FIXTURES = Path(__file__).parent / "fixtures/pot_scoreboards/red_frame_counter"


@pytest.mark.parametrize(("time", "scores"), [
    (1300, (31, 40, 0)),
    (4200, (0, 19, 1)),
    (7500, (54, 54, 1)),
])
def test_qualifying_scoreboard_reads_thin_digits_and_inward_arrow(time, scores):
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[624:668] = cv2.imread(str(FIXTURES / f"{time}.png"))
    reading = ScoreboardReader().read(frame, time)
    assert reading is not None
    assert reading.layout == "red_frame_counter"
    assert (reading.left, reading.right, reading.active_player) == scores


def test_recognized_layout_requires_two_readable_point_boxes():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[624:668] = cv2.imread(str(FIXTURES / "1300.png"))
    frame[632:660, 708:753] = 245
    assert ScoreboardReader().read(frame, 1300) is None


def test_stable_score_requests_wide_view_verification_only_for_this_broadcast():
    for layout in ("red_frame_counter", "paired_boxes"):
        readings = [ScoreReading(t, 0, int(t >= 377.5), 1, .95, layout)
                    for t in np.arange(365, 380, .5)]
        [proposal] = scoring_gap_proposals(readings, [], 500)
        assert proposal.evidence["score_update_time"] == 377.5
        assert proposal.evidence["score_wide_view_check"] == (layout == "red_frame_counter")


@pytest.mark.parametrize("moving", [False, True])
def test_wide_launch_requires_a_rolling_ball_after_rest(moving):
    tracker = _WideLaunch()
    observed = []
    with np.load(FIXTURES / "371_launch.npz", allow_pickle=False) as fixture:
        frames = fixture["frames"]
    image = np.full((320, 1280, 3), (35, 145, 35), dtype=np.uint8)
    for i, crop in enumerate(frames):
        image[142:268, 426:526] = crop if moving else frames[0]
        observed.extend(tracker.observe(371.16 + .04 * i, image))
    if moving:
        [(rest, onset, verified, travel)] = observed
        assert rest < 371.52 <= onset < verified < 371.75
        assert travel > 4
    else:
        assert observed == []
