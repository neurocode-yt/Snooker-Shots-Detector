"""Native yellow score bars from Murphy vs Un-Nooh, cropped to the overlay."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from snooker_ai.pot_detection.scoreboard import ScoreboardReader


FIXTURES = Path(__file__).parent / "fixtures/pot_scoreboards/yellow_name_bar"


def score_frame(t: int) -> np.ndarray:
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[624:659] = cv2.imread(str(FIXTURES / f"{t}.png"))
    return frame


@pytest.mark.parametrize(
    ("t", "left", "right", "turn"),
    [(400, 0, 0, 0), (700, 7, 1, 0), (1050, 55, 2, 1), (1600, 0, 35, 1)],
)
@pytest.mark.parametrize("width", [960, 1280, 1920])
def test_yellow_name_bar_reads_points_and_outward_arrow(t, left, right, turn, width):
    frame = cv2.resize(score_frame(t), (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    reading = ScoreboardReader().read(frame, t)
    assert reading is not None
    assert (reading.layout, reading.left, reading.right, reading.active_player) == (
        "yellow_name_bar", left, right, turn,
    )


def test_yellow_banner_requires_the_frame_counter_between_the_score_cells():
    frame = score_frame(700)
    frame[624:659, 575:705] = 0
    reading = ScoreboardReader().read(frame, 700)
    assert reading is None or reading.layout != "yellow_name_bar"
