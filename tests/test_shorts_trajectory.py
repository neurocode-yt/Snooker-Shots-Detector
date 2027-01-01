"""Known source coordinates for a direct pot with a cue-ball rebound."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from snooker_ai.rendering.shorts_trajectory import detect_trajectory
from snooker_ai.types import AnalysisResult, PotStatus, ShotRecord, VideoMetadata


def _stroke(path: Path, case: str) -> AnalysisResult:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (800, 450))
    assert writer.isOpened()
    try:
        for i in range(75):
            frame = np.full((450, 800, 3), 25, dtype=np.uint8)
            cv2.rectangle(frame, (90, 70), (710, 380), (35, 155, 32), -1)
            cue = np.array([215.0, 220.0])
            cue += np.clip((i - 15) / 10, 0, 1) * np.array([176, 0])
            cue += np.clip((i - 25) / 18, 0, 1) * np.array([151, -139])
            cue += np.clip((i - 43) / 20, 0, 1) * np.array([97, 109])
            if case != "occlusion" or not 32 <= i <= 43:
                cv2.circle(frame, tuple(cue.astype(int)), 5, (245, 245, 245), -1, cv2.LINE_AA)

            # A second red sits close to the route and should never be followed.
            cv2.circle(frame, (510, 302), 5, (0, 0, 205), -1, cv2.LINE_AA)
            target = np.array([400.0, 225.0])
            target += np.clip((i - 25) / 25, 0, 1) * np.array([305, 150])
            if case == "rattle":
                target -= np.clip((i - 50) / 20, 0, 1) * np.array([120, 10])
            if case == "lost":
                visible = i < 40
            elif case == "rattle":
                visible = i < 50 or i >= 55
            else:
                visible = i < 51
            if visible:
                cv2.circle(frame, tuple(target.astype(int)), 5, (0, 0, 205), -1, cv2.LINE_AA)
            if case == "cut" and i > 41:
                frame[:] = 30
            writer.write(frame)
    finally:
        writer.release()
    return AnalysisResult(
        job_id="source",
        source_path=str(path),
        metadata=VideoMetadata(path=str(path), width=800, height=450, fps=25, duration=3),
        # The saved strike is late. The white actually starts moving at 0.64 s.
        shots=[ShotRecord(shot_id=1, clip_start=0, cue_strike=0.75, clip_end=3)],
    )


def test_tracks_the_recorded_pot_and_rebound_before_the_true_strike(tmp_path):
    result = _stroke(tmp_path / "shot.avi", "pot")
    trace = detect_trajectory(result, result.shots[0])
    assert trace is not None
    assert 0.4 < trace.freeze_time < 0.6
    assert trace.contact_index == 1
    np.testing.assert_allclose(
        np.array(trace.cue) * (800, 450),
        [[215, 220], [391, 220], [542, 81], [639, 190]],
        atol=3,
    )
    np.testing.assert_allclose(
        np.array(trace.object_ball) * (800, 450), [[400, 225], [710, 378]], atol=4
    )
    for outcome in (PotStatus.FOUL, PotStatus.NO_POT):
        result.shots[0].pot_status = outcome
        assert detect_trajectory(result, result.shots[0]) is None


@pytest.mark.parametrize("case", ["rattle", "lost", "cut", "occlusion"])
def test_does_not_draw_an_unconfirmed_path_even_with_a_score_change(tmp_path, case):
    result = _stroke(tmp_path / "shot.avi", case)
    shot = result.shots[0]
    shot.evidence["score_delta"] = 1
    assert detect_trajectory(result, shot) is None
