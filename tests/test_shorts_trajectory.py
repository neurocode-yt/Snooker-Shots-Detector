"""Known source coordinates for a direct pot with a cue-ball rebound."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from snooker_ai.rendering.shorts_trajectory import (
    detect_trajectory,
    _safety_route,
    _white_center_visible,
)
from snooker_ai.types import AnalysisResult, PotStatus, ShotRecord, VideoMetadata


def _stroke(path: Path, case: str) -> AnalysisResult:
    hold = 12 if case == "early_cut" else 0
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (800, 450))
    target_color = {
        "blue": (205, 90, 30),
        "green": (75, 87, 7),
        "yellow": (15, 207, 230),
        "brown": (23, 65, 129),
        "pink": (162, 115, 254),
        "black": (10, 15, 9),
    }.get(case, (0, 0, 205))
    assert writer.isOpened()
    try:
        for index in range(75 + hold):
            i = max(0, index - hold)
            frame = np.full((450, 800, 3), 25, dtype=np.uint8)
            cv2.rectangle(frame, (90, 70), (710, 380), (35, 155, 32), -1)
            cue = np.array([215.0, 220.0])
            cue += np.clip((i - 15) / 10, 0, 1) * np.array([176, 0])
            cue += np.clip((i - 25) / 18, 0, 1) * np.array([151, -139])
            cue += np.clip((i - 43) / 20, 0, 1) * np.array([97, 109])
            if case == "fast" and i == 24:
                cue[0] = 383
            if case != "occlusion" or not 32 <= i <= 43:
                cv2.circle(frame, tuple(cue.astype(int)), 5, (245, 245, 245), -1, cv2.LINE_AA)

            # A second red sits close to the route and should never be followed.
            cv2.circle(frame, (510, 302), 5, (0, 0, 205), -1, cv2.LINE_AA)
            target = np.array([400.0, 225.0])
            travel = (i - 24) / 10.5 if case == "fast" else (i - 25) / 25
            target += np.clip(travel, 0, 1) * np.array([305, 150])
            if case == "rattle":
                target -= np.clip((i - 50) / 20, 0, 1) * np.array([120, 10])
            if case == "lost":
                visible = i < 40
            elif case == "rattle":
                visible = i < 50 or i >= 55
            else:
                visible = travel <= 1
            if visible:
                cv2.circle(frame, tuple(target.astype(int)), 5, target_color, -1, cv2.LINE_AA)
            if (case == "cut" and i > 41) or (case == "early_cut" and 1 < index < 5):
                frame[:] = 30
            writer.write(frame)
    finally:
        writer.release()
    return AnalysisResult(
        job_id="source",
        source_path=str(path),
        metadata=VideoMetadata(
            path=str(path), width=800, height=450, fps=25, duration=3 + hold / 25
        ),
        # The saved strike is late. The white actually starts moving at 0.64 s.
        shots=[
            ShotRecord(shot_id=1, clip_start=0, cue_strike=0.75 + hold / 25, clip_end=3 + hold / 25)
        ],
    )


def test_fast_scored_pot_already_moving_in_contact_frame(tmp_path):
    result = _stroke(tmp_path / "fast.avi", "fast")
    shot = result.shots[0]
    shot.pot_status = PotStatus.POT
    trace = detect_trajectory(result, shot, live=True)
    assert trace is not None
    np.testing.assert_allclose(
        np.array(trace.object_ball) * (800, 450), [[400, 225], [710, 378]], atol=4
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


@pytest.mark.parametrize("color", ["red", "yellow", "green", "brown", "blue", "pink", "black"])
def test_live_paths_identify_the_observed_color_and_launch(tmp_path, color):
    result = _stroke(tmp_path / "shot.avi", color)
    shot = result.shots[0]

    trace = detect_trajectory(result, shot, live=True)

    assert trace is not None
    assert trace.object_color == color
    # The synthetic white starts moving after frame 15 at 25 fps, delayed from
    # the old freeze and earlier than the saved cue-strike annotation.
    assert trace.strike_time == pytest.approx(0.60, abs=0.045)
    assert trace.freeze_time < trace.strike_time < shot.cue_strike


def test_live_rejects_a_camera_cut_during_the_lead_in_and_legacy_can_freeze(tmp_path):
    result = _stroke(tmp_path / "shot.avi", "early_cut")
    shot = result.shots[0]

    assert detect_trajectory(result, shot) is not None
    assert detect_trajectory(result, shot, live=True) is None


def test_live_does_not_show_a_ball_whose_color_conflicts_with_the_score(tmp_path):
    result = _stroke(tmp_path / "shot.avi", "pot")
    shot = result.shots[0]
    shot.pot_status = PotStatus.POT
    shot.evidence["pot_confirmation"] = {"points": 5, "confidence": 0.94}

    assert detect_trajectory(result, shot) is not None
    assert detect_trajectory(result, shot, live=True) is None


def test_safety_stops_at_pack_after_observed_rail_rebound():
    mask = np.ones((120, 240), np.uint8)
    mask[:, 200:] = 0
    table = SimpleNamespace(shape=mask.shape, mask=mask, diameter=10, pockets=[])
    ball = SimpleNamespace(point=np.array([170, 50]), color="warm")
    pack = SimpleNamespace(point=np.array([100, 70]), color="warm")
    points = [(170, 50), (180, 52), (190, 54)] + [(190 - 10 * i, 54 + 2 * i) for i in range(1, 11)]
    samples = [(i / 30, np.array(p, dtype=float)) for i, p in enumerate(points)]
    path = _safety_route(table, samples, [ball, pack], ball)
    np.testing.assert_allclose(path, [(170, 50), (190, 54), (110, 70)])
    assert _safety_route(table, samples, [ball], ball) is None
    mask[:] = 1
    assert _safety_route(table, samples, [ball, pack], ball) is None


def test_cue_tip_can_touch_white_but_empty_cloth_cannot_replace_it():
    frame = np.full((80, 80, 3), (30, 145, 40), dtype=np.uint8)
    origin = np.array([40.0, 40.0])
    assert not _white_center_visible(frame, origin, 16)
    cv2.circle(frame, (40, 40), 8, (220, 245, 246), -1)
    cv2.line(frame, (2, 40), (33, 40), (180, 215, 235), 3)
    assert _white_center_visible(frame, origin, 16)
