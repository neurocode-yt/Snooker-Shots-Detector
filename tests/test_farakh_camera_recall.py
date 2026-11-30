"""Native observations from the Un-Nooh–Ajaib broadcast."""

import json
from pathlib import Path

import pytest

from snooker_ai.pot_detection.camera_return import recover_cut_contacts, recover_near_cut_launches
from snooker_ai.pot_detection.recall import scoring_collision_contact, scoring_gap_proposals
from snooker_ai.segmentation.builder import SegmentBuilder
from snooker_ai.types import FrameFeatures, ShotRecord, StrikeCandidate
from tests.test_pot_selection import readings


FIXTURE = Path(__file__).parent / "fixtures/classic_hard/farakh_camera_changes.json"


def load_case(name):
    case = json.loads(FIXTURE.read_text(encoding="utf-8"))[name]
    return case["contact_interval"], [FrameFeatures.model_validate(row) for row in case["observations"]]


@pytest.mark.parametrize("name", [
    "delayed_foul", "black_at_dissolve", "black_after_return", "red_after_return",
    "red_in_side_view", "frame_eight_break",
])
def test_recovers_source_verified_launches_across_camera_changes(name):
    (lower, upper), frames = load_case(name)
    [contact] = recover_cut_contacts(frames, [])
    assert lower - .12 <= contact.timestamp <= upper + .12
    assert contact.uncertainty_start <= contact.timestamp <= contact.uncertainty_end
    assert contact.uncertainty_end - contact.uncertainty_start <= .24
    assert contact.evidence["native_cut_launch"] == 1
    assert SegmentBuilder._candidate_supported(contact)
    assert not recover_cut_contacts(frames, [ShotRecord(shot_id=1, cue_strike=contact.timestamp)])


def test_score_recall_checks_newly_decoded_cut_window():
    _, frames = load_case("black_at_dissolve")
    hint = StrikeCandidate(
        timestamp=2363.52, confidence=.5, uncertainty_start=2354.52, uncertainty_end=2366.32,
        evidence={"score_assisted_proposal": 1., "score_delta": 7., "score_update_time": 2366.52},
    )
    contact = scoring_collision_contact(hint, frames)
    assert contact.timestamp == pytest.approx(2363.10, abs=.05)
    assert contact.evidence["score_update_time"] == 2366.52
    assert contact.evidence["native_cut_launch"] == 1
    assert SegmentBuilder._candidate_supported(contact)


def test_visible_cut_launch_accounts_for_delayed_foul_update():
    _, frames = load_case("delayed_foul")
    [contact] = recover_cut_contacts(frames, [])
    score = readings((3, 1), start=2303, end=2322.5) + readings((3, 5), start=2323, end=2326)
    matches = {}
    assert scoring_gap_proposals(score, [ShotRecord(shot_id=1, cue_strike=contact.timestamp)],
                                 2400, matched_updates=matches) == []
    assert matches[contact.timestamp]["score_update_time"] == 2323


@pytest.mark.parametrize(("field", "value"), [
    ("broadcast_replay", True), ("table_handling", True), ("match_context_valid", False),
    ("cue_tip_visible", False), ("scene_cut_score", 0.), ("camera_motion_magnitude", 3.),
    ("observation_fps", 10.), ("cue_ball_quality", False),
])
def test_cut_without_live_measured_launch_is_rejected(field, value):
    _, frames = load_case("black_after_return")
    for frame in frames:
        setattr(frame, field, value)
    assert recover_near_cut_launches(frames) == []


def test_stationary_ball_at_a_camera_cut_is_not_a_stroke():
    _, frames = load_case("black_after_return")
    anchor = next(frame for frame in frames if frame.t == 2446.72)
    for frame in frames:
        if frame.camera_scene_id == anchor.camera_scene_id:
            frame.cue_ball_x, frame.cue_ball_y = anchor.cue_ball_x, anchor.cue_ball_y
            frame.cue_ball_stable_normalized_speed = 0.
    assert recover_near_cut_launches(frames) == []
