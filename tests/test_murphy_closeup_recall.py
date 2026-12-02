"""A low-angle red needs score evidence and a measured white-ball launch."""

import json
from pathlib import Path

import pytest

from snooker_ai.pot_detection.camera_return import recover_near_cut_launches
from snooker_ai.pot_detection.recall import scoring_collision_contact
from snooker_ai.segmentation.builder import SegmentBuilder
from snooker_ai.types import FrameFeatures, StrikeCandidate


@pytest.fixture
def closeup_red():
    fixture = Path(__file__).parent / "fixtures/murphy_closeup_red.json"
    rows = [FrameFeatures.model_validate(row) for row in json.loads(fixture.read_text())]
    hint = StrikeCandidate(
        timestamp=5335.52,
        confidence=0.5,
        uncertainty_start=5326.52,
        uncertainty_end=5338.32,
        evidence={"score_assisted_proposal": 1.0, "score_delta": 1.0},
    )
    return hint, rows


def test_score_gap_recovers_the_red_in_a_settled_low_angle(closeup_red):
    hint, rows = closeup_red
    assert not recover_near_cut_launches(rows)
    recovered = scoring_collision_contact(hint, rows)
    assert recovered is not None
    assert recovered.timestamp == pytest.approx(5332.0, abs=0.04)
    assert recovered.evidence["native_score_closeup_launch"] == 1
    assert SegmentBuilder._candidate_supported(recovered)


@pytest.mark.parametrize("defect", ["no_score", "no_cue", "replay", "handling", "moving_camera"])
def test_closeup_recovery_still_requires_live_white_and_cue_evidence(closeup_red, defect):
    hint, rows = closeup_red
    if defect == "no_score":
        hint.evidence.clear()
    elif defect == "no_cue":
        for frame in rows:
            frame.cue_tip_visible = False
    elif defect == "replay":
        for frame in rows:
            frame.broadcast_replay = True
    elif defect == "handling":
        for frame in rows:
            frame.table_handling = True
    elif defect == "moving_camera":
        for frame in rows:
            frame.camera_motion_magnitude = 5
    assert scoring_collision_contact(hint, rows) is None
