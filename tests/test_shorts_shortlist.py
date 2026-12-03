from snooker_ai.types import AnalysisResult, ShotRecord, VideoMetadata
from tools.shorts_shortlist import shortlist


def match(*shots):
    return AnalysisResult(
        job_id="shortlist-test",
        source_path="match.mp4",
        metadata=VideoMetadata(path="match.mp4", duration=300),
        shots=list(shots),
    )


def stroke(shot_id, strike, status="pot", *, evidence=None, **updates):
    data = {
        "shot_id": shot_id,
        "cue_strike": strike,
        "clip_start": strike - 2,
        "clip_end": strike + 5,
        "physical_stop_timestamp": strike + 4,
        "strike_confidence": 0.95,
        "stop_confidence": 0.95,
        "camera_views": ["main_table"],
        "pot_status": status,
        "evidence": evidence or {},
        **updates,
    }
    return ShotRecord.model_validate(data)


def test_close_frame_finishing_pot_outranks_routine_pot():
    routine = stroke(1, 10, clip_end=18)
    turning_point = stroke(
        2,
        40,
        evidence={
            "frame_context": {"frame": 2, "last": True},
            "pot_confirmation": {
                "confidence": 0.95,
                "scoring_player": 0,
                "score_before": [56, 59],
                "score_after": [63, 59],
            },
        },
    )

    data = shortlist(match(routine, turning_point), per_bucket=1)

    assert data["eligible_by_bucket"]["pots"] == 2
    (top,) = data["candidates_by_bucket"]["pots"]
    assert top["shot_id"] == 2
    assert top["score_before"] == [56, 59]
    assert top["score_after"] == [63, 59]
    assert "took_the_lead" in top["reason_codes"]
    assert "late_pot_in_close_frame" in top["reason_codes"]


def test_automatic_excludes_can_surface_for_review_but_editor_excludes_do_not():
    base = {"pots_only_base_included": True}
    safety = stroke(1, 10, "no_pot", included=False, user_modified=True, evidence=base)
    removed = stroke(2, 25, included=False, evidence={**base, "pots_only_manual_override": True})
    dismissed = stroke(3, 40, evidence={"selection_review_decision": "remove"})
    replay = stroke(4, 55, linked_live_shot_id=1)
    uncertain_replay = stroke(5, 70, possible_replay=True)
    invalid_clip = stroke(6, 85, clip_end=84)

    data = shortlist(match(safety, removed, dismissed, replay, uncertain_replay, invalid_clip))

    (candidate,) = data["candidates_by_bucket"]["non_scoring_review"]
    assert candidate["shot_id"] == 1
    assert candidate["next_live_strike"] == 25
    assert data["excluded_by_reason"] == {
        "editor_removed": 2,
        "replay_or_uncertain_live_contact": 2,
        "invalid_saved_clip": 1,
    }


def test_uncertain_points_and_trim_are_flagged_without_claiming_a_pot():
    points = stroke(
        1,
        20,
        "points",
        clip_end=30,
        physical_stop_timestamp=31,
        manual_review_required=True,
        evidence={
            "frame_context": {"frame": 1, "last": True},
            "pot_confirmation": {
                "confidence": 0.96,
                "score_before": [22, 25],
                "score_after": [26, 25],
                "scoring_player": 0,
            },
        },
    )
    replay = stroke(2, 23, camera_views=["slow_motion_replay"])
    next_live = stroke(3, 29, "no_pot")

    data = shortlist(match(next_live, replay, points))

    assert not data["candidates_by_bucket"]["pots"]
    (candidate,) = data["candidates_by_bucket"]["unassigned_points"]
    assert candidate["reason_codes"] == ["score_changed_attribution_uncertain"]
    assert candidate["clip_start"] == 18
    assert candidate["cue_strike"] == 20
    assert candidate["clip_end"] == 30
    assert candidate["next_live_strike"] == 29
    assert candidate["review_flags"] == [
        "saved_shot_flagged_for_review",
        "saved_trim_ends_before_measured_stop",
        "saved_trim_reaches_next_stroke",
    ]
