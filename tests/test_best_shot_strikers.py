from snooker_ai.best_shots.player_vision import _contrast_threshold
from snooker_ai.best_shots.players import player_side, player_sides
from snooker_ai.pot_detection.scoreboard import ScoreReading
from snooker_ai.types import AnalysisResult, ShotRecord, VideoMetadata


def stroke(shot_id, strike, status, *, confirmation=None, evidence=None, **kwargs):
    return ShotRecord(
        shot_id=shot_id,
        cue_strike=strike,
        clip_start=strike - 1,
        clip_end=strike + 5,
        pot_status=status,
        evidence={"pot_confirmation": confirmation or {}, **(evidence or {})},
        **kwargs,
    )


def update(before, after, time, **fields):
    return {
        "score_before": before,
        "score_after": after,
        "confidence": 0.9,
        "score_update_time": time,
        **fields,
    }


def test_pot_credits_striker_and_foul_credits_the_opponent():
    pot = stroke(1, 12, "pot", confirmation=update([2, 5], [2, 10], 15, scoring_player=1))
    foul = stroke(2, 42, "foul", confirmation=update([2, 10], [2, 14], 45, active_player=0))

    assert player_side(pot) == 1
    assert player_side(foul) == 0
    assert player_side(pot, visual_side=0) is None


def test_rejects_timed_score_from_another_shot_or_conflicting_source_reads():
    shot = stroke(1, 12, "pot", confirmation=update([2, 5], [2, 10], 15, scoring_player=1))
    contradictory = [ScoreReading(t, 2, 5, 1, 0.99, "red_frame_counter") for t in (15.0, 15.5)]

    assert player_side(shot, next_strike=14) is None
    assert player_side(shot, score_readings=contradictory) is None


def test_uncertain_ocr_does_not_override_review_or_supply_a_striker():
    arrow = {"active_player": 1, "score_before": [62, 37], "score_after": [62, 37]}
    safety = stroke(1, 12, "no_pot", confirmation=arrow)
    unknown_points = stroke(
        2, 42, "points", confirmation=update([62, 37], [62, 45], 45, active_player=1)
    )
    review = stroke(3, 52, "no_pot", confirmation=arrow, evidence={"striker_side": 0})

    assert player_side(safety) is None
    assert player_side(unknown_points) is None
    assert player_side(safety, visual_side=0) == 0
    assert player_side(review, visual_side=1) == 0


def test_editor_excluded_live_contact_can_bound_previous_score_update():
    pot = stroke(1, 12, "pot", confirmation=update([2, 5], [2, 10], 15, scoring_player=1))
    removed = stroke(
        2, 14, "no_pot", included=False, evidence={"selection_review_decision": "remove"}
    )
    safety = stroke(3, 42, "no_pot", included=False, evidence={"pots_only_base_included": True})
    result = AnalysisResult(
        job_id="players-test",
        source_path="match.mp4",
        metadata=VideoMetadata(path="match.mp4", duration=60),
        shots=[safety, removed, pot],
    )

    assert player_sides(result, visual_sides={2: 0, 3: 1}) == {3: 1}


def test_clothing_needs_both_sides_and_leaves_a_gap_for_uncertain_contrast():
    dark = [0.02, 0.03, 0.04, 0.08, 0.18]
    light = [0.18, 0.29, 0.40, 0.48, 0.53]

    side, dark_limit, light_limit = _contrast_threshold({0: light, 1: dark})

    assert side == 0
    assert 0.10 < dark_limit < light_limit < 0.27
    assert _contrast_threshold({0: [0.02], 1: light}) is None
    assert _contrast_threshold({0: dark, 1: dark}) is None
