from snooker_ai.best_shots.detector import rank_shots, spread_nearby_defensive_shots
from snooker_ai.best_shots.vision import ShotVisual
from snooker_ai.types import ShotRecord


def stroke(shot_id, strike, status, *, before=None, after=None, last=False, update=None):
    evidence = {}
    if before is not None and after is not None:
        evidence["pot_confirmation"] = {
            "score_before": before,
            "score_after": after,
            "confidence": 0.95,
            "scoring_player": 0,
            "score_update_time": update if update is not None else strike + 3,
        }
    if last:
        evidence["frame_context"] = {"last": True}
    return ShotRecord(
        shot_id=shot_id,
        cue_strike=strike,
        clip_start=strike - 2,
        clip_end=strike + 4,
        pot_status=status,
        evidence=evidence,
    )


def test_final_black_and_long_pot_are_ranked_over_routine_pot():
    final_black = stroke(1, 10, "pot", before=[56, 59], after=[63, 59], last=True)
    routine = stroke(2, 30, "pot", before=[0, 0], after=[1, 0])
    long_red = stroke(3, 50, "pot", before=[33, 54], after=[34, 54])
    visual = ShotVisual(contact=True, quality=0.96, pocketed=True)
    observations = {
        1: visual,
        2: visual,
        3: ShotVisual(contact=True, quality=0.96, approach=0.82, pocketed=True),
    }
    ranking = rank_shots([final_black, routine, long_red], observations, duration=60)
    assert [row["shot_id"] for row in ranking] == [1, 3]
    assert ranking[1]["reasons"] == ["Long cue-ball approach to the pot"]


def test_safety_beats_routine_non_scoring_shot_and_false_contact():
    safety = stroke(1, 10, "unknown")
    routine = stroke(2, 30, "no_pot", last=True)
    rolling_tail = stroke(3, 50, "pot", before=[56, 59], after=[63, 59], last=True)
    observations = {
        1: ShotVisual(contact=True, quality=0.88, safety=True, cue_travel=0.8),
        2: ShotVisual(contact=True, quality=0.98),
        3: ShotVisual(contact=False, quality=0.99, pocketed=True),
    }
    (pick,) = rank_shots([routine, rolling_tail, safety], observations, duration=60)
    assert pick["shot_id"] == 1
    assert pick["category"] == "safety"


def test_score_update_after_a_second_contact_cannot_make_first_stroke_decisive():
    premature = stroke(1, 10, "pot", before=[56, 59], after=[63, 59], last=True, update=16)
    actual = stroke(2, 15, "no_pot")
    observations = {
        1: ShotVisual(contact=True, quality=0.95),
        2: ShotVisual(contact=True, quality=0.95),
    }
    assert not rank_shots([premature, actual], observations, duration=60)


def test_overlapping_reports_of_the_same_launch_only_rank_once():
    best = stroke(1, 10, "pot", before=[56, 59], after=[63, 59], last=True)
    duplicate = stroke(2, 10.3, "pot", before=[56, 59], after=[63, 59], last=True)
    observations = {
        1: ShotVisual(contact=True, quality=0.91, pocketed=True),
        2: ShotVisual(contact=True, quality=0.82, pocketed=True),
    }
    assert [row["shot_id"] for row in rank_shots([best, duplicate], observations, duration=30)] == [
        1
    ]


def test_visual_disappearance_does_not_override_a_reviewed_no_pot():
    miss = stroke(1, 10, "no_pot")
    miss.evidence["source_review"] = {"status": "no_pot"}
    observations = {
        1: ShotVisual(contact=True, quality=0.96, pocketed=True, approach=0.85),
    }
    assert not rank_shots([miss], observations, duration=30)


def test_unattributed_score_change_cannot_be_labeled_as_a_safety():
    ambiguous = stroke(1, 10, "points")
    observations = {
        1: ShotVisual(contact=True, quality=0.96, safety=True, cue_travel=1.3),
    }
    assert not rank_shots([ambiguous], observations, duration=30)


def test_nearby_similar_defense_yields_to_competitive_pot():
    strongest_defense = {"category": "escape", "cue_strike": 5101, "score": 76}
    nearby_safety = {"category": "safety", "cue_strike": 5005, "score": 70}
    pot = {"category": "pot", "cue_strike": 2941, "score": 69}
    assert spread_nearby_defensive_shots([strongest_defense, nearby_safety, pot]) == [
        strongest_defense,
        pot,
        nearby_safety,
    ]
