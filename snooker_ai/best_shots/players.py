"""Attribute a Shorts candidate to its striker from corroborated evidence."""

from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from snooker_ai.best_shots.shortlist import _is_replay, score_pair, shorts_exclusion
from snooker_ai.pot_detection.scoreboard import ScoreReading
from snooker_ai.types import AnalysisResult, PotStatus, ShotRecord


def _side(value: object) -> int | None:
    return value if type(value) is int and value in (0, 1) else None


def _reviewed_side(shot: ShotRecord) -> int | None:
    side = _side(shot.evidence.get("striker_side"))
    if side is not None:
        return side
    review = shot.evidence.get("source_review") or {}
    return _side(review.get("striker_side", review.get("player")))


def _scoring_side(
    shot: ShotRecord, readings: Sequence[ScoreReading], next_strike: float | None
) -> int | None:
    confirmation = shot.evidence.get("pot_confirmation") or {}
    if shot.pot_status not in (PotStatus.POT, PotStatus.FOUL):
        return None
    confidence = confirmation.get("confidence")
    update = confirmation.get("score_update_time", confirmation.get("score_update"))
    baseline = confirmation.get("baseline_end")
    before = score_pair(confirmation.get("score_before"))
    after = score_pair(confirmation.get("score_after"))
    strike = shot.cue_strike
    end = strike + 12 if next_strike is None else min(strike + 12, next_strike)
    if (
        not isinstance(confidence, (float, int))
        or not 0.75 <= confidence <= 1
        or not isinstance(update, (float, int))
        or not strike - 0.15 <= update < end
        or before is None
        or after is None
        or (
            baseline is not None
            and (
                not isinstance(baseline, (float, int))
                or not strike - 6 <= baseline < min(update, strike + 1.5)
                or (baseline > strike and not confirmation.get("baseline_returned_after_contact"))
            )
        )
    ):
        return None

    left, right = after[0] - before[0], after[1] - before[1]
    if left > 0 and right == 0:
        credited, points = 0, left
    elif right > 0 and left == 0:
        credited, points = 1, right
    else:
        return None

    # A strong run that contradicts the stored update can be stale OCR from
    # another contact. A missing interval remains common during camera cuts.
    recent = [
        (reading.left, reading.right)
        for reading in readings
        if update - 0.05 <= reading.t <= min(end, update + 0.9) and reading.confidence >= 0.78
    ]
    if len(recent) >= 2 and after not in recent:
        return None

    if shot.pot_status is PotStatus.POT:
        return (
            credited
            if 1 <= points <= 7 and _side(confirmation.get("scoring_player")) == credited
            else None
        )
    offender = 1 - credited
    active = _side(confirmation.get("active_player"))
    if 4 <= points <= 7 and (
        active == offender
        or (active is None and confirmation.get("reason") == "opponent_received_points")
    ):
        return offender
    return None


def player_side(
    shot: ShotRecord,
    *,
    score_readings: Sequence[ScoreReading] = (),
    next_strike: float | None = None,
    visual_side: int | None = None,
) -> int | None:
    """Return scoreboard side 0/1, or None when the striker is uncertain."""
    reviewed = _reviewed_side(shot)
    if reviewed is not None:
        return reviewed
    scored = _scoring_side(shot, score_readings, next_strike)
    observed = _side(visual_side)
    if scored is not None and observed is not None and observed != scored:
        return None
    # Broadcast turn arrows can consistently point to the other player. A
    # persistent arrow and unchanged score cannot identify a defensive shot.
    return scored if scored is not None else observed


def player_sides(
    result: AnalysisResult,
    *,
    score_readings: Iterable[ScoreReading] = (),
    visual_sides: Mapping[int, int] | None = None,
) -> dict[int, int]:
    """Return established sides for eligible live shots in the processed match."""
    duration = result.metadata.duration or result.original_duration
    readings = sorted(score_readings, key=lambda item: item.t)
    times = [reading.t for reading in readings]
    shots = sorted(
        (shot for shot in result.shots if shorts_exclusion(shot, duration) is None),
        key=lambda shot: shot.cue_strike,
    )
    strikes = sorted(
        shot.cue_strike
        for shot in result.shots
        if 0 <= shot.cue_strike <= duration and not _is_replay(shot)
    )
    sides = {}
    observed = visual_sides or {}
    for shot in shots:
        strike = shot.cue_strike
        first = bisect_right(times, strike - 1)
        last = bisect_right(times, strike + 13)
        following = bisect_right(strikes, strike + 0.6)
        next_strike = strikes[following] if following < len(strikes) else None
        side = player_side(
            shot,
            score_readings=readings[first:last],
            next_strike=next_strike,
            visual_side=observed.get(shot.shot_id),
        )
        if side is not None:
            sides[shot.shot_id] = side
    return sides


def visual_player_sides(
    result: AnalysisResult,
    shot_ids: Iterable[int],
    *,
    source: str | Path | None = None,
    score_readings: Iterable[ScoreReading] = (),
    known_sides: Mapping[int, int] | None = None,
) -> dict[int, int]:
    """Identify some non-scoring strikers from match-calibrated clothing contrast."""
    from snooker_ai.best_shots.player_vision import observe_player_sides

    anchors = (
        player_sides(result, score_readings=score_readings) if known_sides is None else known_sides
    )
    return observe_player_sides(result, set(shot_ids), anchors, source)
