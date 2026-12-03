"""Rank source-confirmed strokes for standalone Shorts."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import replace
from math import isfinite
from pathlib import Path

from snooker_ai.best_shots.closeup import observe_closeups
from snooker_ai.best_shots.shortlist import score_pair, shorts_exclusion
from snooker_ai.best_shots.vision import ShotVisual, observe_shots
from snooker_ai.types import AnalysisResult, PotStatus, ShotRecord

MODEL_VERSION = 3
MIN_SCORE = 56
DUPLICATE_SECONDS = 0.6


def _ramp(value: float, low: float, high: float) -> float:
    return max(0.0, min(1.0, (value - low) / (high - low)))


def _pot_score(shot: ShotRecord, next_strike: float) -> tuple[float, list[str]] | None:
    """Return editorial stakes only for a timely, unambiguous pot score."""
    confirmation = shot.evidence.get("pot_confirmation") or {}
    side = confirmation.get("scoring_player")
    confidence = confirmation.get("confidence")
    update = confirmation.get("score_update_time", confirmation.get("score_update"))
    before = score_pair(confirmation.get("score_before"))
    after = score_pair(confirmation.get("score_after"))
    if (
        shot.pot_status is not PotStatus.POT
        or type(side) is not int
        or side not in (0, 1)
        or not isinstance(update, (int, float))
        or not shot.cue_strike - 0.15 <= update < min(next_strike + 0.15, shot.cue_strike + 12)
        or not isinstance(confidence, (int, float))
        or not 0.75 <= confidence <= 1
        or before is None
        or after is None
    ):
        return None
    other = 1 - side
    points = after[side] - before[side]
    if not 1 <= points <= 7 or after[other] != before[other]:
        return None

    margin = before[side] - before[other]
    new_margin = after[side] - after[other]
    close = min(before) >= 25 and abs(margin) <= 8
    frame = shot.evidence.get("frame_context") or {}
    if frame.get("last") is True and points == 7 and min(before) >= 25 and margin <= 0 < new_margin:
        return 1.0, ["Black takes the lead on the frame’s last recorded stroke"]
    if frame.get("last") is True and points == 7 and close and new_margin > 0:
        return 0.74, ["Late black in a close frame"]
    if close and margin < 0 <= new_margin:
        return 0.70, ["Pot ties the score or takes the lead"]
    if close and margin < 0:
        return 0.49, ["Pot closes the gap in a close frame"]
    if close:
        return 0.42, ["Pot extends a narrow lead"]
    if frame.get("last") is True and new_margin > 0 and points == 7:
        return 0.62, ["Black extends the lead on the frame’s last recorded stroke"]
    return 0.14, []


def _pot_difficulty(visual: ShotVisual) -> tuple[float, list[str]]:
    approach = _ramp(visual.approach, 0.22, 0.82)
    object_route = _ramp(visual.object_travel, 0.10, 0.54)
    angle = _ramp(visual.cut_degrees or 0.0, 18.0, 72.0)
    position = (
        _ramp(visual.cue_travel, 0.65, 1.60) * (0.80 + 0.20 * _ramp(visual.cue_cushions, 1, 3))
        if visual.cue_cushions
        else 0.0
    )
    length = max(approach, object_route * 0.8)
    skill = min(1.0, 0.24 + 0.43 * length + 0.20 * angle + 0.34 * position)
    reasons = []
    if visual.approach >= 0.63:
        reasons.append("Long cue-ball approach to the pot")
    if visual.object_travel >= 0.40:
        reasons.append("Object ball travels a long way to the pocket")
    if visual.cut_degrees is not None and visual.cut_degrees >= 48:
        reasons.append("Thin cut")
    if position >= 0.58:
        reasons.append("Long cue-ball route with a cushion rebound")
    if visual.pocketed and visual.object_cushions:
        skill = max(skill, 0.85)
        reasons.append("Object ball reaches a pocket via a cushion")
    return skill, reasons


def _short_candidate(shot: ShotRecord, visual: ShotVisual, next_strike: float) -> dict | None:
    if visual.contact is not True or visual.quality < 0.42:
        return None
    context = _pot_score(shot, next_strike)
    review = shot.evidence.get("source_review") or {}
    visual_pot = visual.pocketed and review.get("status") != "no_pot"
    if (context is not None or visual_pot) and shot.pot_status is not PotStatus.FOUL:
        stakes, context_reasons = context or (0.10, [])
        skill, skill_reasons = _pot_difficulty(visual)
        category = "pot"
        if skill < 0.56 and stakes < 0.61:
            return None
    else:
        context_reasons = []
        setup = (shot.evidence.get("frame_context") or {}).get("first") is True
        if setup or shot.pot_status in {PotStatus.POT, PotStatus.FOUL, PotStatus.POINTS}:
            return None
        if not (visual.safety or visual.escape):
            return None
        category = "safety" if visual.safety else "escape"
        skill = 0.72 + 0.24 * _ramp(max(visual.cue_travel, visual.object_travel), 0.52, 1.40)
        stakes = 0.28
        skill_reasons = [
            "White finishes behind a blocking ball"
            if visual.safety
            else "Cue ball uses a cushion to reach a blocked target"
        ]
    reasons = list(dict.fromkeys(context_reasons + skill_reasons))
    if not reasons:
        return None
    score = 100 * (0.52 * skill + 0.25 * stakes + 0.23 * visual.quality)
    if stakes >= 0.95:
        score += 10
    elif stakes >= 0.74:
        score = max(score, 56 + 10 * (visual.quality - 0.60))
    if score < MIN_SCORE:
        return None

    return {
        "shot_id": shot.shot_id,
        "cue_strike": shot.cue_strike,
        "clip_start": shot.clip_start,
        "clip_end": shot.clip_end,
        "observed_stop": visual.settled_at,
        "category": category,
        "score": round(min(score, 100), 1),
        "reasons": reasons,
    }


def spread_nearby_defensive_shots(candidates: list[dict]) -> list[dict]:
    """Break close scores in favour of different passages of play."""
    remaining = list(candidates)
    ranked = []
    defensive_times = []

    def rank_value(row: dict) -> float:
        if row["category"] == "pot":
            return row["score"]
        nearby = sum(abs(row["cue_strike"] - time) <= 240 for time in defensive_times)
        return row["score"] - 5 * min(2, nearby)

    while remaining:
        best = max(remaining, key=rank_value)
        remaining.remove(best)
        ranked.append(best)
        if best["category"] != "pot":
            defensive_times.append(best["cue_strike"])
    return ranked


def rank_shots(
    shots: list[ShotRecord], visuals: dict[int, ShotVisual], *, duration: float
) -> list[dict]:
    # Use the next observed contact as a ceiling. An unconfirmed saved
    # record can be the rolling tail of the current stroke.
    observed_strikes = sorted(
        shot.cue_strike
        for shot in shots
        if shot.shot_id in visuals and visuals[shot.shot_id].contact is True
    )
    candidates = []
    for shot in shots:
        visual = visuals.get(shot.shot_id)
        if visual is None:
            continue
        next_index = bisect_right(observed_strikes, shot.cue_strike + DUPLICATE_SECONDS)
        next_strike = (
            observed_strikes[next_index] if next_index < len(observed_strikes) else duration
        )
        candidate = _short_candidate(shot, visual, next_strike)
        if candidate is not None:
            candidates.append(candidate)
    candidates.sort(key=lambda row: (-row["score"], row["cue_strike"], row["shot_id"]))
    unique = []
    for row in candidates:
        if all(
            abs(row["cue_strike"] - other["cue_strike"]) > DUPLICATE_SECONDS for other in unique
        ):
            unique.append(row)
    return spread_nearby_defensive_shots(unique)


def detect_best_shots(result: AnalysisResult, source: str | Path | None = None) -> dict:
    """Inspect eligible live strokes directly in the matched source video."""
    duration = result.metadata.duration or result.original_duration
    if not isfinite(duration) or duration <= 0:
        raise ValueError("The saved match has no source duration")
    shots = [shot for shot in result.shots if shorts_exclusion(shot, duration) is None]
    source = source or result.source_path
    visuals = observe_shots(source, shots, duration=duration) if shots else {}
    closeups = []
    for shot in shots:
        visual = visuals.get(shot.shot_id)
        context = _pot_score(shot, duration)
        if (
            context
            and context[0] >= 0.61
            and (visual is None or (visual.contact is not False and visual.quality < 0.60))
        ):
            closeups.append(shot)
    if closeups:
        for shot_id, quality in observe_closeups(source, closeups, duration=duration).items():
            original = visuals.get(shot_id, ShotVisual())
            visuals[shot_id] = replace(
                original, contact=True, quality=max(original.quality, quality)
            )
    return {
        "eligible_shots": len(shots),
        "analyzed_shots": len(visuals),
        "visible_contacts": sum(visual.contact is True for visual in visuals.values()),
        "shots": rank_shots(shots, visuals, duration=duration),
    }
