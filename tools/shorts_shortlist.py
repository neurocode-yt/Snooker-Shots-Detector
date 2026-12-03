"""Rank saved snooker shots for a human Shorts review."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from snooker_ai.types import AnalysisResult, CameraViewType, PotStatus, ShotRecord

BUCKETS = ("pots", "fouls", "unassigned_points", "non_scoring_review")
REPLAY_VIEWS = {CameraViewType.REPLAY.value, CameraViewType.SLOW_MOTION_REPLAY.value}


def _is_replay(shot: ShotRecord) -> bool:
    evidence = shot.evidence
    return bool(
        shot.possible_replay
        or shot.linked_live_shot_id is not None
        or REPLAY_VIEWS.intersection(shot.camera_views)
        or evidence.get("replay_explicit_view")
        or evidence.get("replay_signature_confirmed")
        or (evidence.get("pot_confirmation") or {}).get("reason") == "replay"
    )


def shorts_exclusion(shot: ShotRecord, duration: float) -> str | None:
    """Explain why a shot cannot enter the Shorts review or return None."""
    evidence = shot.evidence
    if _is_replay(shot):
        return "replay_or_uncertain_live_contact"
    decision = evidence.get("selection_review_decision")
    base_included = evidence.get("pots_only_base_included") is True
    if decision == "remove" or (
        decision != "keep"
        and not shot.included
        and (
            evidence.get("pots_only_manual_override") or (shot.user_modified and not base_included)
        )
    ):
        return "editor_removed"
    if decision != "keep" and not shot.included and not base_included:
        return "excluded_by_detector"
    if not 0 <= shot.clip_start <= shot.cue_strike < shot.clip_end <= duration + 0.05:
        return "invalid_saved_clip"
    return None


def _score_pair(value: object) -> tuple[int, int] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(type(side) is int and side >= 0 for side in value)
    ):
        return (value[0], value[1])
    return None


def _score_context(
    shot: ShotRecord, before: tuple[int, int] | None, after: tuple[int, int] | None
) -> tuple[float, list[str]]:
    score = shot.evidence.get("pot_confirmation") or {}
    if before is None or after is None or shot.pot_status is not PotStatus.POT:
        return 0.0, []
    if (score.get("confidence") or 0) < 0.75:
        return 0.0, []
    side = score.get("scoring_player")
    if type(side) is not int or side not in (0, 1):
        return 0.0, []
    opponent = 1 - side
    if after[side] <= before[side] or after[opponent] != before[opponent]:
        return 0.0, []

    # A close score at the very start of a frame is common. Give more
    # weight to a score swing once both players have points on the board.
    last = (shot.evidence.get("frame_context") or {}).get("last") is True
    before_margin = before[side] - before[opponent]
    after_margin = after[side] - after[opponent]
    points, reasons = 0.0, []
    if min(before) >= 25 and abs(before_margin) <= 8:
        points += 10.0
        reasons.append("close_frame_score")
        if before_margin < 0 < after_margin:
            points += 10.0
            reasons.append("took_the_lead")
        elif before_margin < 0 and after_margin == 0:
            points += 7.0
            reasons.append("tied_the_score")
    if last:
        points += 8.0
        reasons.append("scoring_last_detected_stroke_of_frame")
        if after_margin > 0 and abs(before_margin) <= 8:
            points += 10.0
            reasons.append("late_pot_in_close_frame")
    return points, reasons


def _candidate(shot: ShotRecord, next_strike: float | None) -> tuple[str, dict]:
    evidence = shot.evidence
    confirmation = evidence.get("pot_confirmation") or {}
    frame = evidence.get("frame_context") or {}
    before = _score_pair(confirmation.get("score_before"))
    after = _score_pair(confirmation.get("score_after"))
    context_score, reasons = _score_context(shot, before, after)
    status = shot.pot_status
    bucket = {
        PotStatus.POT: "pots",
        PotStatus.FOUL: "fouls",
        PotStatus.POINTS: "unassigned_points",
    }.get(status, "non_scoring_review")
    reasons.insert(
        0,
        {
            "pots": "pot_recorded",
            "fouls": "foul_recorded",
            "unassigned_points": "score_changed_attribution_uncertain",
            "non_scoring_review": "visually_review_for_safety_miss_or_escape",
        }[bucket],
    )

    # These small tie breakers describe available footage and detector
    # evidence. They do not measure pot distance or shot difficulty.
    action_seconds = shot.clip_end - shot.cue_strike
    visible_action = min(action_seconds, 7.0)
    confidence = 5 * shot.strike_confidence + 3 * shot.stop_confidence
    view_bonus = 2.0 if CameraViewType.MAIN_TABLE.value in shot.camera_views else 0.0
    motion = float(evidence.get("independent_object_motion_count") or 0.0)
    motion_bonus = min(max(motion, 0.0), 3.0)
    score = context_score + visible_action + confidence + view_bonus + motion_bonus

    cautions = []
    if shot.manual_review_required or evidence.get("selection_review_reason"):
        cautions.append("saved_shot_flagged_for_review")
    if shot.clip_end + 0.1 < shot.physical_stop_timestamp:
        cautions.append("saved_trim_ends_before_measured_stop")
    update_time = confirmation.get("score_update_time", confirmation.get("score_update"))
    if isinstance(update_time, (int, float)) and update_time > shot.clip_end:
        cautions.append("score_update_after_saved_trim")
    if next_strike is not None and shot.clip_end >= next_strike:
        cautions.append("saved_trim_reaches_next_stroke")
        score -= 8.0

    return bucket, {
        "shot_id": shot.shot_id,
        "rank_score": round(score, 3),
        "reason_codes": reasons,
        "review_flags": cautions,
        "cue_strike": shot.cue_strike,
        "clip_start": shot.clip_start,
        "clip_end": shot.clip_end,
        "physical_stop": shot.physical_stop_timestamp,
        "next_live_strike": next_strike,
        "camera_views": shot.camera_views,
        "frame": frame.get("frame"),
        "pot_status": status.value if status is not None else None,
        "score_before": list(before) if before is not None else None,
        "score_after": list(after) if after is not None else None,
        "score_update_time": update_time,
        "score_confidence": confirmation.get("confidence"),
        "scoring_player": confirmation.get("scoring_player"),
        "confirmation_reason": confirmation.get("reason"),
    }


def shortlist(result: AnalysisResult, per_bucket: int = 12) -> dict:
    """Return independently ranked review candidates from a lightweight timeline."""
    if per_bucket < 1:
        raise ValueError("per_bucket must be positive")
    duration = result.metadata.duration or result.original_duration
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Timeline must contain a positive source duration")

    buckets: dict[str, list[dict]] = {name: [] for name in BUCKETS}
    exclusions: Counter[str] = Counter()
    # Even an editor-excluded stroke can bound the preceding Short. Use the
    # earliest subsequent live contact independently of review eligibility.
    next_strike = None
    for shot in sorted(
        result.shots, key=lambda item: (item.cue_strike, item.shot_id), reverse=True
    ):
        reason = shorts_exclusion(shot, duration)
        if reason:
            exclusions[reason] += 1
        else:
            bucket, candidate = _candidate(shot, next_strike)
            buckets[bucket].append(candidate)
        if not _is_replay(shot) and 0 <= shot.cue_strike <= duration:
            next_strike = shot.cue_strike

    for candidates in buckets.values():
        candidates.sort(key=lambda item: (-item["rank_score"], item["cue_strike"], item["shot_id"]))

    return {
        "job_id": result.job_id,
        "source_path": result.source_path,
        "shot_count": len(result.shots),
        "eligible_by_bucket": {key: len(items) for key, items in buckets.items()},
        "excluded_by_reason": dict(exclusions),
        "candidates_by_bucket": {key: items[:per_bucket] for key, items in buckets.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path, help="Processed job's timeline.json")
    parser.add_argument("--per-bucket", type=int, default=12, help="Candidates in each bucket")
    parser.add_argument("--output", type=Path, help="Write the JSON shortlist to this path")
    args = parser.parse_args()
    try:
        result = AnalysisResult.model_validate_json(args.timeline.read_bytes())
        output = json.dumps(shortlist(result, args.per_bucket), indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(output + "\n", encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not args.output:
        print(output)


if __name__ == "__main__":
    main()
