"""Additional editorial choices for matches with sparse strict rankings."""

import hashlib
import json
from math import dist
from snooker_ai.utils.persistence import atomic_text
from snooker_ai.rendering.shorts_trajectory import detect_trajectory
from snooker_ai.best_shots.shortlist import shorts_exclusion
from snooker_ai.types import PotStatus


def review_candidates(result):
    """Rank score-linked strokes independently of the confirmed highlight detector."""
    rows = []
    duration = result.metadata.duration or result.original_duration
    for s in result.shots:
        e = s.evidence
        if shorts_exclusion(s, duration) or s.pot_status in {PotStatus.FOUL, PotStatus.NO_POT}:
            continue
        if (e.get("source_review") or {}).get("status") == "no_pot":
            continue
        delta = e.get("score_delta")
        update = e.get("score_update_time")
        confirmed = s.pot_status == PotStatus.POT
        linked = (
            e.get("score_matched_existing_contact")
            and isinstance(delta, (float, int))
            and 1 <= delta <= 7
            and isinstance(update, (float, int))
            and s.cue_strike <= update <= min(s.cue_strike + 12, s.clip_end + 3)
        )
        if not confirmed and not linked:
            continue
        action = s.clip_end - s.cue_strike
        if action < 1:
            continue
        score = (
            3 * confirmed
            + 2 * ("main_table" in s.camera_views)
            + min(action, 6)
            + 2 * s.strike_confidence
            + s.stop_confidence
            + min(float(e.get("independent_object_motion_count") or 0), 3) * 0.5
        )
        rows.append(
            dict(
                shot_id=s.shot_id,
                cue_strike=s.cue_strike,
                score=score,
                reasons=["Recorded pot" if confirmed else "Score change after contact · review"],
            )
        )
    return sorted(rows, key=lambda row: -row["score"])


def combine(strict, additional, limit=20):
    chosen = []
    for row in [*strict, *additional]:
        if any(
            row["shot_id"] == other["shot_id"]
            or abs(row["cue_strike"] - other["cue_strike"]) <= 0.6
            for other in chosen
        ):
            continue
        chosen.append(row)
        if len(chosen) == limit:
            break
    return chosen


def path_pick(shot, trace):
    """Prefer longer measured paths and changes of direction over duration alone."""
    distance = sum(dist(a, b) for a, b in zip(trace.cue, trace.cue[1:]))
    pot = dist(*trace.object_ball)
    return dict(
        shot_id=shot.shot_id,
        cue_strike=shot.cue_strike,
        score=round(min(distance, 2) + 2 * pot, 3),
        reasons=[
            trace.object_color.capitalize()
            + " pot · "
            + ("long cue-ball route" if distance > 1 else "tracked ball paths")
        ],
    )


def path_candidates(store, result, reviews, *, scan=False):
    """Cache a bounded second pass for projects lacking enough highlights."""
    signature = hashlib.sha256(
        json.dumps(
            [
                1,
                store.validate_saved_source(result.job_id),
                [s.model_dump(mode="json") for s in result.shots],
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    cache = store.job_dir(result.job_id) / "studio-paths.json"
    try:
        saved = json.loads(cache.read_bytes())
        if saved["signature"] == signature:
            return saved["rows"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not scan:
        return None
    shots = {s.shot_id: s for s in result.shots}
    rows = []
    for row in reviews[:48]:
        shot = shots[row["shot_id"]]
        trace = detect_trajectory(result, shot, live=True)
        if trace and len(trace.object_ball) == 2:
            rows.append(path_pick(shot, trace))
        if len(rows) >= 12:
            break
    rows.sort(key=lambda row: -row["score"])
    atomic_text(cache, json.dumps(dict(signature=signature, rows=rows)))
    return rows
