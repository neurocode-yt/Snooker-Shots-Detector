"""Resolve names and shot categories from saved match evidence."""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from snooker_ai.best_shots.player_names import match_player_names
from snooker_ai.best_shots.players import player_sides, visual_player_sides
from snooker_ai.best_shots.shortlist import shorts_exclusion
from snooker_ai.pot_detection.source_scores import cached_source_scores
from snooker_ai.types import AnalysisResult

if TYPE_CHECKING:
    from snooker_ai.jobs.store import JobStore

PlayerId = Literal["left", "right"]
PLAYER_IDS: tuple[PlayerId, PlayerId] = ("left", "right")
ScoreCache = tuple[Path, int, int, int]


@dataclass(frozen=True)
class MatchPlayers:
    names: tuple[str, str]
    assignments: dict[int, PlayerId]

    def labels(self) -> list[dict[str, str]]:
        if not (any(self.names) or self.assignments):
            return []
        return [
            {"id": player, "name": name or f"{player.title()} player"}
            for player, name in zip(PLAYER_IDS, self.names, strict=True)
        ]


def _score_caches(store: JobStore, result: AnalysisResult) -> tuple[ScoreCache, ...]:
    """Prefer this job's saved observations, then other versions of its source."""
    own = store.job_dir(result.job_id)
    source = Path(result.source_path).resolve()
    candidates = [own]
    for job in store.list_jobs():
        if (
            job["job_id"] != result.job_id
            and job.get("source_path")
            and Path(job["source_path"]).resolve() == source
        ):
            candidates.append(store.job_dir(job["job_id"]))
    revisions = []
    for directory in candidates:
        try:
            stat = (directory / "source_scores.json").stat()
        except OSError:
            continue
        try:
            timeline_revision = (directory / "timeline.json").stat().st_mtime_ns
        except OSError:
            timeline_revision = 0
        revisions.append((directory, stat.st_mtime_ns, stat.st_size, timeline_revision))
    return tuple(sorted(revisions, key=lambda item: (item[0] != own, -item[1])))


def _same_source_sides(
    result: AnalysisResult, reference: AnalysisResult, confirmed: dict[int, int]
) -> dict[int, int]:
    """Reuse an established side only for the same timed contact in another saved version."""
    if Path(result.source_path).resolve() != Path(reference.source_path).resolve():
        return {}
    anchors = sorted(
        (shot.cue_strike, confirmed[shot.shot_id])
        for shot in reference.shots
        if shot.shot_id in confirmed
    )
    times = [time for time, _ in anchors]
    sides = {}
    duration = result.metadata.duration or result.original_duration
    for shot in result.shots:
        if shorts_exclusion(shot, duration) is not None:
            continue
        first = bisect_left(times, shot.cue_strike - 0.30)
        last = bisect_right(times, shot.cue_strike + 0.30)
        nearby = {side for _, side in anchors[first:last]}
        if len(nearby) == 1:
            sides[shot.shot_id] = nearby.pop()
    return sides


@lru_cache(maxsize=10)
def _catalog(
    store: JobStore,
    compact_result: str,
    score_caches: tuple[ScoreCache, ...],
    source_revision: tuple[int, int] | None,
    recommendations: frozenset[int],
) -> MatchPlayers:
    result = AnalysisResult.model_validate_json(compact_result)
    duration = result.metadata.duration or result.original_duration
    readings = []
    related = None
    for directory, _, _, _ in score_caches:
        scores = cached_source_scores(result.source_path, duration, store.config, directory)
        if not scores:
            continue
        if not readings:
            readings = scores
        if directory != store.job_dir(result.job_id):
            try:
                reference = AnalysisResult.model_validate_json(
                    (directory / "timeline.json").read_bytes()
                )
                related = _same_source_sides(
                    result, reference, player_sides(reference, score_readings=scores)
                )
            except (OSError, ValueError):
                continue
            break
    names = match_player_names(result)
    sides = player_sides(result, score_readings=readings)
    if related:
        sides = related | sides
    eligible = {
        shot.shot_id
        for shot in result.shots
        if shot.shot_id not in sides
        and (shot.included or shot.shot_id in recommendations)
        and shorts_exclusion(shot, duration) is None
    }
    if eligible:
        visual = visual_player_sides(result, eligible, score_readings=readings, known_sides=sides)
        sides.update(player_sides(result, score_readings=readings, visual_sides=visual))
    return MatchPlayers(names, {key: PLAYER_IDS[side] for key, side in sides.items()})


def _suggestion_ids(directory: Path) -> frozenset[int]:
    # This only prioritizes which shot windows should be checked. Actual
    # attribution always comes from the current source and timeline.
    try:
        saved = json.loads((directory / "best_shots.json").read_bytes())
        return frozenset(
            row["shot_id"] for row in saved["result"]["shots"] if type(row["shot_id"]) is int
        )
    except (OSError, ValueError, TypeError, KeyError):
        return frozenset()


def match_player_catalog(store: JobStore, result: AnalysisResult) -> MatchPlayers:
    signature = None
    try:
        stat = Path(result.source_path).stat()
        signature = (stat.st_size, stat.st_mtime_ns)
    except OSError:
        pass
    return _catalog(
        store,
        result.model_dump_json(exclude={"features", "events", "scenes", "strike_candidates"}),
        _score_caches(store, result),
        signature,
        _suggestion_ids(store.job_dir(result.job_id)),
    )
