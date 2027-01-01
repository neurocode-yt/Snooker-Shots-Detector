"""Cache best-shot results against the current saved timeline and source."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from snooker_ai.best_shots.detector import MODEL_VERSION, detect_best_shots
from snooker_ai.best_shots.player_catalog import PlayerId, match_player_catalog
from snooker_ai.jobs.lease import BEST_SHOTS_LOCK, JobLease
from snooker_ai.jobs.store import JobStore
from snooker_ai.types import AnalysisResult, JobStatus
from snooker_ai.utils.persistence import atomic_text


class BestShotsBusy(Exception):
    """Another request is already scanning this match."""


def _snapshot(store: JobStore, job_id: str) -> tuple[AnalysisResult, str]:
    meta = store.get_meta(job_id)
    if meta.get("status") not in {JobStatus.COMPLETED.value, JobStatus.READY_FOR_REVIEW.value}:
        raise ValueError("Finish processing the match before detecting its best shots")
    fingerprint = store.validate_saved_source(job_id)
    result = store.load_selection_analysis(job_id)
    if Path(result.source_path).resolve() != Path(meta["source_path"]).resolve():
        raise ValueError("Saved shots do not match this source video")
    signature = hashlib.sha256(
        json.dumps(
            [
                MODEL_VERSION,
                fingerprint,
                result.metadata.duration or result.original_duration,
                [shot.model_dump(mode="json") for shot in result.shots],
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return result, signature


def _cached(path: Path, signature: str) -> dict | None:
    try:
        data = json.loads(path.read_text("utf-8"))
        result = data["result"]
        if data["signature"] == signature and isinstance(result["shots"], list):
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def best_shots_for_job(
    store: JobStore,
    job_id: str,
    limit: int,
    player_id: PlayerId | None = None,
    *,
    resolve_players: bool = True,
) -> dict:
    """Return current suggestions without changing the saved shot selection."""
    path = store.job_dir(job_id) / "best_shots.json"
    result, signature = _snapshot(store, job_id)
    ranked = _cached(path, signature)
    if ranked is None:
        lease = JobLease(path.parent, BEST_SHOTS_LOCK)
        if not lease.acquire():
            raise BestShotsBusy("Best shot detection is already running for this match")
        try:
            result, signature = _snapshot(store, job_id)
            ranked = _cached(path, signature)
            if ranked is None:
                ranked = detect_best_shots(result)
                if signature != _snapshot(store, job_id)[1]:
                    raise BestShotsBusy("The match changed during the scan. Find best shots again.")
                atomic_text(
                    path,
                    json.dumps({"signature": signature, "result": ranked}, allow_nan=False),
                )
        finally:
            lease.release()
    if not resolve_players and player_id is None:
        # Desktop loads player evidence independently so cached picks open immediately.
        return {**ranked, "players": [], "shots": ranked["shots"][:limit]}
    players = match_player_catalog(store, result)
    shots = []
    for shot in ranked["shots"]:
        assignment = players.assignments.get(shot["shot_id"])
        if player_id is None or assignment == player_id:
            shots.append({**shot, "player_id": assignment})
            if len(shots) >= limit:
                break
    return {**ranked, "players": players.labels(), "shots": shots}
