"""Saved-shot Shorts setup, best-shot detection, and export endpoints."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import HTTPException, Query, Request
from fastapi.responses import FileResponse, Response
from snooker_ai.utils.models import BaseModel

from snooker_ai.best_shots.player_catalog import PlayerId, match_player_catalog
from snooker_ai.best_shots.service import BestShotsBusy, best_shots_for_job
from snooker_ai.rendering.shorts import PRESETS, ShortsSettings, preview_png, selection_key


class PreviewBody(BaseModel):
    settings: ShortsSettings
    shot_id: int
    batch_id: str | None = None


def public_batch(batch, fallback_players: dict[int, PlayerId] | None = None):
    if batch is None:
        return None
    # New batches seal striker assignments when rendering starts. Older batches
    # can be displayed against the saved timeline when opened in the editor.
    assignments = batch.get("shot_players")
    clips = []
    for clip in batch["clips"]:
        player = (
            assignments.get(str(clip["shot_id"]))
            if assignments is not None
            else (fallback_players or {}).get(clip["shot_id"])
        )
        clips.append(
            {
                **{key: value for key, value in clip.items() if key != "file_identity"},
                "player_id": player,
            }
        )
    return {
        key: value
        for key, value in batch.items()
        if key not in {"source_fingerprint", "shot_players", "clips"}
    } | {"clips": clips}


def source_playback_bounds(shot):
    """Keep the detector's measured finish when a saved export trim cuts it short."""
    start, end = shot["clip_start"], shot["clip_end"]
    stop = shot.get("observed_stop")
    if isinstance(stop, (int, float)) and end < stop <= shot["cue_strike"] + 12:
        end = stop
    return {**shot, "preview_start": start, "preview_end": end}


def install_shorts_routes(app, manager, edit_review, open_folder):
    async def call(operation):
        try:
            return await asyncio.to_thread(operation)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def same_origin(request: Request):
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(403, "Request Shorts from Snooker AI")

    @app.get("/api/jobs/{job_id}/shorts")
    async def setup(job_id: str, batch_id: str | None = None):
        def load():
            result, shots = (
                manager.load_batch_source(job_id, batch_id)
                if batch_id
                else manager.load_source(job_id, allow_empty=True)
            )
            batch = manager.read(job_id, batch_id) if batch_id else manager.latest(job_id)
            players = match_player_catalog(manager.store, result)
            assignments = players.assignments
            if batch_id and batch.get("shot_players") is not None:
                assignments = {s.shot_id: batch["shot_players"].get(str(s.shot_id)) for s in shots}
            batch_player = batch["settings"].get("player_id") if batch and not batch_id else None
            current_selection = [
                s
                for s in shots
                if batch_player is None or assignments.get(s.shot_id) == batch_player
            ]
            return {
                "players": players.labels(),
                "presets": PRESETS,
                "defaults": ShortsSettings(player_names="Player name").model_dump(),
                "shots": [
                    {
                        "shot_id": s.shot_id,
                        "start": s.clip_start,
                        "end": s.clip_end,
                        "needs_review": s.manual_review_required,
                        "player_id": assignments.get(s.shot_id),
                    }
                    for s in shots
                ],
                "batch": public_batch(batch, assignments),
                "selection_changed": bool(
                    batch and batch["selection_key"] != selection_key(result, current_selection)
                ),
            }

        return await call(load)

    @app.post("/api/jobs/{job_id}/shorts/preview")
    async def preview(job_id: str, body: PreviewBody):
        def render():
            settings = body.settings
            if body.batch_id:
                result, shots = manager.load_batch_source(job_id, body.batch_id)
                batch = manager.read(job_id, body.batch_id)
                if batch["status"] != "completed":
                    settings = settings.model_copy(
                        update={"presentation": batch["settings"].get("presentation", "single")}
                    )
            else:
                result, shots = manager.load_source(job_id)
            shot = next((s for s in shots if s.shot_id == body.shot_id), None)
            if shot is None:
                raise FileNotFoundError("Included live shot not found")
            return preview_png(result, settings, shot)

        return Response(
            await call(render), media_type="image/png", headers={"Cache-Control": "no-store"}
        )

    @app.post("/api/jobs/{job_id}/shorts", status_code=202)
    async def start(job_id: str, body: ShortsSettings, request: Request):
        same_origin(request)
        return public_batch(
            await call(lambda: edit_review(job_id, lambda: manager.submit(job_id, body)))
        )

    @app.get("/api/jobs/{job_id}/shorts/best-shots")
    async def best_shots(
        response: Response,
        job_id: str,
        limit: int = Query(5, ge=1, le=20),
        player_id: PlayerId | None = None,
    ):
        try:
            result = await call(lambda: best_shots_for_job(manager.store, job_id, limit, player_id))
            response.headers["Cache-Control"] = "no-store"
            return {**result, "shots": [source_playback_bounds(shot) for shot in result["shots"]]}
        except BestShotsBusy as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/jobs/{job_id}/shorts/{batch_id}")
    async def status(job_id: str, batch_id: str):
        return public_batch(await call(lambda: manager.read(job_id, batch_id)))

    @app.post("/api/jobs/{job_id}/shorts/{batch_id}/pause")
    async def pause(job_id: str, batch_id: str, request: Request):
        same_origin(request)
        return public_batch(await call(lambda: manager.pause(job_id, batch_id)))

    @app.post("/api/jobs/{job_id}/shorts/{batch_id}/resume", status_code=202)
    async def resume(job_id: str, batch_id: str, request: Request):
        same_origin(request)
        return public_batch(await call(lambda: manager.resume(job_id, batch_id)))

    @app.get("/api/jobs/{job_id}/shorts/{batch_id}/zip")
    async def download_zip(job_id: str, batch_id: str):
        batch = await call(lambda: manager.read(job_id, batch_id))
        if batch["status"] != "completed":
            raise HTTPException(409, "Wait until this Shorts batch has finished")
        path = manager.directory(job_id, batch_id) / "shorts.zip"
        if not path.is_file():
            raise HTTPException(404, "ZIP is missing. Create this batch again to rebuild it.")
        return FileResponse(
            path, filename=f"snooker-shorts-{batch_id}.zip", media_type="application/zip"
        )

    @app.get("/api/jobs/{job_id}/shorts/{batch_id}/clips/{shot_id}")
    async def download_clip(job_id: str, batch_id: str, shot_id: int, inline: bool = False):
        batch = await call(lambda: manager.read(job_id, batch_id))
        clip = next((c for c in batch["clips"] if c["shot_id"] == shot_id), None)
        if clip is None:
            raise HTTPException(404, "This Short is not ready yet")
        directory = manager.directory(job_id, batch_id).resolve()
        path = (directory / clip["filename"]).resolve()
        if path.parent != directory or not path.is_file():
            raise HTTPException(404, "Short not found")
        return FileResponse(
            path,
            filename=path.name,
            media_type="video/mp4",
            content_disposition_type="inline" if inline else "attachment",
        )

    @app.post("/api/jobs/{job_id}/shorts/{batch_id}/open-folder")
    async def show_folder(job_id: str, batch_id: str, request: Request):
        same_origin(request)
        await call(lambda: manager.read(job_id, batch_id))
        path = manager.directory(job_id, batch_id)
        await call(lambda: open_folder(Path(path)))
        return {"message": "Opened the Shorts folder"}
