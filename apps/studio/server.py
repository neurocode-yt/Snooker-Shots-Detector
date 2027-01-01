"""Private local workspace for desktop Shorts. The shared timeline is read-only."""

import io
import os
import re
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from apps.studio.candidates import combine, review_candidates, path_candidates

from snooker_ai.best_shots.player_catalog import match_player_catalog
from snooker_ai.best_shots.service import best_shots_for_job, BestShotsBusy
from snooker_ai.best_shots.shortlist import shorts_exclusion
from snooker_ai.ingestion.probe import probe_video
from snooker_ai.jobs.store import JobStore
from snooker_ai.rendering.shorts import ShortsSettings, render_short, title_overlay, PathsNeeded
from snooker_ai.rendering.shorts_trajectory import Trajectory
from snooker_ai.types import AnalysisResult, ShotRecord
from snooker_ai.utils.ffmpeg import find_ffmpeg, run_command


Coord = Annotated[float, Field(ge=0, le=1)]
Route = Annotated[list[tuple[Coord, Coord]], Field(min_length=2, max_length=64)]


class Paths(BaseModel):
    cue: Route
    target: Route
    color: Literal["red", "yellow", "green", "brown", "blue", "pink", "black"]


class Edit(BaseModel):
    paths: Paths | None = None
    shot_id: int
    start: float
    end: float
    strike: float
    title: str = Field(max_length=160)
    show_shot_number: bool = False
    footer: str = Field(max_length=160)
    color: str
    zoom: float
    position: float
    style: str
    enhance: bool = False

    def settings(self):
        return ShortsSettings(
            player_names=self.title.strip() or "Snooker",
            top_text=self.title,
            show_shot_number=self.show_shot_number,
            bottom_text=self.footer,
            name_color=self.color,
            video_zoom=self.zoom,
            video_y=self.position,
            presentation=self.style,
        )


def create_studio(config, scratch: Path, destination: Path):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    store = JobStore(config)
    sources = {}
    previews = {}
    rendered_previews = {}
    exports = {}
    pool = ThreadPoolExecutor(max_workers=1)
    app.state.exports = exports

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return Response(str(exc), status_code=400)

    @app.exception_handler(FileNotFoundError)
    async def missing(request, exc):
        return Response("Source unavailable. Check the project in Snooker AI.", status_code=404)

    @app.get("/projects")
    def projects():
        rows = sorted(store.list_jobs(), key=lambda j: j.get("updated_at") or 0, reverse=True)
        return [
            dict(
                id=j["job_id"],
                name=re.sub(
                    r"^(?:\d{8}-\d{6}_)?[a-f0-9]{32}_", "", Path(j["source_path"]).stem
                ).replace("_", " "),
                count=j.get("shots_detected"),
                date=j.get("created_at"),
                mode=j.get("selection"),
            )
            for j in rows
            if j.get("status") in ("completed", "ready_for_review")
            and (store.job_dir(j["job_id"]) / "timeline.json").is_file()
        ]

    def register(result, shots):
        if not shots:
            raise ValueError("No eligible live shots. Check your match selection.")
        key = uuid.uuid4().hex
        sources[key] = result, {s.shot_id: s for s in shots}
        return dict(
            key=key,
            candidates=combine([], review_candidates(result)),
            duration=result.metadata.duration or result.original_duration,
            players=[],
            shots=[
                dict(
                    shot_id=s.shot_id,
                    start=s.clip_start,
                    end=s.clip_end,
                    strike=s.cue_strike,
                    player=None,
                )
                for s in shots
            ],
        )

    @app.get("/projects/{job}")
    def load(job: str):
        if job not in {p["id"] for p in projects()}:
            raise HTTPException(404, "Project unavailable")
        store.validate_saved_source(job)
        result = store.load_selection_analysis(job)
        if Path(result.source_path).resolve() != Path(store.get_meta(job)["source_path"]).resolve():
            raise ValueError("The project source changed.")
        duration = result.metadata.duration or result.original_duration
        shots = [s for s in result.shots if shorts_exclusion(s, duration) is None]
        return register(result, shots)

    def source(key):
        if key not in sources:
            raise HTTPException(404, "Open the project again.")
        return sources[key]

    @app.get("/best/{key}")
    def best(key: str):
        result, shots = source(key)
        try:
            ranked = best_shots_for_job(store, result.job_id, 20, resolve_players=False)["shots"]
        except BestShotsBusy as exc:
            raise HTTPException(409, str(exc)) from exc
        strict = [s for s in ranked if s["shot_id"] in shots]
        reviews = review_candidates(result)
        paths = (
            path_candidates(store, result, reviews, scan=True)
            if reviews and len(strict) < 5
            else []
        )
        return combine(strict, [*paths, *reviews])

    @app.get("/players/{key}")
    def players(key: str):
        result, _ = source(key)
        catalog = match_player_catalog(store, result)
        return dict(labels=catalog.labels(), assignments=catalog.assignments)

    @app.post("/import")
    def upload(file: UploadFile):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}:
            raise ValueError("Choose an MP4, MOV, WebM, MKV or AVI video.")
        path = scratch / (uuid.uuid4().hex + suffix)
        try:
            with path.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            meta = probe_video(path)
            if not meta.width or meta.duration < 0.25:
                raise ValueError("Video too short")
            shot = ShotRecord(
                shot_id=1,
                clip_start=0,
                clip_end=meta.duration,
                cue_strike=min(2, meta.duration / 2),
            )
            result = AnalysisResult(
                job_id=path.stem,
                source_path=str(path),
                metadata=meta,
                original_duration=meta.duration,
                shots=[shot],
            )
            # Keep the original for export and only convert for desktop playback.
            preview = None
            if suffix not in {".mp4", ".m4v", ".webm"} or meta.video_codec not in {
                "h264",
                "vp8",
                "vp9",
                "av1",
            }:
                preview = scratch / (path.stem + "-preview.mp4")
                run_command(
                    [
                        find_ffmpeg(),
                        "-v",
                        "error",
                        "-i",
                        str(path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0?",
                        "-vf",
                        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-c:a",
                        "aac",
                        str(preview),
                    ]
                )
            entry = register(result, [shot])
            if preview:
                previews[entry["key"]] = preview
            return entry
        except Exception as exc:
            path.unlink(missing_ok=True)
            raise ValueError("Cannot read this clip. Try a playable MP4.") from exc

    @app.get("/video/{key}")
    def video(key: str):
        return FileResponse(previews.get(key, source(key)[0].source_path))

    @app.get("/preview/{key}/{shot_id}")
    def preview(key: str, shot_id: int, start: float, end: float):
        result, shots = source(key)
        duration = result.metadata.duration or result.original_duration
        if shot_id not in shots or not 0 <= start < end <= duration + 0.05 or end - start > 180:
            raise ValueError("Check the shot trim. Preview up to 180 seconds at once.")
        path = scratch / f"{key}-{shot_id}-{start:.6f}-{end:.6f}.mp4"
        if not path.exists():
            partial = scratch / (uuid.uuid4().hex + ".mp4")
            try:
                run_command(
                    [
                        find_ffmpeg(),
                        "-v",
                        "error",
                        "-ss",
                        str(start),
                        "-t",
                        str(end - start),
                        "-i",
                        result.source_path,
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0?",
                        "-vf",
                        "scale=960:540:force_original_aspect_ratio=decrease:force_divisible_by=2",
                        "-c:v",
                        "libx264",
                        "-threads",
                        "3",
                        "-preset",
                        "ultrafast",
                        "-crf",
                        "19",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-movflags",
                        "+faststart",
                        str(partial),
                    ]
                )
                if not path.exists():
                    partial.replace(path)
            except RuntimeError as exc:
                raise ValueError("Could not decode this part of the source video.") from exc
            finally:
                partial.unlink(missing_ok=True)
        return FileResponse(path)

    @app.post("/titles")
    def titles(edit: Edit):
        buf = io.BytesIO()
        title_overlay(edit.settings(), edit.shot_id).resize((540, 960)).save(buf, "PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.post("/export/{key}")
    def export(key: str, edits: list[Edit], draft: bool = False):
        result, shots = source(key)
        duration = result.metadata.duration or result.original_duration
        if not edits or len({e.shot_id for e in edits}) != len(edits):
            raise ValueError("Select one or more distinct shots.")
        plan = []
        for e in edits:
            if e.shot_id not in shots or not (
                0 <= e.start <= e.strike < e.end <= duration + 0.05 and e.end - e.start >= 0.25
            ):
                raise ValueError(f"Check trim and strike for shot {e.shot_id}.")
            shot = shots[e.shot_id].model_copy(
                update=dict(clip_start=e.start, clip_end=e.end, cue_strike=e.strike)
            )
            manual = None
            if e.paths and e.style == "live_trajectory":
                manual = Trajectory(
                    e.start,
                    tuple(e.paths.cue),
                    tuple(e.paths.target),
                    1,
                    0.007,
                    e.paths.color,
                    e.strike,
                )
            plan.append((shot, e.settings(), e.enhance, (key, e.model_dump_json()), manual))
        token = uuid.uuid4().hex
        folder = (scratch if draft else destination) / token[:10]
        folder.mkdir(parents=True)
        state = exports[token] = dict(
            status="rendering",
            folder=str(folder),
            total=len(plan),
            files=[],
            reports=[],
            needs_paths=[],
        )

        def work():
            try:
                for shot, settings, enhance, identity, manual in plan:
                    state["shot_id"] = shot.shot_id
                    path = folder / f"Shot {shot.shot_id:03d}.mp4"
                    cached, report = rendered_previews.get(identity, (None, {}))
                    if cached and cached.is_file():
                        shutil.copyfile(cached, path)
                    else:
                        try:
                            render_short(
                                result,
                                shot,
                                settings,
                                path,
                                config,
                                enhance=enhance,
                                report=report,
                                manual_paths=manual,
                                require_paths=True,
                            )
                        except PathsNeeded as exc:
                            state["needs_paths"].append(
                                dict(id=shot.shot_id, message=str(exc), draw=exc.draw)
                            )
                            continue
                    if draft:
                        rendered_previews[identity] = path, report
                    state["reports"].append(report)
                    state["files"].append(path.name)
                state["status"] = "done"
            except Exception as exc:
                state.update(status="failed", error=str(exc)[:400])

        pool.submit(work)
        return token

    def batch(token):
        if token not in exports:
            raise HTTPException(404, "Export unavailable")
        return exports[token]

    @app.get("/latest-export")
    def latest_export():
        # Restore only files created under the Studio export naming scheme.
        files = [
            p
            for p in destination.glob("*/Shot *.mp4")
            if re.fullmatch(r"[0-9a-f]{10}", p.parent.name)
            and re.fullmatch(r"Shot [0-9]+\.mp4", p.name)
            and p.is_file()
            and p.resolve().parent.parent == destination.resolve()
        ]
        if not files:
            return None
        folder = max(files, key=lambda p: p.stat().st_mtime_ns).parent
        token = uuid.uuid4().hex
        exports[token] = dict(
            folder=str(folder),
            status="done",
            files=sorted(p.name for p in files if p.parent == folder),
        )
        return {"token": token, "files": exports[token]["files"]}

    @app.get("/exports/{token}")
    def progress(token: str):
        return batch(token)

    @app.post("/exports/{token}/open")
    def open_folder(token: str):
        launch(Path(batch(token)["folder"]))

    def launch(path):
        try:
            os.startfile(str(path))
        except OSError as exc:
            raise HTTPException(409, f"Windows could not open {path}") from exc

    def clip_path(token, index):
        state = batch(token)
        if not 0 <= index < len(state["files"]):
            raise HTTPException(404, "Still rendering")
        path = Path(state["folder"]) / state["files"][index]
        if not path.is_file():
            raise HTTPException(404, "Exported video was moved or deleted.")
        return path

    @app.post("/exports/{token}/play/{index:int}")
    def play_in_windows(token: str, index: int):
        launch(clip_path(token, index))

    @app.get("/exports/{token}/{index:int}")
    def finished(token: str, index: int):
        return FileResponse(clip_path(token, index), media_type="video/mp4")

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "web", html=True))
    return app
