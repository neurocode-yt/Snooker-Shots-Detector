import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.studio.server import create_studio
from snooker_ai.jobs.store import JobStore
from snooker_ai.types import AnalysisResult, ShotRecord, VideoMetadata
from snooker_ai.utils.ffmpeg import ffprobe_json, find_ffmpeg, run_command


@pytest.fixture
def studio(tmp_path, config):
    config._data["device"] = "cpu"
    config._data["paths"]["jobs_dir"] = str(tmp_path / "jobs")
    config._data["paths"]["uploads_dir"] = str(tmp_path / "uploads")
    with TestClient(create_studio(config, tmp_path, tmp_path / "exports")) as client:
        yield client, JobStore(config)


def wait(client, token):
    for _ in range(600):
        state = client.get("/exports/" + token).json()
        if state["status"] != "rendering":
            assert state["status"] == "done", state
            return state
        time.sleep(0.1)
    pytest.fail("Timed out awaiting export")


def edit(shot):
    return dict(
        **shot,
        title="Alex",
        footer="Snooker 2026",
        color="#ffd700",
        zoom=1.1,
        position=0.5,
        style="live_trajectory",
        enhance=True,
    )


def test_project_shorts_do_not_modify_the_saved_selection(studio, tmp_path, monkeypatch):
    client, store = studio
    source = tmp_path / "my_match.mp4"
    source.write_bytes(b"match")
    job = store.create(source)
    result = AnalysisResult(
        job_id=job,
        source_path=str(source),
        metadata=VideoMetadata(path=str(source), duration=25),
        shots=[
            ShotRecord(
                shot_id=i,
                clip_start=i * 5,
                cue_strike=i * 5 + 1,
                clip_end=i * 5 + 3,
                possible_replay=i == 3,
            )
            for i in (1, 2, 3)
        ],
    )
    store.save_analysis(result)
    store.update_progress(job, 1, "ready_for_review", "Ready", shots_detected=3)
    before = store.load_selection_analysis(job).model_dump()
    assert client.get("/projects").json()[0]["name"] == "my match"
    opened = client.get("/projects/" + job).json()
    key = opened["key"]
    assert [s["shot_id"] for s in opened["shots"]] == [1, 2]
    monkeypatch.setattr(
        "snooker_ai.best_shots.service.detect_best_shots",
        lambda result: {"shots": [{"shot_id": 2}]},
    )
    assert client.get("/best/" + key).json() == [{"shot_id": 2}]
    chosen = edit(opened["shots"][1])
    chosen["start"] = 10.5
    assert client.post("/titles", json=chosen).content.startswith(b"\x89PNG")
    assert client.post("/export/" + key, json=[chosen, chosen]).status_code == 400
    assert client.post("/export/" + key, json=[chosen | {"shot_id": 3}]).status_code == 400

    def render(result, shot, settings, path, config, *, enhance):
        assert shot.shot_id == 2 and shot.clip_start == 10.5 and enhance
        path.write_bytes(b"ready")

    monkeypatch.setattr("apps.studio.server.render_short", render)
    token = client.post("/export/" + key, json=[chosen]).json()
    assert wait(client, token)["files"] == ["Shot 002.mp4"]
    assert client.get("/exports/" + token + "/0").content == b"ready"
    assert store.load_selection_analysis(job).model_dump() == before


def test_import_preview_trim_and_render_vertical_clip(studio, tmp_path):
    client, store = studio
    path = tmp_path / "source.avi"
    run_command(
        [
            find_ffmpeg(),
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=640x360:rate=25:duration=2",
            "-c:v",
            "mpeg4",
            str(path),
        ]
    )
    opened = client.post("/import", files={"file": (path.name, path.read_bytes())}).json()
    key = opened["key"]
    part = client.get("/video/" + key, headers={"Range": "bytes=0-31"})
    assert part.status_code == 206 and b"ftyp" in part.content
    assert not store.list_jobs()
    shot = edit(opened["shots"][0])
    assert client.post("/export/" + key, json=[shot | {"strike": 3}]).status_code == 400
    token = client.post("/export/" + key, json=[shot | {"start": 0.2, "end": 1.6}]).json()
    state = wait(client, token)
    raw = ffprobe_json(Path(state["folder"]) / state["files"][0])
    video = next(s for s in raw["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(s["codec_type"] == "audio" for s in raw["streams"])
    assert float(video["duration"]) == pytest.approx(1.4 + 0.28 + 1.4 / 0.8, abs=0.1)
    assert client.post("/import", files={"file": ("junk.mp4", b"broken")}).status_code == 400
