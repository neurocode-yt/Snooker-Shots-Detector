import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.studio.server import Edit, create_studio
from apps.studio.candidates import combine, review_candidates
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


def test_desktop_title_and_optional_number(studio):
    client, _ = studio
    shot = edit(dict(shot_id=2, start=0, strike=1, end=3))
    shot.update(title="Club Final\r\n  Judd Trump", footer="My channel")
    settings = Edit(**shot).settings()
    assert settings.top_text == "Club Final\nJudd Trump"
    assert settings.bottom_text == "My channel"
    assert not settings.show_shot_number
    preview = client.post("/titles", json=shot).content
    assert preview.startswith(b"\x89PNG")
    for change in ({"show_shot_number": True}, {"title": "Club Final Judd Trump"}, {"footer": ""}):
        assert client.post("/titles", json=shot | change).content != preview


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

    renders = []

    def render(
        result, shot, settings, path, config, *, enhance, report, manual_paths, require_paths
    ):
        assert require_paths and manual_paths is None
        report["paths"] = True
        assert shot.shot_id == 2 and shot.clip_start == 10.5 and enhance
        renders.append(settings.player_names)
        path.write_bytes(b"ready")

    monkeypatch.setattr("apps.studio.server.render_short", render)
    draft = client.post("/export/" + key + "?draft=true", json=[chosen]).json()
    assert wait(client, draft)["files"] == ["Shot 002.mp4"]
    assert not (tmp_path / "exports").exists()
    token = client.post("/export/" + key, json=[chosen]).json()
    assert wait(client, token)["files"] == ["Shot 002.mp4"]
    assert client.get("/exports/" + token).json()["reports"] == [{"paths": True}]
    assert client.get("/exports/" + token + "/0").content == b"ready"
    opened = []
    monkeypatch.setattr("apps.studio.server.os.startfile", opened.append, raising=False)
    assert client.get(f"/exports/{token}/open").status_code in (404, 405)
    assert client.post(f"/exports/{token}/open").is_success
    assert Path(opened[0]) == tmp_path / "exports" / token[:10]
    latest = client.get("/latest-export").json()
    assert latest["files"] == ["Shot 002.mp4"]
    url = "/exports/" + latest["token"]
    assert client.get(url + "/0", headers={"Range": "bytes=0-2"}).content == b"rea"
    assert client.post(url + "/play/0").is_success
    assert Path(opened[1]) == Path(opened[0]) / "Shot 002.mp4"
    assert client.post(url + "/play/1").status_code == 404
    assert renders == ["Alex"]
    changed = client.post("/export/" + key, json=[chosen | {"title": "Changed"}]).json()
    wait(client, changed)
    assert renders == ["Alex", "Changed"]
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
    preview = client.get(f"/preview/{key}/1?start=0.2&end=1.6", headers={"Range": "bytes=0-31"})
    assert preview.status_code == 206 and b"ftyp" in preview.content
    assert client.get(f"/preview/{key}/1?start=-1&end=2").status_code == 400
    part = client.get("/video/" + key, headers={"Range": "bytes=0-31"})
    assert part.status_code == 206 and b"ftyp" in part.content
    assert not store.list_jobs()
    shot = edit(opened["shots"][0])
    assert client.post("/export/" + key, json=[shot | {"strike": 3}]).status_code == 400
    shot.update(start=0.2, end=1.6)
    blocked = wait(client, client.post("/export/" + key, json=[shot]).json())
    assert not blocked["files"]
    assert blocked["needs_paths"][0]["id"] == shot["shot_id"]
    shot["paths"] = {
        "cue": [[0.15, 0.5], [0.4, 0.5], [0.6, 0.7]],
        "target": [[0.43, 0.5], [0.8, 0.5]],
        "color": "blue",
    }
    token = client.post("/export/" + key, json=[shot]).json()
    state = wait(client, token)
    assert state["reports"] == [{"paths": True}]
    raw = ffprobe_json(Path(state["folder"]) / state["files"][0])
    video = next(s for s in raw["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    assert any(s["codec_type"] == "audio" for s in raw["streams"])
    assert float(video["duration"]) == pytest.approx(1.4 + 0.28 + 1.4 / 0.8, abs=0.1)
    assert client.post("/import", files={"file": ("junk.mp4", b"broken")}).status_code == 400


def test_sparse_match_supplements_strict_selection_with_distinct_review_candidates():
    shots = [
        ShotRecord(
            shot_id=i,
            clip_start=i * 10,
            cue_strike=i * 10 + 2,
            clip_end=i * 10 + 8,
            evidence={
                "score_matched_existing_contact": 1.0,
                "score_delta": 1,
                "score_update_time": i * 10 + 6,
            },
        )
        for i in range(30)
    ]
    shots[0].possible_replay = True
    shots[1].included = False
    shots[2].evidence["score_update_time"] = 100
    shots[3].evidence["source_review"] = {"status": "no_pot"}
    result = AnalysisResult(
        job_id="match",
        source_path="video",
        metadata=VideoMetadata(path="video", duration=310),
        shots=shots,
    )
    reviews = review_candidates(result)
    assert len(reviews) == 26
    assert all("review" in row["reasons"][0] for row in reviews)
    strict = [{"shot_id": 22, "cue_strike": 222, "category": "safety"}]
    combined = combine(strict, reviews)
    assert combined[0] == strict[0]
    assert len({s["shot_id"] for s in combined}) == 20
