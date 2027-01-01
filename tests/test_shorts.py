"""Independent selection, durable exports, API boundaries and actual MP4 output."""

import io
import json
import subprocess
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from apps.api.main import create_app
from snooker_ai.jobs.lease import JobLease
from snooker_ai.jobs.store import JobStore
from snooker_ai.rendering.shorts import (
    PRESETS,
    ShortsManager,
    ShortsSettings,
    geometry,
    preview_png,
    render_short,
    selected_shots,
    short_duration,
    shot_filename,
    shot_title,
    title_overlay,
)
from snooker_ai.rendering.shorts_trajectory import Trajectory
from snooker_ai.types import AnalysisResult, PotStatus, ShotRecord, ShotUpdate, VideoMetadata
from snooker_ai.utils.ffmpeg import ffprobe_json, find_ffmpeg, run_command


@pytest.fixture
def saved_shorts(config, tmp_path):
    config._data["device"] = "cpu"
    config._data["paths"]["jobs_dir"] = str(tmp_path / "jobs")
    config._data["paths"]["uploads_dir"] = str(tmp_path / "uploads")
    source = tmp_path / "source.mp4"
    source.write_bytes(b"fake source")
    store = JobStore(config)
    job = store.create(source)
    result = AnalysisResult(
        job_id=job,
        source_path=str(source),
        original_duration=4,
        metadata=VideoMetadata(path=str(source), duration=4, fps=25, width=640, height=360),
        shots=[
            ShotRecord(shot_id=1, clip_start=0.2, cue_strike=0.4, clip_end=0.9),
            ShotRecord(shot_id=2, clip_start=1, cue_strike=1.3, clip_end=1.8, included=False),
            ShotRecord(shot_id=3, clip_start=2, cue_strike=2.2, clip_end=2.9),
            ShotRecord(shot_id=4, clip_start=3, cue_strike=3.2, clip_end=3.8, possible_replay=True),
        ],
    )
    store.save_analysis(result)
    store.update_progress(job, 1, "ready_for_review", "Saved shots", shots_detected=4)
    return config, store, result


def wait_batch(manager, job, batch_id):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        batch = manager.read(job, batch_id)
        if batch["status"] not in {"queued", "rendering"} and not JobLease.is_running(
            manager.root(job), ".shorts.lock"
        ):
            return batch
        time.sleep(0.02)
    pytest.fail("Shorts batch did not finish")


def fake_render(result, shot, settings, output, config):
    output.write_bytes(f"rendered {shot.shot_id} {shot.clip_start} {shot.clip_end}".encode())


def test_saved_selection_keeps_live_included_shots_without_mutation(saved_shorts):
    config, store, result = saved_shorts
    before = result.model_dump()
    assert [s.shot_id for s in selected_shots(result, config)] == [1, 3]
    assert result.model_dump() == before
    result.shots[2].camera_views = ["slow_motion_replay"]
    assert [s.shot_id for s in selected_shots(result, config)] == [1]
    result.shots[0].linked_live_shot_id = 9
    with pytest.raises(ValueError, match="Include at least"):
        selected_shots(result, config)


@pytest.mark.parametrize(
    "patch", [{"clip_start": -1}, {"clip_end": 10}, {"clip_end": 0.1}, {"clip_start": float("nan")}]
)
def test_invalid_boundaries_cannot_generate_short(saved_shorts, patch):
    config, _, result = saved_shorts
    for key, value in patch.items():
        setattr(result.shots[0], key, value)
    with pytest.raises(ValueError, match="invalid saved boundaries"):
        selected_shots(result, config)


@pytest.mark.parametrize(
    "patch",
    [
        {"player_names": "  "},
        {"background": "red;movie=secret"},
        {"video_zoom": float("nan")},
        {"video_zoom": 9},
        {"title_y": 1900},
        {"shot_names": {1: "a" * 161}},
        {"voiceover": True},
    ],
)
def test_settings_are_bounded_and_only_support_visual_work(saved_shorts, patch):
    with pytest.raises(ValidationError):
        ShortsSettings.model_validate({"player_names": "Judd", **patch})


def test_names_are_literal_unicode_and_filenames_are_safe():
    settings = ShortsSettings(
        player_names='Ronnie / Judd: <final> "match"', shot_names={3: "赵心童"}
    )
    assert shot_title(settings, 3) == "赵心童 - Shot 03"
    assert shot_filename(settings, 3) == "赵心童 - Shot 03.mp4"
    filename = shot_filename(settings, 1)
    assert not any(c in filename for c in '<>:"/\\|?*')
    assert filename.endswith("Shot 01.mp4")
    assert shot_filename(ShortsSettings(player_names="CON"), 1) == "CON - Shot 01.mp4"


def test_preview_and_overlay_keep_table_geometry_and_fit_long_names():
    settings = ShortsSettings(player_names="Very long player name " * 7)
    assert geometry((1920, 1080), settings) == (1080, 608, 0, 656)
    assert geometry((1080, 1920), settings) == (1080, 1920, 0, 0)
    overlay = title_overlay(settings, 3)
    assert overlay.size == (1080, 1920)
    bounds = overlay.crop((0, 0, 1080, 600)).getbbox()
    assert bounds and 0 <= bounds[0] < bounds[2] <= 1080
    assert bounds[1] >= settings.title_y
    assert overlay.crop((0, 1500, 1080, 1920)).getbbox()


def test_failure_resume_keeps_completed_clips_and_zip_only_contains_selected_videos(
    saved_shorts, monkeypatch
):
    config, store, result = saved_shorts
    settings = ShortsSettings(player_names="Judd Trump", shot_names={3: "Mark Allen"})
    calls = []

    def fail_once(result, shot, settings, output, config):
        calls.append(shot.shot_id)
        if shot.shot_id == 3 and calls.count(3) == 1:
            raise RuntimeError("Simulated interrupted encoder")
        fake_render(result, shot, settings, output, config)

    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", fail_once)
    monkeypatch.setattr(
        store, "load_analysis", lambda *a: pytest.fail("Must use the compact timeline")
    )
    parent = store.get_meta(result.job_id)
    manager = ShortsManager(config, store)
    try:
        started = manager.submit(result.job_id, settings)
        first = wait_batch(manager, result.job_id, started["batch_id"])
        assert first["status"] == "failed" and first["completed"] == 1
        assert "Simulated" in first["error"]
        complete = wait_batch(
            manager, result.job_id, manager.submit(result.job_id, settings)["batch_id"]
        )
        assert complete["status"] == "completed" and complete["completed"] == 2
        assert calls == [1, 3, 3]
        with zipfile.ZipFile(
            manager.directory(result.job_id, complete["batch_id"]) / "shorts.zip"
        ) as archive:
            assert archive.namelist() == ["Judd Trump - Shot 01.mp4", "Mark Allen - Shot 03.mp4"]
        assert manager.submit(result.job_id, settings)["status"] == "completed"
        assert calls == [1, 3, 3]
        assert store.get_meta(result.job_id) == parent
        assert store.load_selection_analysis(result.job_id).model_dump() == result.model_dump()
    finally:
        manager.close()


def test_duplicate_batches_block_and_existing_snapshot_survives_later_edits(
    saved_shorts, monkeypatch
):
    config, store, result = saved_shorts
    entered, release = threading.Event(), threading.Event()

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        fake_render(*args)

    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", blocked)
    manager = ShortsManager(config, store)
    try:
        started = manager.submit(result.job_id, ShortsSettings(player_names="Player"))
        assert entered.wait(5)
        with pytest.raises(ValueError, match="already queued"):
            manager.submit(result.job_id, ShortsSettings(player_names="Other"))
        store.update_shot(result.job_id, 3, ShotUpdate(included=False))
        release.set()
        complete = wait_batch(manager, result.job_id, started["batch_id"])
        assert complete["completed"] == 2
        assert len(selected_shots(store.load_selection_analysis(result.job_id), config)) == 1
    finally:
        release.set()
        manager.close()


def test_changed_layout_and_corrupt_clip_do_not_reuse_wrong_exports(saved_shorts, monkeypatch):
    config, store, result = saved_shorts
    calls = []

    def record(*args):
        calls.append(args[1].shot_id)
        fake_render(*args)

    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", record)
    manager = ShortsManager(config, store)
    try:
        settings = ShortsSettings(player_names="Player")
        batch = wait_batch(
            manager, result.job_id, manager.submit(result.job_id, settings)["batch_id"]
        )
        (
            manager.directory(result.job_id, batch["batch_id"]) / batch["clips"][0]["filename"]
        ).write_bytes(b"broken")
        again = wait_batch(
            manager, result.job_id, manager.submit(result.job_id, settings)["batch_id"]
        )
        assert again["status"] == "completed" and calls == [1, 3, 1]
        changed = manager.submit(
            result.job_id, settings.model_copy(update={"background": "#112233"})
        )
        assert changed["batch_id"] != batch["batch_id"]
        assert wait_batch(manager, result.job_id, changed["batch_id"])["status"] == "completed"
    finally:
        manager.close()


def test_abandoned_batch_is_resumable_after_process_exit(saved_shorts, monkeypatch):
    config, store, result = saved_shorts
    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", fake_render)
    manager = ShortsManager(config, store)
    try:
        batch = wait_batch(
            manager,
            result.job_id,
            manager.submit(result.job_id, ShortsSettings(player_names="Player"))["batch_id"],
        )
        directory = manager.directory(result.job_id, batch["batch_id"])
        batch.update(status="rendering")
        manager.save(directory, batch)
        assert manager.read(result.job_id, batch["batch_id"])["status"] == "interrupted"
        assert not JobLease.is_running(manager.root(result.job_id), ".shorts.lock")
    finally:
        manager.close()


def test_progress_read_cannot_overwrite_a_just_completed_batch(saved_shorts, monkeypatch):
    config, store, result = saved_shorts
    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", fake_render)
    manager = ShortsManager(config, store)
    try:
        batch = wait_batch(
            manager,
            result.job_id,
            manager.submit(result.job_id, ShortsSettings(player_names="Player"))["batch_id"],
        )
        manifest = manager.directory(result.job_id, batch["batch_id"]) / "manifest.json"
        original_read = Path.read_text
        reads = 0

        def finish_between_read_and_lock(path, *args, **kwargs):
            nonlocal reads
            if path == manifest:
                reads += 1
                if reads == 1:
                    return json.dumps({**batch, "status": "rendering"})
            return original_read(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", finish_between_read_and_lock)
        assert manager.read(result.job_id, batch["batch_id"])["status"] == "completed"
        assert json.loads(original_read(manifest))["status"] == "completed"
        assert reads == 2
    finally:
        manager.close()


def test_source_changes_and_unknown_name_overrides_are_rejected(saved_shorts):
    config, store, result = saved_shorts
    manager = ShortsManager(config, store)
    try:
        with pytest.raises(ValueError, match="included live shots"):
            manager.submit(
                result.job_id, ShortsSettings(player_names="Player", shot_names={2: "Excluded"})
            )
        Path(result.source_path).write_bytes(b"replaced source")
        with pytest.raises(ValueError, match="changed"):
            manager.submit(result.job_id, ShortsSettings(player_names="Player"))
    finally:
        manager.close()


def test_api_setup_export_and_download_keep_original_job_intact(saved_shorts, monkeypatch):
    config, store, result = saved_shorts
    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", fake_render)
    parent = store.get_meta(result.job_id)
    with TestClient(create_app(config)) as client:
        base = f"/api/jobs/{result.job_id}/shorts"
        setup = client.get(base).json()
        assert [s["shot_id"] for s in setup["shots"]] == [1, 3]
        assert set(setup["presets"]) == set(PRESETS)
        assert setup["defaults"]["presentation"] == "live_trajectory"
        assert (
            client.post(
                base, json={"player_names": "Player"}, headers={"Origin": "https://evil.example"}
            ).status_code
            == 403
        )
        response = client.post(base, json={"player_names": "Judd Trump"})
        assert response.status_code == 202
        batch = wait_batch(
            client.app.state.shorts_manager, result.job_id, response.json()["batch_id"]
        )
        batch_url = f"{base}/{batch['batch_id']}"
        assert client.get(batch_url).json()["status"] == "completed"
        assert client.get(batch_url + "/zip").status_code == 200
        clip_url = batch_url + "/clips/1"
        download = client.get(clip_url)
        assert download.content.startswith(b"rendered 1")
        assert download.headers["content-disposition"].startswith("attachment;")
        playback = client.get(clip_url + "?inline=true", headers={"Range": "bytes=0-7"})
        assert playback.status_code == 206
        assert playback.content == b"rendered"
        assert playback.headers["content-disposition"].startswith("inline;")
        assert playback.headers["accept-ranges"] == "bytes"
        assert client.get(batch_url + "/clips/2").status_code == 404
        assert client.get(base + "/not-a-batch").status_code == 404
        assert client.get(base).json()["batch"]["completed"] == 2
        assert store.get_meta(result.job_id) == parent


def test_live_trajectory_export_preserves_previous_batches_and_records_rendered_duration(
    saved_shorts, monkeypatch
):
    config, store, result = saved_shorts

    def render_with_measured_duration(result, shot, settings, output, config):
        fake_render(result, shot, settings, output, config)
        return 3.26 if settings.presentation == "trajectory" else 1.85

    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", render_with_measured_duration)
    manager = ShortsManager(config, store)
    try:
        latest = ShortsSettings(player_names="Player")
        old_ids = set()
        for mode, duration in (("replay_applause", 1.85), ("trajectory", 3.26)):
            settings = ShortsSettings(player_names="Player", presentation=mode)
            batch_id = manager.submit(result.job_id, settings)["batch_id"]
            old_ids.add(batch_id)
            previous = wait_batch(manager, result.job_id, batch_id)
            assert previous["status"] == "completed"
            assert previous["settings"]["presentation"] == mode
            assert previous["clips"][0]["duration"] == duration
        new_id = manager.submit(result.job_id, latest)["batch_id"]
        following = wait_batch(manager, result.job_id, new_id)

        assert len(old_ids) == 2 and new_id not in old_ids
        assert following["status"] == "completed"
        assert following["settings"]["presentation"] == "live_trajectory"
        assert following["clips"][0]["duration"] == 1.85
        assert manager.submit(result.job_id, latest)["batch_id"] == new_id
        result.shots[0].evidence["pot_confirmation"] = {"reason": "source_review", "points": 5}
        store.save_analysis(result)
        reviewed_id = manager.submit(result.job_id, latest)["batch_id"]
        assert reviewed_id != new_id
        assert wait_batch(manager, result.job_id, reviewed_id)["status"] == "completed"
        result.shots[0].pot_status = PotStatus.NO_POT
        store.save_analysis(result)
        corrected_id = manager.submit(result.job_id, latest)["batch_id"]
        assert corrected_id != reviewed_id
        assert wait_batch(manager, result.job_id, corrected_id)["status"] == "completed"
    finally:
        manager.close()


@pytest.mark.parametrize(
    ("audio", "presentation"),
    [(False, "replay_applause"), (True, "replay_applause"), (True, "replay"), (False, "single")],
)
def test_real_ffmpeg_short_and_preview_have_expected_geometry_duration_and_audio(
    saved_shorts, audio, presentation
):
    config, store, result = saved_shorts
    source = Path(result.source_path)
    command = [
        find_ffmpeg(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=640x360:rate=25:duration=4",
    ]
    if audio:
        command += ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4"]
    run_command(
        command
        + [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(source),
        ]
    )
    # Deliberately leave has_audio absent in saved metadata to cover old jobs.
    settings = ShortsSettings(
        player_names="Judd Trump", shot_names={3: "Mark Allen"}, presentation=presentation
    )
    output = source.parent / "test-short.mp4"
    shot = result.shots[0]
    render_short(result, shot, settings, output, config)
    raw = ffprobe_json(output)
    video = next(s for s in raw["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1920)
    expected = short_duration(result, shot, settings)
    assert abs(float(video["duration"]) - expected) < 0.12
    if presentation != "single":
        assert expected > 2 * shot.duration()
    else:
        assert expected == pytest.approx(0.7)
    assert any(s["codec_type"] == "audio" for s in raw["streams"]) == (
        audio or presentation == "replay_applause"
    )
    with Image.open(io.BytesIO(preview_png(result, settings, shot))) as image:
        assert image.size == (432, 768)
        upper_background = image.crop((0, 0, 432, 30))
        assert bool(upper_background.getbbox()) is (presentation != "single")
    assert not output.with_suffix(".png").exists()
    assert not output.with_suffix(".replay.png").exists()


@pytest.fixture
def moving_short(saved_shorts):
    config, _, result = saved_shorts
    source = Path(result.source_path)
    ffmpeg = find_ffmpeg()
    run_command(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=gray:s=640x360:r=25:d=4,geq=lum='35+N*1.5':cb=128:cr=128",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(source),
        ]
    )
    shot = ShotRecord(shot_id=1, clip_start=0.2, cue_strike=1.0, clip_end=2.3)
    return config, result, source, shot


@pytest.mark.parametrize("trajectory", ["undetected", "cropped", "visible"])
def test_frozen_trajectory_render_inserts_timed_overlay_only_on_live_pass(
    moving_short, monkeypatch, trajectory
):
    config, result, source, shot = moving_short
    ffmpeg = find_ffmpeg()
    detected = trajectory == "visible"
    settings = ShortsSettings(
        player_names="Player",
        video_zoom=2 if trajectory == "cropped" else 1,
        presentation="trajectory",
    )
    output = source.with_name("trajectory.mp4")
    detected_shots = []
    arrow_dirs = []

    def detect(_result, shot, *, live):
        assert not live
        detected_shots.append(shot.shot_id)
        if trajectory == "undetected":
            return None
        pocket = (0.92, 0.3) if trajectory == "cropped" else (0.8, 0.3)
        return SimpleNamespace(
            freeze_time=0.6,
            cue=((0.5, 0.5), (0.7, 0.4)),
            object_ball=((0.7, 0.4), pocket),
        )

    def write(_trajectory, directory, foreground, frame_count):
        arrow_dirs.append(directory)
        assert foreground == geometry((640, 360), settings)
        assert frame_count == 35
        for index in range(frame_count):
            frame = Image.new("RGBA", (1080, 1920))
            frame.paste((255, 0, 0, 255), (420, 900, 480, 960))
            frame.save(directory / f"arrow-{index:04d}.png", compress_level=1)
        return directory / "arrow-%04d.png"

    monkeypatch.setattr("snooker_ai.rendering.shorts_trajectory.detect_trajectory", detect)
    monkeypatch.setattr("snooker_ai.rendering.shorts_arrows.write_arrow_frames", write)
    preview_png(result, settings, shot)
    base_duration = short_duration(result, shot, settings)
    assert detected_shots == []

    actual = render_short(result, shot, settings, output, config)

    assert detected_shots == [1]
    assert len(arrow_dirs) == int(detected)
    assert all(not d.exists() for d in arrow_dirs)
    assert actual == pytest.approx(base_duration + (1.4 if detected else 0), abs=0.08)
    assert actual == float(ffprobe_json(output)["format"]["duration"])
    if not detected:
        return

    cap = cv2.VideoCapture(str(output))
    colors = []
    try:
        for second in (0.28, 0.6, 1.6, 2.0, 4.3):
            assert cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            success, frame = cap.read()
            assert success
            colors.append((frame[920, 450].astype(int), frame[1000, 540].astype(int)))
    finally:
        cap.release()
    assert [pixel[2] - pixel[1] > 180 for pixel, _ in colors] == [False, True, True, False, False]
    np.testing.assert_allclose(colors[1][1], colors[2][1], atol=1)
    assert colors[0][1][0] < colors[1][1][0] < colors[3][1][0]

    raw = subprocess.check_output(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(output),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "48000",
            "-f",
            "s16le",
            "-",
        ]
    )
    audio = np.frombuffer(raw, dtype="<i2").astype(float)
    assert np.std(audio[24000:72000]) < 25
    assert np.std(audio[96000:120000]) > 200


@pytest.mark.parametrize("case", ["visible", "undetected", "cropped"])
def test_new_shorts_start_with_colored_paths_dim_on_measured_strike_and_replay_clean(
    moving_short, monkeypatch, case
):
    config, result, source, shot = moving_short
    settings = ShortsSettings(player_names="Player", video_zoom=2 if case == "cropped" else 1)
    output = source.with_name("live.mp4")

    def detect(_result, _shot, *, live):
        assert live
        if case == "undetected":
            return None
        return Trajectory(
            freeze_time=0.6,
            cue=((0.2, 0.5), (0.45, 0.5), (0.45, 0.8)),
            object_ball=((0.47, 0.5), (0.85, 0.5)),
            contact_index=1,
            ball_radius=0.008,
            object_color="red",
            strike_time=1.2,  # Frame 25, five frames after the saved strike estimate.
        )

    monkeypatch.setattr("snooker_ai.rendering.shorts_trajectory.detect_trajectory", detect)
    actual = render_short(result, shot, settings, output, config)
    assert actual == pytest.approx(short_duration(result, shot, settings), abs=0.08)
    assert not list(output.parent.glob("shorts-arrows-*"))

    cap = cv2.VideoCapture(str(output))
    redness = []
    background = []
    try:
        for index in (0, 24, 25, 43, 52, 54, 90):
            assert cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            assert ok
            # Sample along the red shaft on the achromatic moving source.
            bgr = frame[959:961, 610:730].mean(axis=(0, 1))
            redness.append(bgr[2] - bgr[1])
            background.append(frame[1050, 740, 0])
    finally:
        cap.release()
    assert background[0] < background[1] < background[3]
    if case == "visible":
        assert min(redness[:2]) > 120
        np.testing.assert_allclose(redness[2:4], 0.2 * redness[0], atol=9)
        assert max(map(abs, redness[4:])) < 5
    else:
        assert max(map(abs, redness)) < 5
