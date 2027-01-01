import subprocess

import numpy as np
import pytest
from PIL import Image

from snooker_ai.rendering.shorts_replay import replay_filters, replay_timing
from snooker_ai.types import ShotRecord
from snooker_ai.utils.ffmpeg import ffprobe_json, find_ffmpeg, run_command

FPS = 25
WIDTH, HEIGHT = 160, 96
SAMPLE_RATE = 48000


def test_replay_plan_preserves_live_bounds_and_limits_lead_in():
    shot = ShotRecord(shot_id=1, clip_start=8, cue_strike=11, clip_end=15)

    timing = replay_timing(shot, FPS)

    assert timing.live_start == 8
    assert timing.live_duration == 7
    assert timing.replay_start == pytest.approx(10.1)
    assert timing.replay_source_duration == pytest.approx(4.9)
    assert timing.replay_duration == pytest.approx(6.125)
    assert timing.duration == pytest.approx(13.405)
    assert timing.source_inputs("saved-source.mp4")[4:6] == ["-i", "saved-source.mp4"]
    assert timing.source_inputs("saved-source.mp4")[10:12] == ["-i", "saved-source.mp4"]


def test_trajectory_hold_snaps_to_frame_inside_live_setup():
    shot = ShotRecord(shot_id=1, clip_start=8, cue_strike=11, clip_end=15)
    original = replay_timing(shot, FPS)
    held = replay_timing(shot, FPS, freeze_time=10.059)

    assert held.freeze_frame == 51
    assert held.hold_frames == 35
    assert held.hold_duration == pytest.approx(1.4)
    assert held.live_presentation_duration == pytest.approx(original.live_duration + 1.4)
    assert held.replay_duration == original.replay_duration
    assert held.source_inputs("saved-source.mp4") == original.source_inputs("saved-source.mp4")
    assert replay_timing(shot, FPS, freeze_time=11).freeze_frame is None
    assert replay_timing(shot, FPS, freeze_time=7.99).freeze_frame is None


def test_live_trajectory_does_not_extend_the_shot_and_needs_room_to_close():
    shot = ShotRecord(shot_id=1, clip_start=8, cue_strike=11, clip_end=15)
    original = replay_timing(shot, FPS)
    live = replay_timing(shot, FPS, strike_time=11.001)

    assert live.strike_frame == 76
    assert live.close_frames == 8
    assert live.freeze_frame is None
    assert live.live_frames == 175
    assert live.duration == original.duration
    assert live.source_inputs("saved-source.mp4") == original.source_inputs("saved-source.mp4")
    assert replay_timing(shot, FPS, strike_time=14.94).close_frames == 0
    assert replay_timing(shot, FPS, strike_time=8).close_frames == 0


@pytest.mark.parametrize("frame_rate", ["25", "30000/1001"])
def test_live_trajectory_holds_sparse_overlay_frames_and_clears_before_dissolve(
    tmp_path, frame_rate
):
    ffmpeg = find_ffmpeg()
    fps = 25 if frame_rate == "25" else 30000 / 1001
    source = tmp_path / "ramps.mp4"
    run_command(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=gray:s={WIDTH}x{HEIGHT}:r={frame_rate}:d=3,geq=lum='35+N*1.5':cb=128:cr=128",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate={SAMPLE_RATE}:duration=3",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(source),
        ]
    )
    applause = tmp_path / "applause.wav"
    run_command(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=880:sample_rate={SAMPLE_RATE}:duration=3",
            str(applause),
        ]
    )
    shot = ShotRecord(shot_id=1, clip_start=0.16, cue_strike=0.987, clip_end=2.24)
    timing = replay_timing(shot, fps, strike_time=0.987)
    pattern = tmp_path / "arrows-%04d.png"
    kinds = [(255, 0, 0, 255), (0, 255, 0, 255)]
    kinds += [(0, 0, 255, 255)] * (timing.close_frames - 1) + [(0, 0, 0, 0)]
    for index, color in enumerate(kinds):
        arrow = Image.new("RGBA", (WIDTH, HEIGHT))
        arrow.paste(color, (0, 0, 40, 40))
        arrow.save(str(pattern) % index)

    graph = ";".join(
        [
            f"[0:v:0]fps={fps}[live]",
            f"[1:v:0]fps={fps}[replay]",
            *replay_filters(timing, has_audio=True, applause_input=2, arrow_input=3),
        ]
    )
    output = tmp_path / "short.mp4"
    run_command(
        [
            ffmpeg,
            "-v",
            "error",
            *timing.source_inputs(source),
            "-i",
            str(applause),
            "-framerate",
            str(fps),
            "-i",
            str(pattern),
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(output),
        ]
    )
    raw_video = subprocess.check_output(
        [ffmpeg, "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    )
    frames = np.frombuffer(raw_video, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3).astype(int)
    marker = frames[:, 20, 20]
    start_close = timing.live_frames - timing.close_frames
    assert np.all(marker[: timing.strike_frame, 0] > 245)
    assert np.all(marker[timing.strike_frame : start_close, 1] > 245)
    assert np.all(marker[start_close : timing.live_frames - 1, 2] > 245)
    assert np.all(np.ptp(marker[timing.live_frames - 1 :], axis=1) < 4)
    # The background and soundtrack advance during both held overlay states.
    levels = frames[:, 50, 100, 0]
    assert levels[timing.strike_frame - 2] > levels[2] + 12
    assert levels[start_close - 2] > levels[timing.strike_frame + 2] + 12
    assert float(ffprobe_json(output)["format"]["duration"]) == pytest.approx(
        timing.duration, abs=2 / fps
    )
    raw_audio = subprocess.check_output(
        [ffmpeg, "-v", "error", "-i", str(output), "-vn", "-f", "s16le", "-"]
    )
    audio = np.frombuffer(raw_audio, dtype="<i2").astype(float)
    assert _tone_level(audio, 0.2, 0.4, 440) > 1200
    assert _tone_level(audio, 0.75, 0.95, 440) > 1200
    assert _tone_level(audio, 1.6, 1.8, 440) > 1200
    assert _tone_level(audio, 1.6, 1.8, 880) < 25
    assert _tone_level(audio, 2.14, 2.24, 880) > 350


@pytest.mark.parametrize("audio", [False, True], ids=["silent", "soundtrack"])
@pytest.mark.parametrize("applause", [False, True], ids=["dip", "dissolve"])
def test_real_replay_preserves_live_action_and_slows_the_replay(tmp_path, audio, applause):
    ffmpeg = find_ffmpeg()
    source = tmp_path / "ramp.mp4"
    output = tmp_path / "short.mp4"
    run_command(
        [
            ffmpeg,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=gray:s={WIDTH}x{HEIGHT}:r={FPS}:d=4,geq=lum='35+N*1.5':cb=128:cr=128",
        ]
        + (
            ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate={SAMPLE_RATE}:duration=4"]
            if audio
            else []
        )
        + ["-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(source)]
    )
    shot = ShotRecord(shot_id=1, clip_start=1, cue_strike=2.3, clip_end=3.5)
    timing = replay_timing(shot, FPS)
    inputs = timing.source_inputs(source)
    if applause:
        clap_track = tmp_path / "mix-marker.wav"
        run_command(
            [
                ffmpeg,
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=880:sample_rate={SAMPLE_RATE}:duration=0.2",
                str(clap_track),
            ]
        )
        inputs += ["-stream_loop", "-1", "-i", str(clap_track)]
    graph = ";".join(
        [
            f"[0:v:0]fps={FPS}[live]",
            f"[1:v:0]fps={FPS}[replay]",
            *replay_filters(timing, has_audio=audio, applause_input=2 if applause else None),
        ]
    )
    run_command(
        [
            ffmpeg,
            "-v",
            "error",
            *inputs,
            "-filter_complex",
            graph,
            "-map",
            "[v]",
        ]
        + (["-map", "[a]"] if audio or applause else [])
        + [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(output),
        ]
    )

    streams = ffprobe_json(output)["streams"]
    kinds = {stream["codec_type"] for stream in streams}
    assert kinds == ({"video", "audio"} if audio or applause else {"video"})
    assert float(streams[0]["duration"]) == pytest.approx(timing.duration, abs=1.1 / FPS)
    raw = subprocess.check_output(
        [ffmpeg, "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, WIDTH * HEIGHT * 3 // 2)
    light = frames[:, WIDTH * (HEIGHT // 2) + WIDTH // 2].astype(float)
    replay_at = timing.live_duration + timing.transition_duration
    assert light[0] == pytest.approx(72.5, abs=2)
    assert light[round((timing.live_duration - 0.12) * FPS)] > 155
    if applause:
        midpoint = light[round((timing.live_duration + timing.transition_duration / 2) * FPS)]
        assert 111 < midpoint < 144
        transition_frames = light[round(timing.live_duration * FPS) : round(replay_at * FPS)]
        assert min(transition_frames) >= 87
    else:
        assert light[round((replay_at - 0.05) * FPS)] <= 18
    assert light[round((replay_at + 0.16) * FPS)] == pytest.approx(90, abs=4)
    assert light[round(1.2 * FPS)] - light[round(0.2 * FPS)] == pytest.approx(37.5, abs=2)
    assert light[round((replay_at + 1.2) * FPS)] - light[
        round((replay_at + 0.2) * FPS)
    ] == pytest.approx(30, abs=2)

    if audio or applause:
        raw = subprocess.check_output(
            [ffmpeg, "-v", "error", "-i", str(output), "-vn", "-f", "s16le", "-"]
        )
        samples = np.frombuffer(raw, dtype="<i2").astype(float)
        start_transition = timing.live_duration
        live_tone = _tone_level(samples, 0.4, 0.6, 440)
        replay_tone = _tone_level(samples, 3.6, 3.8, 440)
        if audio:
            assert min(live_tone, replay_tone) > 1200
        else:
            assert max(live_tone, replay_tone) < 25
        assert _tone_level(samples, 2.3, 2.45, 880) < 25
        if applause:
            assert _tone_level(samples, start_transition + 0.01, start_transition + 0.06, 880) > 300
            assert _tone_level(samples, 3.6, 3.8, 880) > 350
            assert _tone_level(samples, 4.9, 5.1, 880) > 350
            assert _tone_level(samples, 5.36, 5.40, 880) < 180
        else:
            transition = samples[round(2.58 * SAMPLE_RATE) : round(2.72 * SAMPLE_RATE)]
            assert np.sqrt(np.mean(transition**2)) < 20


def _tone_level(samples, start, stop, frequency):
    trimmed = samples[round(start * SAMPLE_RATE) : round(stop * SAMPLE_RATE)]
    spectrum = np.abs(np.fft.rfft(trimmed)) / len(trimmed)
    return spectrum[round(frequency * len(trimmed) / SAMPLE_RATE)]
