import subprocess

import numpy as np
import pytest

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


@pytest.mark.parametrize("audio", [False, True])
def test_real_replay_preserves_live_action_then_dips_and_slows(tmp_path, audio):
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
    graph = ";".join(
        [
            f"[0:v:0]fps={FPS}[live]",
            f"[1:v:0]fps={FPS}[replay]",
            *replay_filters(timing, has_audio=audio),
        ]
    )
    run_command(
        [
            ffmpeg,
            "-v",
            "error",
            *timing.source_inputs(source),
            "-filter_complex",
            graph,
            "-map",
            "[v]",
        ]
        + (["-map", "[a]"] if audio else [])
        + [
            "-t",
            str(timing.duration),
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
    assert kinds == ({"video", "audio"} if audio else {"video"})
    assert float(streams[0]["duration"]) == pytest.approx(timing.duration, abs=1.1 / FPS)
    raw = subprocess.check_output(
        [ffmpeg, "-v", "error", "-i", str(output), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]
    )
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, WIDTH * HEIGHT * 3 // 2)
    light = frames[:, WIDTH * (HEIGHT // 2) + WIDTH // 2].astype(float)
    replay_at = timing.live_duration + timing.transition_duration
    assert light[0] == pytest.approx(72.5, abs=2)
    assert light[round((timing.live_duration - 0.12) * FPS)] > 155
    assert light[round((replay_at - 0.05) * FPS)] <= 18
    assert light[round((replay_at + 0.16) * FPS)] == pytest.approx(90, abs=4)
    assert light[round(1.2 * FPS)] - light[round(0.2 * FPS)] == pytest.approx(37.5, abs=2)
    assert light[round((replay_at + 1.2) * FPS)] - light[
        round((replay_at + 0.2) * FPS)
    ] == pytest.approx(30, abs=2)

    if audio:
        raw = subprocess.check_output(
            [ffmpeg, "-v", "error", "-i", str(output), "-vn", "-f", "s16le", "-"]
        )
        samples = np.frombuffer(raw, dtype="<i2").astype(float)
        transition = samples[round(2.58 * SAMPLE_RATE) : round(2.72 * SAMPLE_RATE)]
        assert np.sqrt(np.mean(transition**2)) < 20
        for start in (0.4, replay_at + 0.3):
            tone = samples[round(start * SAMPLE_RATE) : round((start + 0.5) * SAMPLE_RATE)]
            frequency = np.argmax(np.abs(np.fft.rfft(tone))) * SAMPLE_RATE / len(tone)
            assert frequency == pytest.approx(440, abs=2)
