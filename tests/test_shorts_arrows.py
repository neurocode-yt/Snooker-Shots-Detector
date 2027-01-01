"""Verify frame timing and geometry of the transparent Shorts arrow overlay."""

from pathlib import Path

import pytest
from PIL import Image

from snooker_ai.rendering.shorts_arrows import write_arrow_frames
from snooker_ai.rendering.shorts_trajectory import Trajectory
from snooker_ai.utils.work_control import WorkControl, WorkPaused, current_control


def _read(pattern: Path, index: int) -> Image.Image:
    with Image.open(str(pattern) % index) as frame:
        return frame.copy()


def _assert_color(frame: Image.Image, at: tuple[int, int], expected: tuple[int, ...]) -> None:
    actual = frame.getpixel(at)
    assert max(abs(channel - reference) for channel, reference in zip(actual, expected)) <= 8


def test_arrow_freeze_traces_to_contact_branches_holds_and_fades(tmp_path):
    trajectory = Trajectory(
        freeze_time=1.2,
        cue=((0.1, 0.4), (0.5, 0.4), (0.72, 0.1)),
        contact_index=1,
        object_ball=((0.53, 0.4), (0.76, 0.4), (0.95, 0.7)),
        ball_radius=0.012,
    )
    pattern = write_arrow_frames(trajectory, tmp_path, (1000, 600, 40, 300), 21)
    assert pattern == tmp_path / "arrow-%04d.png"
    assert len(list(tmp_path.glob("arrow-*.png"))) == 21

    first = _read(pattern, 0)
    incoming = _read(pattern, 3)
    full = _read(pattern, 12)
    hold = _read(pattern, 16)
    fade = _read(pattern, 18)
    last = _read(pattern, 20)
    assert first.mode == "RGBA" and first.size == (1080, 1920)
    assert first.getchannel("A").getbbox() is None
    assert last.getchannel("A").getbbox() is None
    _assert_color(incoming, (260, 540), (244, 252, 255, 255))
    assert incoming.getpixel((700, 540))[3] == 0
    _assert_color(full, (700, 540), (255, 215, 83, 255))
    _assert_color(full, (650, 450), (244, 252, 255, 255))
    assert full.getpixel((140, 540))[3] == 0  # White on the frozen source frame.
    assert full.getpixel((570, 540))[3] == 0  # Object ball's frozen position.
    assert hold.tobytes() == full.tobytes()
    assert 0 < fade.getpixel((700, 540))[3] < full.getpixel((700, 540))[3]


def test_arrow_uses_zoomed_foreground_and_clips_to_video_edge(tmp_path):
    trajectory = Trajectory(
        freeze_time=1.2,
        cue=((0.1, 0.35), (0.65, 0.35), (0.85, 0.0)),
        contact_index=1,
        object_ball=((0.67, 0.35), (0.88, 1.0)),
        ball_radius=0.01,
    )
    pattern = write_arrow_frames(trajectory, tmp_path, (1600, 700, -260, 300), 1)
    frame = _read(pattern, 0)
    left, top, right, bottom = frame.getchannel("A").getbbox()
    assert left == 0
    assert right <= 1080
    assert 300 <= top < bottom <= 1000
    _assert_color(frame, (200, 545), (244, 252, 255, 255))


def test_short_routes_keep_ball_origins_clear_and_notice_pauses(tmp_path):
    trajectory = Trajectory(
        freeze_time=1.2,
        cue=((0.1, 0.4), (0.119, 0.4)),
        contact_index=1,
        object_ball=((0.137, 0.4), (0.156, 0.4)),
        ball_radius=0.009,
    )
    foreground = (1000, 600, 40, 300)
    pattern = write_arrow_frames(trajectory, tmp_path, foreground, 1)
    frame = _read(pattern, 0)
    assert frame.getpixel((140, 540))[3] == 0
    assert frame.getpixel((177, 540))[3] == 0
    white_pixels = frame.crop((154, 536, 160, 545)).getdata()
    gold_pixels = frame.crop((191, 536, 197, 545)).getdata()
    assert any(red > 220 and blue > 220 and alpha > 200 for red, _, blue, alpha in white_pixels)
    assert any(red > 220 and blue < 120 and alpha > 200 for red, _, blue, alpha in gold_pixels)

    control = WorkControl(tmp_path)
    control.request()
    token = current_control.set(control)
    try:
        with pytest.raises(WorkPaused):
            write_arrow_frames(trajectory, tmp_path / "paused", foreground, 21)
    finally:
        current_control.reset(token)
    assert not list((tmp_path / "paused").glob("*.png"))
