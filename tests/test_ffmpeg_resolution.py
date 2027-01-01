"""Executable discovery skips stale FFmpeg shims earlier on PATH."""

import subprocess
import sys

import pytest

import snooker_ai.utils.ffmpeg as ffmpeg
from snooker_ai.utils.work_control import WorkControl, current_control


def test_media_discovery_suppresses_console_windows(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(kwargs["creationflags"])
        return subprocess.CompletedProcess(args, 0, stdout="test_encoder")

    monkeypatch.setattr(subprocess, "run", run)
    assert ffmpeg._supports_hide_banner.__wrapped__("test-ffprobe")
    assert ffmpeg.supports_encoder.__wrapped__("test_encoder", "test-ffmpeg")
    assert calls == [getattr(subprocess, "CREATE_NO_WINDOW", 0)] * 2


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console allocation")
@pytest.mark.parametrize("pausable", [False, True])
def test_media_child_has_no_console(tmp_path, pausable):
    token = current_control.set(WorkControl(tmp_path) if pausable else None)
    try:
        result = ffmpeg.run_command(
            [sys.executable, "-c", "import ctypes; print(ctypes.windll.kernel32.GetConsoleWindow())"]
        )
        assert result.stdout.strip() == "0"
    finally:
        current_control.reset(token)


@pytest.mark.parametrize(
    ("tool", "resolver"),
    [("ffmpeg", ffmpeg.find_ffmpeg), ("ffprobe", ffmpeg.find_ffprobe)],
)
def test_resolver_skips_incompatible_path_binary(tool, resolver, tmp_path, monkeypatch):
    stale = tmp_path / f"old-{tool}.exe"
    compatible = tmp_path / f"new-{tool}.exe"
    stale.touch()
    compatible.touch()

    monkeypatch.setattr(ffmpeg.shutil, "which", lambda name: str(stale) if name == tool else None)
    monkeypatch.setattr(
        ffmpeg.os.path,
        "expandvars",
        lambda value: str(compatible) if "WinGet\\Links" in value else str(tmp_path / "missing"),
    )
    monkeypatch.setattr(ffmpeg.os.path, "isdir", lambda _path: False)
    monkeypatch.setattr(
        ffmpeg,
        "_supports_hide_banner",
        lambda binary: binary == str(compatible),
    )

    assert resolver() == str(compatible)


@pytest.mark.parametrize(
    ("variable", "resolver"),
    [("SNOOKER_FFMPEG", ffmpeg.find_ffmpeg), ("SNOOKER_FFPROBE", ffmpeg.find_ffprobe)],
)
def test_resolver_uses_packaged_android_executable(variable, resolver, tmp_path, monkeypatch):
    binary = tmp_path / "libmedia.so"
    binary.touch()
    monkeypatch.setenv(variable, str(binary))
    monkeypatch.setattr(ffmpeg.shutil, "which", lambda _: pytest.fail("Bundled runtime must take precedence"))
    assert resolver() == str(binary)
