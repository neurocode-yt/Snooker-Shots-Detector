"""Timing and streaming filter graph for a live stroke with a slow-motion replay."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from snooker_ai.types import ShotRecord

REPLAY_SPEED = 0.8
REPLAY_LEAD_IN = 0.9
REPLAY_TRANSITION = 0.28
APPLAUSE_VOLUME = 0.30


def _seconds(value: float) -> str:
    return f"{value:.9f}"


@dataclass(frozen=True)
class ReplayTiming:
    live_start: float
    live_duration: float
    replay_start: float
    replay_source_duration: float
    transition_duration: float
    fps: float

    @property
    def replay_duration(self) -> float:
        return self.replay_source_duration / REPLAY_SPEED

    @property
    def duration(self) -> float:
        return self.live_duration + self.transition_duration + self.replay_duration

    def source_inputs(self, source: str | Path) -> list[str]:
        """Seek and bound two separate streams at input, before decoding or filtering."""
        return [
            "-ss",
            _seconds(self.live_start),
            "-t",
            _seconds(self.live_duration),
            "-i",
            str(source),
            "-ss",
            _seconds(self.replay_start),
            "-t",
            _seconds(self.replay_source_duration),
            "-i",
            str(source),
        ]


def replay_timing(shot: ShotRecord, fps: float) -> ReplayTiming:
    """Retain the reviewed live trim and omit lengthy cueing from the replay."""
    start, end, strike = shot.clip_start, shot.clip_end, shot.cue_strike
    if not all(isfinite(value) for value in (start, end, fps)) or not (
        0 <= start < end and fps > 0
    ):
        raise ValueError("Replay requires a valid Shorts clip interval and frame rate")
    # Older manually supplied clips can lack a strike inside their saved trim.
    replay_start = max(start, strike - REPLAY_LEAD_IN) if start <= strike < end else start
    transition_frames = max(1, round(REPLAY_TRANSITION * fps))
    return ReplayTiming(
        start, end - start, replay_start, end - replay_start, transition_frames / fps, fps
    )


def _source_audio(timing: ReplayTiming) -> list[str]:
    live_duration = _seconds(timing.live_duration)
    replay_source = _seconds(timing.replay_source_duration)
    replay_duration = _seconds(timing.replay_duration)
    padded_duration = _seconds(timing.live_duration + timing.transition_duration)
    return [
        f"[0:a:0]atrim=duration={live_duration},asetpts=PTS-STARTPTS,"
        f"apad=whole_dur={padded_duration},atrim=duration={padded_duration}[live_audio]",
        f"[1:a:0]atrim=duration={replay_source},asetpts=PTS-STARTPTS,atempo={REPLAY_SPEED},"
        f"apad=whole_dur={replay_duration},atrim=duration={replay_duration}[replay_audio]",
    ]


def _dissolve_filters(timing: ReplayTiming, *, has_audio: bool, applause_input: int) -> list[str]:
    live_duration = _seconds(timing.live_duration)
    transition = _seconds(timing.transition_duration)
    playback = _seconds(timing.replay_source_duration)
    fps = timing.fps

    # The two holds overlap each other. Neither the original action nor the
    # action at the beginning of the replay is absorbed into the dissolve.
    filters = [
        f"[live]trim=duration={live_duration},setpts=PTS-STARTPTS,fps={fps}:eof_action=pass,"
        f"tpad=stop_mode=clone:stop_duration={_seconds(timing.transition_duration + 0.1)}[live_hold]",
        f"[replay]trim=duration={playback},setpts=(PTS-STARTPTS)/{REPLAY_SPEED},"
        f"fps={fps}:eof_action=pass,tpad=start_mode=clone:start_duration={transition}[replay_hold]",
        f"[live_hold][replay_hold]xfade=transition=fade:duration={transition}:offset={live_duration},"
        "format=yuv420p[v]",
    ]

    applause_duration = timing.transition_duration + timing.replay_duration
    fade_seconds = min(0.2, 0.25 * applause_duration)
    delay_ms = round(1000 * timing.live_duration)
    applause_label = "applause" if has_audio else "a"
    filters.append(
        f"[{applause_input}:a:0]atrim=duration={_seconds(applause_duration)},asetpts=PTS-STARTPTS,"
        f"volume={APPLAUSE_VOLUME},afade=t=out:st={_seconds(applause_duration - fade_seconds)}:"
        f"d={_seconds(fade_seconds)},adelay={delay_ms}:all=1[{applause_label}]"
    )
    if has_audio:
        filters.extend(_source_audio(timing))
        filters.extend(
            [
                "[live_audio][replay_audio]concat=n=2:v=0:a=1[original]",
                "[original][applause]amix=inputs=2:duration=longest:normalize=0:dropout_transition=0,"
                "alimiter=limit=0.95:level=0:latency=1[a]",
            ]
        )
    return filters


def replay_filters(
    timing: ReplayTiming, *, has_audio: bool, applause_input: int | None = None
) -> list[str]:
    """Join layouts [live] and [replay] to [v] and optional [a]."""
    if applause_input is not None:
        return _dissolve_filters(timing, has_audio=has_audio, applause_input=applause_input)

    live_duration = _seconds(timing.live_duration)
    transition_duration = _seconds(timing.transition_duration)
    replay_source = _seconds(timing.replay_source_duration)
    fps = timing.fps

    # Fade a copy of the last live frame, so the saved live action stays at
    # full brightness and the next section begins with an untouched setup.
    filters = [
        f"[live]trim=duration={live_duration},setpts=PTS-STARTPTS,"
        f"tpad=stop_mode=clone:stop_duration={transition_duration},"
        f"fade=t=out:st={live_duration}:d={_seconds(timing.transition_duration * 0.6)}[live_tail]",
        f"[replay]trim=duration={replay_source},setpts=(PTS-STARTPTS)/{REPLAY_SPEED},"
        f"fps={fps}:eof_action=pass[slow_replay]",
    ]
    if not has_audio:
        return filters + ["[live_tail][slow_replay]concat=n=2:v=1:a=0[v]"]

    return (
        filters
        + _source_audio(timing)
        + ["[live_tail][live_audio][slow_replay][replay_audio]concat=n=2:v=1:a=1[v][a]"]
    )
