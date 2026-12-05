"""Timing and streaming filter graph for a live stroke with a slow-motion replay."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from snooker_ai.types import ShotRecord

REPLAY_SPEED = 0.8
REPLAY_LEAD_IN = 0.9
REPLAY_TRANSITION = 0.28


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


def replay_filters(timing: ReplayTiming, *, has_audio: bool) -> list[str]:
    """Join zero-based source layouts [live] and [replay] to [v] and optional [a]."""
    live_duration = _seconds(timing.live_duration)
    transition_duration = _seconds(timing.transition_duration)
    replay_source = _seconds(timing.replay_source_duration)
    replay_duration = _seconds(timing.replay_duration)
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

    padded_duration = _seconds(timing.live_duration + timing.transition_duration)
    return filters + [
        f"[0:a:0]atrim=duration={live_duration},asetpts=PTS-STARTPTS,"
        f"apad=whole_dur={padded_duration},atrim=duration={padded_duration}[live_audio]",
        f"[1:a:0]atrim=duration={replay_source},asetpts=PTS-STARTPTS,atempo={REPLAY_SPEED},"
        f"apad=whole_dur={replay_duration},atrim=duration={replay_duration}[replay_audio]",
        "[live_tail][live_audio][slow_replay][replay_audio]concat=n=2:v=1:a=1[v][a]",
    ]
