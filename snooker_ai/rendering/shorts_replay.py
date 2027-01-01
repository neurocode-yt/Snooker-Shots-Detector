"""Timing and streaming filter graph for a live stroke with a slow-motion replay."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from pathlib import Path

from snooker_ai.types import ShotRecord

REPLAY_SPEED = 0.8
REPLAY_LEAD_IN = 0.9
REPLAY_TRANSITION = 0.28
TRAJECTORY_HOLD = 1.4
TRAJECTORY_CLOSE = 0.32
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
    freeze_frame: int | None = None
    strike_frame: int | None = None

    @property
    def live_frames(self) -> int:
        # xfade converts the offset to the nearest whole timestamp tick.
        return floor(self.live_duration * self.fps + 0.5 + 1e-9)

    @property
    def close_frames(self) -> int:
        if self.strike_frame is None:
            return 0
        return min(
            max(2, round(TRAJECTORY_CLOSE * self.fps)), self.live_frames - self.strike_frame - 1
        )

    @property
    def hold_frames(self) -> int:
        return max(1, round(TRAJECTORY_HOLD * self.fps)) if self.freeze_frame is not None else 0

    @property
    def hold_duration(self) -> float:
        return self.hold_frames / self.fps

    @property
    def live_presentation_duration(self) -> float:
        return self.live_duration + self.hold_duration

    @property
    def replay_duration(self) -> float:
        return self.replay_source_duration / REPLAY_SPEED

    @property
    def duration(self) -> float:
        return self.live_presentation_duration + self.transition_duration + self.replay_duration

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


def replay_timing(
    shot: ShotRecord,
    fps: float,
    *,
    freeze_time: float | None = None,
    strike_time: float | None = None,
) -> ReplayTiming:
    """Retain the reviewed live trim and omit lengthy cueing from the replay."""
    start, end, strike = shot.clip_start, shot.clip_end, shot.cue_strike
    if not all(isfinite(value) for value in (start, end, fps)) or not (
        0 <= start < end and fps > 0
    ):
        raise ValueError("Replay requires a valid Shorts clip interval and frame rate")
    # Older manually supplied clips can lack a strike inside their saved trim.
    replay_start = max(start, strike - REPLAY_LEAD_IN) if start <= strike < end else start
    transition_frames = max(1, round(REPLAY_TRANSITION * fps))
    freeze_frame = None
    if freeze_time is not None and start <= freeze_time < min(strike, end - 1 / fps):
        freeze_frame = floor((freeze_time - start) * fps + 1e-9)
    strike_frame = None
    if freeze_frame is None and strike_time is not None and start < strike_time < end:
        frame = ceil((strike_time - start) * fps - 1e-9)
        if 0 < frame < floor((end - start) * fps + 0.5 + 1e-9) - 2:
            strike_frame = frame
    return ReplayTiming(
        start,
        end - start,
        replay_start,
        end - replay_start,
        transition_frames / fps,
        fps,
        freeze_frame,
        strike_frame,
    )


def _source_audio(timing: ReplayTiming) -> list[str]:
    live_duration = _seconds(timing.live_duration)
    replay_source = _seconds(timing.replay_source_duration)
    replay_duration = _seconds(timing.replay_duration)
    padded_duration = _seconds(timing.live_presentation_duration + timing.transition_duration)
    filters = [f"[0:a:0]atrim=duration={live_duration},asetpts=PTS-STARTPTS[source_audio]"]
    audio_input = "source_audio"
    if timing.freeze_frame == 0:
        delay_ms = round(1000 * timing.hold_duration)
        filters.append(f"[source_audio]adelay={delay_ms}:all=1[held_audio]")
        audio_input = "held_audio"
    elif timing.freeze_frame is not None:
        freeze = timing.freeze_frame / timing.fps
        before = _seconds(freeze)
        resume = _seconds(freeze + timing.hold_duration)
        filters.extend(
            [
                "[source_audio]asplit=2[audio_before][audio_after]",
                f"[audio_before]atrim=end={before},apad=whole_dur={resume}[audio_past_hold]",
                f"[audio_after]atrim=start={before},asetpts=PTS-STARTPTS[audio_resumed]",
                "[audio_past_hold][audio_resumed]concat=n=2:v=0:a=1[held_audio]",
            ]
        )
        audio_input = "held_audio"
    return filters + [
        f"[{audio_input}]apad=whole_dur={padded_duration},atrim=duration={padded_duration}[live_audio]",
        f"[1:a:0]atrim=duration={replay_source},asetpts=PTS-STARTPTS,atempo={REPLAY_SPEED},"
        f"apad=whole_dur={replay_duration},atrim=duration={replay_duration}[replay_audio]",
    ]


def _freeze_overlay(timing: ReplayTiming, arrow_input: int) -> list[str]:
    first = timing.freeze_frame
    assert first is not None
    frames = timing.hold_frames
    fps = timing.fps
    # Delay the frame after the freeze, then CFR fills the timestamp gap with
    # copies of that one frame. Source pixels resume at their original speed.
    return [
        f"[live]setpts='PTS-STARTPTS+if(gt(N,{first}),round({frames}/({fps}*TB)),0)',"
        f"fps={fps}:eof_action=pass[held_video]",
        f"[{arrow_input}:v:0]setpts='PTS-STARTPTS+round({first}/({fps}*TB))'[trajectory]",
        f"[held_video][trajectory]overlay=eof_action=pass:repeatlast=0:"
        f"enable='gte(n,{first})*lt(n,{first + frames})',format=yuv420p[trajectory_live]",
    ]


def _live_trajectory_overlay(timing: ReplayTiming, arrow_input: int) -> list[str]:
    start_close = timing.live_frames - timing.close_frames
    # The PNG sequence holds only the first two states. After those, the
    # closing frames run consecutively and finish with a transparent frame.
    position = f"if(eq(N,0),0,if(eq(N,1),{timing.strike_frame},N-2+{start_close}))"
    return [
        f"[{arrow_input}:v:0]setpts='round({position}/({timing.fps}*TB))'[live_arrows]",
        f"[live_joined][live_arrows]overlay=eof_action=pass:enable='lt(n,{timing.live_frames})',"
        "format=yuv420p[v]",
    ]


def _dissolve_filters(
    timing: ReplayTiming, *, has_audio: bool, applause_input: int, arrow_input: int | None
) -> list[str]:
    live_duration = _seconds(timing.live_presentation_duration)
    transition = _seconds(timing.transition_duration)
    playback = _seconds(timing.replay_source_duration)
    fps = timing.fps

    # The two holds overlap each other. Neither the original action nor the
    # action at the beginning of the replay is absorbed into the dissolve.
    filters = []
    live_input = "live"
    if arrow_input is not None and timing.freeze_frame is not None:
        filters.extend(_freeze_overlay(timing, arrow_input))
        live_input = "trajectory_live"
    overlays = (
        _live_trajectory_overlay(timing, arrow_input)
        if arrow_input is not None and timing.close_frames
        else []
    )
    video_output = "live_joined" if overlays else "v"
    filters += [
        f"[{live_input}]trim=duration={live_duration},setpts=PTS-STARTPTS,fps={fps}:eof_action=pass,"
        f"tpad=stop_mode=clone:stop_duration={_seconds(timing.transition_duration + 0.1)}[live_hold]",
        f"[replay]trim=duration={playback},setpts=(PTS-STARTPTS)/{REPLAY_SPEED},"
        f"fps={fps}:eof_action=pass,tpad=start_mode=clone:start_duration={transition}[replay_hold]",
        f"[live_hold][replay_hold]xfade=transition=fade:duration={transition}:offset={live_duration},"
        f"format=yuv420p[{video_output}]",
        *overlays,
    ]

    applause_duration = timing.transition_duration + timing.replay_duration
    fade_seconds = min(0.2, 0.25 * applause_duration)
    delay_ms = round(1000 * timing.live_presentation_duration)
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
    timing: ReplayTiming,
    *,
    has_audio: bool,
    applause_input: int | None = None,
    arrow_input: int | None = None,
) -> list[str]:
    """Join layouts [live] and [replay] to [v] and optional [a]."""
    if applause_input is not None:
        return _dissolve_filters(
            timing, has_audio=has_audio, applause_input=applause_input, arrow_input=arrow_input
        )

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
