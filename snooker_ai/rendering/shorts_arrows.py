"""Draw source-aligned cue-ball and object-ball arrows for the Shorts freeze."""

from __future__ import annotations

import os
from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, dist, floor, isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

from snooker_ai.utils.work_control import check_pause

if TYPE_CHECKING:
    from snooker_ai.rendering.shorts_trajectory import Trajectory

_CANVAS = (1080, 1920)
_SUPERSAMPLE = 3
_CUE = (244, 252, 255, 255)
_OBJECT_BALL = (255, 215, 83, 255)
_KEYLINE = (13, 24, 30, 224)
_CONTACT = 0.22
_FULL_TRACE = 0.55
_HOLD_END = 0.82

Point = tuple[float, float]
Color = tuple[int, int, int, int]
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class _Path:
    points: tuple[Point, ...]
    offsets: tuple[float, ...]

    @classmethod
    def from_points(cls, points: tuple[Point, ...]) -> _Path:
        if not points:
            return cls((), (0.0,))
        distinct = [points[0]]
        offsets = [0.0]
        for point in points[1:]:
            length = dist(distinct[-1], point)
            if length > 0:
                distinct.append(point)
                offsets.append(offsets[-1] + length)
        return cls(tuple(distinct), tuple(offsets))

    @property
    def length(self) -> float:
        return self.offsets[-1]

    def _point_at(self, offset: float) -> Point:
        if offset >= self.length:
            return self.points[-1]
        index = bisect_right(self.offsets, offset) - 1
        a, b = self.points[index : index + 2]
        fraction = (offset - self.offsets[index]) / (self.offsets[index + 1] - self.offsets[index])
        return (a[0] + fraction * (b[0] - a[0]), a[1] + fraction * (b[1] - a[1]))

    def trace(self, progress: float, *, gap: float = 0.0) -> tuple[Point, ...]:
        if progress <= 0 or self.length <= gap:
            return ()
        end = gap + progress * (self.length - gap)
        first = bisect_right(self.offsets, gap)
        last = bisect_right(self.offsets, end)
        if last and self.offsets[last - 1] == end:
            last -= 1
        return (self._point_at(gap), *self.points[first:last], self._point_at(end))


def _line_with_head(draw: ImageDraw.ImageDraw, points: tuple[Point, ...], color: Color) -> None:
    if len(points) < 2:
        return
    scale = _SUPERSAMPLE
    end = points[-1]
    path = _Path.from_points(points)
    # Several close tracking samples can jitter at the tip. Orient the head
    # using the direction over the last arrowhead length.
    before = path._point_at(max(0, path.length - 23 * scale))
    run = dist(before, end)
    if run < 2 * scale:
        return
    dx, dy = (end[0] - before[0]) / run, (end[1] - before[1]) / run
    head_length = min(23 * scale, run)
    half_width = max(4.5 * scale, head_length * 0.44)
    base_x, base_y = end[0] - dx * head_length, end[1] - dy * head_length
    arrow = (
        end,
        (base_x - dy * half_width, base_y + dx * half_width),
        (base_x + dy * half_width, base_y - dx * half_width),
    )
    shaft = path.trace(1 - (head_length * 0.75) / path.length)
    outline = round(max(0.7 * scale, min(2 * scale, head_length * 0.14)))
    stroke = round(max(2 * scale, min(5 * scale, head_length * 0.45)))
    for width, fill in ((stroke + 2 * outline, _KEYLINE), (stroke, color)):
        if fill == color:
            draw.polygon(arrow, fill=color, outline=_KEYLINE, width=outline)
        draw.line(shaft, fill=fill, width=width, joint="curve")
        radius = (width - 1) / 2
        x, y = points[0]
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill)


def _arrow_box(points: tuple[Point, ...], foreground: Box) -> Box:
    width, height, x, y = foreground
    margin = 25
    return (
        max(0, x, floor(min(p[0] for p in points)) - margin),
        max(0, y, floor(min(p[1] for p in points)) - margin),
        min(_CANVAS[0], x + width, ceil(max(p[0] for p in points)) + margin),
        min(_CANVAS[1], y + height, ceil(max(p[1] for p in points)) + margin),
    )


def _trace_layer(
    cue: tuple[Point, ...],
    object_ball: tuple[Point, ...],
    origins: tuple[Point, ...],
    radius: float,
    box: Box,
) -> Image.Image:
    width, height = box[2] - box[0], box[3] - box[1]
    scale = _SUPERSAMPLE
    layer = Image.new("RGBA", (width * scale, height * scale))
    draw = ImageDraw.Draw(layer)

    def local(point: Point) -> Point:
        return ((point[0] - box[0]) * scale, (point[1] - box[1]) * scale)

    _line_with_head(draw, tuple(map(local, cue)), _CUE)
    _line_with_head(draw, tuple(map(local, object_ball)), _OBJECT_BALL)
    # A curved route may cross either occupied origin later in the stroke.
    # Keep both visible on the frozen frame even in that case.
    for origin in origins:
        x, y = local(origin)
        clear = radius * scale
        draw.ellipse((x - clear, y - clear, x + clear, y + clear), fill=(0, 0, 0, 0))
    return layer.resize((width, height), Image.Resampling.LANCZOS)


def write_arrow_frames(
    trajectory: Trajectory, directory: Path, foreground: Box, frame_count: int
) -> Path:
    """Write a zero-indexed FFmpeg RGBA sequence aligned with the foreground video."""
    if frame_count < 1:
        raise ValueError("Arrow animation requires at least one frame")
    width, height, x, y = foreground
    if width < 1 or height < 1:
        raise ValueError("Arrow animation requires positive foreground dimensions")
    points = trajectory.cue + trajectory.object_ball
    if not trajectory.cue or not 0 <= trajectory.contact_index < len(trajectory.cue):
        raise ValueError("Arrow animation requires a cue route and a valid contact index")
    if not all(
        isfinite(coordinate) and 0 <= coordinate <= 1 for point in points for coordinate in point
    ):
        raise ValueError("Trajectory points must be normalized to the source frame")
    if not isfinite(trajectory.ball_radius) or not 0 <= trajectory.ball_radius <= 1:
        raise ValueError("Ball radius must be normalized to the source width")

    def on_canvas(point: Point) -> Point:
        return x + point[0] * width, y + point[1] * height

    contact = trajectory.contact_index
    cue = tuple(map(on_canvas, trajectory.cue))
    object_ball = tuple(map(on_canvas, trajectory.object_ball))
    incoming = _Path.from_points(cue[: contact + 1])
    outgoing = _Path.from_points(cue[contact:])
    object_path = _Path.from_points(object_ball)
    origins = (cue[0], *object_ball[:1])
    radius = width * trajectory.ball_radius
    gap = radius + 6
    box = _arrow_box(cue + object_ball, foreground)
    directory.mkdir(parents=True, exist_ok=True)
    pattern = directory / "arrow-%04d.png"
    hold_layer = None
    hold_file = None

    for index in range(frame_count):
        check_pause()
        position = index / max(1, frame_count - 1) if frame_count >= 3 else _FULL_TRACE
        frame_file = directory / f"arrow-{index:04d}.png"
        frame_file.unlink(missing_ok=True)
        if _FULL_TRACE <= position <= _HOLD_END and hold_file is not None:
            try:
                os.link(hold_file, frame_file)
                continue
            except OSError:
                pass

        frame = Image.new("RGBA", _CANVAS)
        if box[0] < box[2] and box[1] < box[3] and position < 1:
            if position >= _FULL_TRACE and hold_layer is not None:
                layer = hold_layer
            else:
                advance = min(1.0, position / _CONTACT)
                branch = max(0.0, min(1.0, (position - _CONTACT) / (_FULL_TRACE - _CONTACT)))
                primary = incoming.trace(advance, gap=gap)
                tail = outgoing.trace(branch, gap=0 if primary else gap)
                route = primary + tail[1:] if primary and tail else primary or tail
                secondary = object_path.trace(branch, gap=gap)
                layer = _trace_layer(route, secondary, origins, radius + 2, box)
                if position >= _FULL_TRACE:
                    hold_layer = layer
            if position > _HOLD_END:
                alpha = (1.0 - position) / (1.0 - _HOLD_END)
                layer = layer.copy()
                layer.putalpha(layer.getchannel("A").point([round(i * alpha) for i in range(256)]))
            frame.paste(layer, box[:2])
        frame.save(frame_file, compress_level=1)
        if _FULL_TRACE <= position <= _HOLD_END and hold_file is None:
            hold_file = frame_file
    return pattern
