"""Draw source-aligned cue-ball and object-ball arrows for Shorts."""

from __future__ import annotations

import os
from bisect import bisect_right
from dataclasses import dataclass
from math import ceil, dist, floor, isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image, ImageChops, ImageDraw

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

_LIVE_COLORS: dict[str, tuple[Color, Color]] = {
    "red": ((255, 80, 90, 255), _KEYLINE),
    "pink": ((255, 137, 200, 255), _KEYLINE),
    "black": ((24, 25, 31, 255), (242, 247, 246, 240)),
    "blue": ((76, 154, 255, 255), _KEYLINE),
    "green": ((119, 242, 131, 255), _KEYLINE),
    "yellow": (_OBJECT_BALL, _KEYLINE),
    "brown": ((169, 91, 49, 255), (255, 226, 189, 236)),
}
_GHOST_ALPHA = 0.20


def _between(a: Point, b: Point, portion: float) -> Point:
    return (a[0] + portion * (b[0] - a[0]), a[1] + portion * (b[1] - a[1]))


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

    def point_at(self, offset: float) -> Point:
        if offset >= self.length:
            return self.points[-1]
        index = bisect_right(self.offsets, offset) - 1
        a, b = self.points[index : index + 2]
        fraction = (offset - self.offsets[index]) / (self.offsets[index + 1] - self.offsets[index])
        return _between(a, b, fraction)

    def trace(self, progress: float, *, gap: float = 0.0) -> tuple[Point, ...]:
        if progress <= 0 or self.length <= gap:
            return ()
        end = gap + progress * (self.length - gap)
        return self.section(gap, end)

    def section(self, start: float, end: float) -> tuple[Point, ...]:
        if end <= start:
            return ()
        first = bisect_right(self.offsets, start)
        last = bisect_right(self.offsets, end)
        if last and self.offsets[last - 1] == end:
            last -= 1
        return (self.point_at(start), *self.points[first:last], self.point_at(end))


def _rounded_path(points: tuple[Point, ...]) -> _Path:
    path = _Path.from_points(points)
    if len(path.points) < 3:
        return path
    rounded = [path.points[0]]
    for index, (previous, corner, following) in enumerate(
        zip(path.points, path.points[1:], path.points[2:]), 1
    ):
        incoming = path.offsets[index] - path.offsets[index - 1]
        outgoing = path.offsets[index + 1] - path.offsets[index]
        # Round a few pixels on either side of the measured corner. A
        # quadratic deviates by at most half this length from the two
        # original segments, including at an almost complete reversal.
        radius = min(3.5, incoming / 4, outgoing / 4)
        entry = _between(corner, previous, radius / incoming)
        exit = _between(corner, following, radius / outgoing)
        rounded.append(entry)
        for portion in (0.25, 0.5, 0.75):
            rounded.append(
                _between(_between(entry, corner, portion), _between(corner, exit, portion), portion)
            )
        rounded.append(exit)
    return _Path.from_points((*rounded, path.points[-1]))


def _live_head_start(path: _Path, length: float) -> Point:
    # Keep the head on the rail if a short final segment follows a bend.
    # Find the longest final run whose centreline lies within two pixels.
    end = path.points[-1]
    for size in (length, length * 0.70, length * 0.45, length * 0.25):
        start = path.length - size
        before = path.point_at(start)
        run = dist(before, end)
        if run <= 0:
            continue
        if all(
            abs((end[0] - x) * (end[1] - before[1]) - (end[1] - y) * (end[0] - before[0]))
            <= run * 2 * _SUPERSAMPLE
            for x, y in path.section(start, path.length)[1:-1]
        ):
            return before
    return path.points[-2]


def _line_with_head(
    draw: ImageDraw.ImageDraw,
    points: tuple[Point, ...],
    color: Color,
    keyline: Color = _KEYLINE,
    *,
    live: bool = False,
) -> None:
    if len(points) < 2:
        return
    scale = _SUPERSAMPLE
    end = points[-1]
    path = _Path.from_points(points)
    # Several close tracking samples can jitter at the tip. Orient the head
    # using the direction over the last arrowhead length.
    if path.length <= 0:
        return
    length = min(23 * scale, path.length)
    before = _live_head_start(path, length) if live else path.point_at(path.length - length)
    run = dist(before, end)
    if run < 2 * scale:
        if live:
            size = max(0.5 * scale, run)
            x, y = end
            draw.ellipse((x - size, y - size, x + size, y + size), fill=color)
        return
    dx, dy = (end[0] - before[0]) / run, (end[1] - before[1]) / run
    head_length = min(23 * scale, run)
    half_width = max(4.5 * scale, head_length * 0.44)
    if live:
        half_width = min(half_width, max(1.4 * scale, 0.60 * head_length))
    base_x, base_y = end[0] - dx * head_length, end[1] - dy * head_length
    arrow = (
        end,
        (base_x - dy * half_width, base_y + dx * half_width),
        (base_x + dy * half_width, base_y - dx * half_width),
    )
    shaft = path.trace(1 - (head_length * 0.75) / path.length)
    outline = round(max(0.7 * scale, min(2 * scale, head_length * 0.14)))
    stroke = round(max(2 * scale, min(5 * scale, head_length * 0.45)))
    for width, fill in ((stroke + 2 * outline, keyline), (stroke, color)):
        if fill == color:
            draw.polygon(arrow, fill=color, outline=keyline, width=outline)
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
    object_style: tuple[Color, Color] = (_OBJECT_BALL, _KEYLINE),
    *,
    live: bool = False,
) -> Image.Image:
    width, height = box[2] - box[0], box[3] - box[1]
    scale = _SUPERSAMPLE
    layer = Image.new("RGBA", (width * scale, height * scale))
    draw = ImageDraw.Draw(layer)

    def local(point: Point) -> Point:
        return ((point[0] - box[0]) * scale, (point[1] - box[1]) * scale)

    _line_with_head(draw, tuple(map(local, cue)), _CUE, live=live)
    _line_with_head(draw, tuple(map(local, object_ball)), *object_style, live=live)
    # A curved route may cross either occupied origin later in the stroke.
    # Keep both balls visible at setup even in that case.
    for origin in origins:
        x, y = local(origin)
        clear = radius * scale
        draw.ellipse((x - clear, y - clear, x + clear, y + clear), fill=(0, 0, 0, 0))
    return layer.resize((width, height), Image.Resampling.LANCZOS)


def _map_to_canvas(
    trajectory: Trajectory, foreground: Box
) -> tuple[tuple[Point, ...], tuple[Point, ...], float, Box]:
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

    cue = tuple(map(on_canvas, trajectory.cue))
    object_ball = tuple(map(on_canvas, trajectory.object_ball))
    return (
        cue,
        object_ball,
        width * trajectory.ball_radius,
        _arrow_box(cue + object_ball, foreground),
    )


def write_arrow_frames(
    trajectory: Trajectory, directory: Path, foreground: Box, frame_count: int
) -> Path:
    """Write the original frozen-arrow drawing and fade for legacy batches."""
    if frame_count < 1:
        raise ValueError("Arrow animation requires at least one frame")
    cue, object_ball, radius, box = _map_to_canvas(trajectory, foreground)
    contact = trajectory.contact_index
    incoming = _Path.from_points(cue[: contact + 1])
    outgoing = _Path.from_points(cue[contact:])
    object_path = _Path.from_points(object_ball)
    origins = (cue[0], *object_ball[:1])
    gap = radius + 6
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


def write_live_arrow_frames(
    trajectory: Trajectory, directory: Path, foreground: Box, close_frames: int
) -> Path:
    """Write full, 20%-opacity, then closing RGBA frames for the live pass."""
    if close_frames < 1:
        raise ValueError("Closing the live arrows requires at least one frame")
    cue, object_ball, radius, box = _map_to_canvas(trajectory, foreground)
    cue_path = _rounded_path(cue)
    object_path = _rounded_path(object_ball)
    style = _LIVE_COLORS[trajectory.object_color]
    directory.mkdir(parents=True, exist_ok=True)
    pattern = directory / "arrow-%04d.png"
    layer = None
    previous_alpha = None
    for index in range(close_frames + 2):
        check_pause()
        frame = Image.new("RGBA", _CANVAS)
        if box[0] < box[2] and box[1] < box[3] and index < close_frames + 1:
            progress = max(0, index - 1) / close_frames
            if index != 1:
                retract = progress * progress * (3 - 2 * progress)

                def remaining(path: _Path) -> tuple[Point, ...]:
                    gap = min(radius + 6, max(radius + 2, path.length - 6))
                    start = gap + max(0, path.length - gap) * retract
                    return path.section(start, path.length)

                layer = _trace_layer(
                    remaining(cue_path),
                    remaining(object_path),
                    (cue[0], *object_ball[:1]),
                    radius + 2,
                    box,
                    style,
                    live=True,
                )
            if index > 0:
                opacity = _GHOST_ALPHA * (1 - progress * progress)
                alpha = layer.getchannel("A").point(
                    [round(value * opacity) for value in range(256)]
                )
                # The shortening tip can change shape. Prevent a new,
                # brighter pixel from appearing as either arrow closes.
                if previous_alpha is not None:
                    alpha = ImageChops.darker(alpha, previous_alpha)
                layer.putalpha(alpha)
                previous_alpha = alpha
            frame.paste(layer, box[:2])
        frame.save(directory / f"arrow-{index:04d}.png", compress_level=1)
    return pattern
