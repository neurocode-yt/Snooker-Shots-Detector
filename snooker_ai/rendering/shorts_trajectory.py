"""Trace a visible pot in one fixed camera view, in the source frame's coordinates."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from snooker_ai.best_shots import vision
from snooker_ai.config import Config
from snooker_ai.table_detection.localizer import TableLocalizer, _order_quad
from snooker_ai.types import AnalysisResult, PotStatus, ShotRecord
from snooker_ai.utils.video import open_capture
from snooker_ai.utils.work_control import check_pause

Point = tuple[float, float]


@dataclass(frozen=True)
class Trajectory:
    freeze_time: float
    cue: tuple[Point, ...]
    object_ball: tuple[Point, ...]
    contact_index: int
    ball_radius: float
    object_color: str = "yellow"
    strike_time: float | None = None


@dataclass(frozen=True)
class _Table:
    shape: tuple[int, int]
    pockets: np.ndarray
    diameter: float
    cloth: tuple[float, float, float]
    mask: np.ndarray
    rail_pixels: tuple[np.ndarray, np.ndarray]
    rail_values: np.ndarray


def _table(frame: np.ndarray) -> _Table | None:
    view = vision._view(TableLocalizer(Config({"device": "cpu"})), frame)
    if view is None:
        return None
    # Recover the four corners independently of which side the scorer
    # considered the long rail. End-on broadcasts can look almost square.
    corners = vision._POCKETS[[0, 2, 5, 3]].astype(np.float32) * vision._LENGTH
    corners = _order_quad(cv2.perspectiveTransform(corners[None], np.linalg.inv(view.transform))[0])
    if not cv2.isContourConvex(corners):
        return None
    lengths = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1)
    sides, ends = lengths[::2], lengths[1::2]
    if ends.mean() > 1.45 * sides.mean() and abs(ends[0] - ends[1]) < 0.16 * ends.mean():
        corners = np.roll(corners, 1, axis=0)
        ends = sides
    diameter = float(ends.mean() / 34)
    if diameter < 6:
        return None
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
    mids = np.array([[[0, 0.5], [1, 0.5]]], dtype=np.float32)
    middle = cv2.perspectiveTransform(mids, cv2.getPerspectiveTransform(unit, corners))[0]
    pockets = np.vstack((corners, middle))
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    outline = corners.round().astype(np.int32)
    cv2.fillConvexPoly(mask, outline, 255)
    rails = np.zeros_like(mask)
    cv2.polylines(rails, [outline], True, 255, max(4, round(diameter)))
    pixels = tuple(axis[::5] for axis in np.nonzero(rails))
    return _Table(
        frame.shape[:2],
        pockets,
        diameter,
        (view.hue, view.saturation, view.light),
        mask,
        pixels,
        frame[pixels],
    )


def _rail_alignment(frame: np.ndarray, table: _Table) -> float:
    if frame.shape[:2] != table.shape:
        return 0.0
    delta = cv2.absdiff(frame[table.rail_pixels], table.rail_values)
    return float(np.mean(delta.max(axis=1) <= 38))


def _observations(frame: np.ndarray, table: _Table) -> list[vision._Ball] | None:
    # A camera cut or pan invalidates the mapping back to the reference image.
    if _rail_alignment(frame, table) < 0.71:
        return None
    hue, sat, light = table.cloth
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cloth = cv2.inRange(hsv, (hue - 15, max(65, sat * 0.45), light * 0.48), (hue + 15, 255, 255))
    ivory = cv2.inRange(hsv, (0, 0, 154), (179, 104, 255))
    objects = cv2.bitwise_not(cv2.bitwise_or(cloth, ivory))
    balls = []
    diameter = table.diameter
    for is_white, mask in ((True, ivory), (False, objects)):
        mask = cv2.bitwise_and(mask, table.mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if min(w, h) < 0.28 * diameter or max(w, h) > 2.8 * diameter:
                continue
            area = cv2.contourArea(contour)
            if not 0.11 * diameter**2 < area < 2.1 * diameter**2 or area < 0.20 * w * h:
                continue
            # Motion blur turns a fast ball into a slanted streak. Its bounding
            # box can be much wider than the ball, even at native frame rates.
            _, axes, _ = cv2.minAreaRect(contour)
            if min(axes) < 0.23 * diameter:
                continue
            cx, cy = x + w // 2, y + h // 2
            center_x = x + (w - 1) / 2
            center_y = y + (h - 1) / 2
            if is_white:
                center = hsv[cy - 1 : cy + 2, cx - 1 : cx + 2]
                if np.median(center[..., 1]) > 30 and np.median(center[..., 0]) > 115:
                    continue
                # The underside of a white ball often reflects the cloth and
                # falls outside the white mask. Measure from its top rim when
                # the silhouette is compact enough to estimate its radius.
                if h < w < 1.65 * h:
                    center_y += min(0.13 * diameter, (w - h) / 2)
                color = "white"
            else:
                bh, _, bv = np.median(hsv[cy - 1 : cy + 2, cx - 1 : cx + 2].reshape(-1, 3), axis=0)
                if bv < light * 0.4:
                    color = "black"
                elif bh > 135 or bh < 44:
                    color = "warm"
                else:
                    color = "cool"
            balls.append(vision._Ball(color, np.array([center_x, center_y])))
    return balls


def _source_frame(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= 960:
        return frame
    return cv2.resize(frame, (960, round(960 * h / w)), interpolation=cv2.INTER_AREA)


def _sample(
    result: AnalysisResult, shot: ShotRecord, *, live: bool
) -> tuple[_Table | None, list[vision._Sample], list[np.ndarray]]:
    start = max(shot.clip_start, shot.cue_strike - 0.85)
    end = min(shot.clip_end, shot.cue_strike + 12)
    cap = open_capture(result.source_path, prefer_hwaccel=False)
    samples = []
    setup_frames = []
    table = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 15 <= fps <= 240 or not cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000):
            return None, [], []
        for index in range(int((end - start) * fps) + 2):
            check_pause()
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= 0 or (samples and t <= samples[-1].t):
                t = start + index / fps
            if t >= end:
                break
            if samples and t - samples[-1].t < 0.029:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            frame = _source_frame(frame)
            if table is None:
                table = _table(frame)
                if table is None:
                    break
            balls = _observations(frame, table)
            if balls is None:
                break
            samples.append(vision._Sample(t, balls))
            if live and t < shot.cue_strike - 0.37:
                setup_frames.append(frame)
    finally:
        cap.release()
    return table, samples, setup_frames


def _white_center_visible(frame, origin, diameter):
    """A touching cue tip can merge with the white contour on frame one."""
    x, y = np.rint(origin).astype(int)
    radius = max(1, round(diameter * 0.21))
    patch = frame[y - radius : y + radius + 1, x - radius : x + radius + 1]
    if patch.size == 0:
        return False
    _, sat, value = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    return np.mean((sat < 90) & (value > 180)) >= 0.8


def _lead_in_registered(
    result: AnalysisResult, shot: ShotRecord, table: _Table, trajectory: Trajectory
) -> bool:
    """Verify the first visible layout and reject any earlier camera change."""
    cap = open_capture(result.source_path, prefer_hwaccel=False)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 15 <= fps <= 240 or not cap.set(cv2.CAP_PROP_POS_MSEC, shot.clip_start * 1000):
            return False
        window_end = max(shot.clip_start, shot.cue_strike - 0.75)
        first = True
        for index in range(int((window_end - shot.clip_start) * fps) + 2):
            check_pause()
            if not cap.grab():
                return False
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if t <= 0:
                t = shot.clip_start + index / fps
            if first and abs(t - shot.clip_start) > 1.5 / fps:
                return False
            ok, frame = cap.retrieve()
            if not ok:
                return False
            frame = _source_frame(frame)
            if _rail_alignment(frame, table) < 0.73:
                return False
            if first:
                balls = _observations(frame, table)
                if balls is None:
                    return False
                height, width = table.shape
                origin = np.asarray(trajectory.cue[0]) * (width, height)
                target = np.asarray(trajectory.object_ball[0]) * (width, height)
                whites = [ball.point for ball in balls if ball.color == "white"]
                objects = [ball.point for ball in balls if ball.color != "white"]
                if (
                    vision._near(whites, origin, 0.42 * table.diameter) is None
                    and not _white_center_visible(frame, origin, table.diameter)
                ) or vision._near(objects, target, 0.42 * table.diameter) is None:
                    return False
                first = False
            if t >= window_end - 0.5 / fps:
                return True
        return False
    finally:
        cap.release()


def _patch_color(frame: np.ndarray, point: np.ndarray, table: _Table) -> str | None:
    """Classify a resting ball from its center pixels, away from the cloth edge."""
    x, y = point.round().astype(int)
    radius = max(1, round(table.diameter * 0.18))
    patch = frame[y - radius : y + radius + 1, x - radius : x + radius + 1]
    if patch.size == 0:
        return None
    hue, saturation, value = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).T
    cloth_hue, _, cloth_light = table.cloth
    bright = value >= 158
    red_family = (hue >= 164) | (hue <= 8)
    black = value < min(71, cloth_light * 0.38)
    pink = ((hue >= 137) | (hue <= 5)) & (saturation >= 65) & (saturation < 219) & bright
    red = red_family & (saturation >= 186) & (value >= 64) & ~pink
    yellow = (21 <= hue) & (hue <= 42) & (saturation >= 100) & (value >= 132)
    brown = (hue >= 8) & (hue <= 28) & (saturation >= 95) & (value >= 63) & (value < 174) & ~yellow
    # The broadcast green can look teal under table lights. Leave a gap
    # near cyan so compression noise can't turn it into a blue vote.
    blue = (95 <= hue) & (hue <= 134) & (saturation >= 88) & (value >= 67)
    green = (
        (43 <= hue)
        & (hue < 91)
        & (saturation >= 65)
        & (value >= 60)
        & ~black
        & ((np.abs(hue.astype(float) - cloth_hue) >= 8) | (value < cloth_light * 0.68))
    )
    fractions = sorted(
        (
            (float(mask.mean()), color)
            for color, mask in (
                ("red", red),
                ("yellow", yellow),
                ("green", green),
                ("brown", brown),
                ("blue", blue),
                ("pink", pink),
                ("black", black),
            )
        ),
        reverse=True,
    )
    count, color = fractions[0]
    return (
        color
        if count >= (0.53 if color == "black" else 0.41) and count - fractions[1][0] >= 0.12
        else None
    )


def _object_color(
    frames: list[np.ndarray], ball: vision._Ball, table: _Table, shot: ShotRecord
) -> str | None:
    votes = Counter(_patch_color(frame, ball.point, table) for frame in frames)
    votes.pop(None, None)
    if not votes:
        return None
    ((color, count),) = votes.most_common(1)
    expected = vision._scoring_color(shot)
    if count < max(3, 0.55 * len(frames)) or (expected is not None and expected != color):
        return None
    return color


def _layout(samples: list[vision._Sample], diameter: float) -> list[vision._Ball]:
    """Only seed balls that were stationary in several setup frames."""
    layout = []
    for ball in samples[len(samples) // 2].balls:
        points = [
            point
            for frame in samples
            if (point := vision._near(frame.by_color(ball.color), ball.point, 0.3 * diameter))
            is not None
        ]
        if len(points) >= max(3, 0.7 * len(samples)):
            layout.append(vision._Ball(ball.color, np.median(points, axis=0)))
    return layout


def _cue_track(
    samples: list[vision._Sample], origin: np.ndarray, diameter: float, strike: float
) -> list[tuple[float, np.ndarray]]:
    """Start at the last still white and follow it through visible changes of direction."""
    trace = []
    for frame in samples:
        whites = frame.by_color("white")
        if len(trace) < 2:
            if frame.t > strike + 0.42:
                return []
            if vision._near(whites, origin, diameter * 0.28) is not None:
                trace = [(frame.t, origin)]
                continue
        if not trace:
            continue
        last_t, last = trace[-1]
        elapsed = frame.t - last_t
        if elapsed > 0.145:
            break
        # Allow high initial speed, but never bridge a long occlusion or cut.
        limit = diameter * (0.65 + 87 * elapsed)
        if len(trace) >= 3:
            when, prev = trace[-3]
            speed = dist(prev, last) / (last_t - when)
            limit = min(limit, 1.15 * diameter + 2.1 * elapsed * speed)
        point = vision._near(whites, last, limit)
        if point is not None:
            if any(
                other is not point and abs(dist(other, last) - dist(point, last)) < 0.3 * diameter
                for other in whites
            ):
                return []
            trace.append((frame.t, point))
    if len(trace) < 6 or abs(trace[0][0] - strike) > 0.48:
        return []
    if samples[-1].t - trace[-1][0] > 0.12 or dist(trace[1][1], origin) > 5 * diameter:
        return []
    return trace


def _object_track(
    samples: list[vision._Sample],
    ball: vision._Ball,
    layout: list[vision._Ball],
    contact: float,
    diameter: float,
) -> list[tuple[float, np.ndarray]]:
    # Exclude other resting balls even if they are the same color (reds).
    stationary = [
        other.point for other in layout if other is not ball and other.color == ball.color
    ]
    trace = [(contact, ball.point)]
    for frame in samples:
        if frame.t <= contact:
            continue
        last_t, last = trace[-1]
        elapsed = frame.t - last_t
        if elapsed > 0.145:
            break
        candidates = [
            p
            for p in frame.by_color(ball.color)
            if vision._near(stationary, p, diameter * 0.54) is None
            and vision._near(frame.by_color("white"), p, diameter * 0.55) is None
        ]
        limit = diameter * (0.7 + 88 * elapsed)
        point = vision._near(candidates, last, limit)
        if point is not None:
            trace.append((frame.t, point))
    return trace


def _pot_endpoint(
    table: _Table,
    samples: list[vision._Sample],
    trace: list[tuple[float, np.ndarray]],
    color: str,
    scored: bool,
) -> np.ndarray | None:
    diameter = table.diameter
    t, end = trace[-1]
    origin = trace[0][1]
    if len(trace) < 5 or dist(end, origin) < 3 * diameter or samples[-1].t - t < 0.27:
        return None
    # A confirmed score supports a slightly earlier loss against the cushion.
    # A score alone can never supply the ball, direction, or destination.
    approach_speed = dist(trace[-4][1], end) / (t - trace[-4][0])
    gap_limit = min((4.5 if scored else 2.5) * diameter, max(1.8 * diameter, approach_speed * 0.20))
    pocket = vision._near(list(table.pockets), end, gap_limit)
    if pocket is None:
        return None
    # An escaping ball in the jaws must not be mistaken for a successful pot.
    for frame in samples:
        if t + 0.15 < frame.t < t + 0.75:
            visible = frame.by_color(color)
            if vision._near(visible, origin, diameter * 0.6) is not None:
                return None
            if any(
                dist(point, pocket) < diameter * 6
                and vision._near(samples[0].by_color(color), point, 0.45 * diameter) is None
                for point in visible
            ):
                return None
    points = np.array([p for _, p in trace])
    if dist(origin, points[min(4, len(points) - 1)]) < diameter * 0.6:
        return None
    # Fit the direct pot to its measured centers. Reject identity swaps, a
    # stopped ball, or a line that would pass outside the pocket mouth.
    direction = (end - origin) / dist(end, origin)
    along = (points - origin) @ direction
    lateral = np.abs((points - origin) @ np.array([-direction[1], direction[0]]))
    mouth = pocket - end
    if not (
        np.max(lateral) <= diameter * 0.56
        and np.min(np.diff(along)) >= -diameter * 0.25
        and mouth @ direction >= -diameter * 0.4
        and abs(mouth[0] * direction[1] - mouth[1] * direction[0]) <= 1.1 * diameter
        and dist(points[-1], points[-4]) > 0.3 * diameter
    ):
        return None
    # Continue only the last small gap into the mouth, keeping the observed
    # line even when the corner of the cloth is offset from the pocket center.
    endpoint = end + direction * max(0, float(mouth @ direction))
    height, width = table.shape
    return endpoint if 0 <= endpoint[0] < width and 0 <= endpoint[1] < height else None


def _simplify(points: list[np.ndarray], tolerance: float) -> list[np.ndarray]:
    # Keep turns and spin while removing sub-ball detector jitter.
    path = np.asarray(points, dtype=np.float32)
    return list(cv2.approxPolyDP(path, tolerance, False).reshape(-1, 2))


def _safety_route(table, target, layout, ball):
    """Follow a visible object-ball rebound only as far as its next collision."""
    d = table.diameter
    points = [p for _, p in target]
    if len(points) < 9 or dist(points[0], points[2]) < 0.65 * d:
        return None
    others = [b.point for b in layout if b is not ball and b.color != "white"]
    for i in range(1, len(points)):
        if dist(points[i - 1], points[i]) > 1.8 * d or target[i][0] - target[i - 1][0] > 0.08:
            return None
        if any(dist(points[i], p) < 3 * d for p in table.pockets):
            return None
        if any(dist(points[i], p) <= 1.45 * d for p in others):
            break
    else:
        return None
    if i < 8 or dist(points[0], points[i]) < 4 * d:
        return None
    route = _simplify(points[: i + 1], 0.24 * d)
    if len(route) != 3:
        return None
    start, turn, end = route
    incoming = turn - start
    if dist(start, turn) < d or incoming @ (end - turn) >= 0:
        return None
    # A reversal in open cloth is likely an identity swap, not a rebound.
    x, y = np.rint(turn + incoming / np.linalg.norm(incoming) * d * 2.5).astype(int)
    h, w = table.shape
    if 0 <= x < w and 0 <= y < h and table.mask[y, x]:
        return None
    return route


def _measure(
    table: _Table,
    samples: list[vision._Sample],
    shot: ShotRecord,
    *,
    setup_frames: list[np.ndarray] | None,
) -> Trajectory | None:
    diameter = table.diameter
    setup = [frame for frame in samples if frame.t < shot.cue_strike - 0.37]
    if len(setup) < 4 or samples[-1].t < shot.clip_end - 0.15:
        return None
    layout = _layout(setup, diameter)
    score = shot.evidence.get("score_delta")
    scored = shot.pot_status == PotStatus.POT or (
        isinstance(score, (int, float)) and 1 <= score <= 7
    )
    candidates = []
    for white in layout:
        if white.color != "white":
            continue
        cue = _cue_track(samples, white.point, diameter, shot.cue_strike)
        if not cue:
            continue
        for ball in layout:
            if ball.color == "white" or dist(ball.point, white.point) < 1.6 * diameter:
                continue
            impact = next(
                (i for i, (_, p) in enumerate(cue) if dist(p, ball.point) <= 1.4 * diameter),
                None,
            )
            if impact is None or not 0 < impact < len(cue) - 3:
                continue
            contact, point = cue[impact]
            if contact - cue[0][0] > 2.5:
                continue
            # Both the launch and the approach must be visible. A bright
            # sleeve disappearing and a white appearing elsewhere can mimic
            # a strike when the view is partially occluded.
            if impact < 2 or dist(point, white.point) < 1.4 * diameter:
                continue
            before = [f for f in samples if contact - 0.18 <= f.t < contact - 0.035]
            if not any(
                vision._near(f.by_color(ball.color), ball.point, 0.35 * diameter) is not None
                for f in before
            ):
                continue
            target = _object_track(samples, ball, layout, contact, diameter)
            endpoint = _pot_endpoint(table, samples, target, ball.color, scored)
            # A fast pot can travel several ball widths in the first contact
            # frame. Include that observation if contact fell between frames.
            previous, approach = cue[impact - 1]
            if (
                endpoint is None
                and setup_frames is not None
                and scored
                and 0 < contact - previous <= 0.07
                and dist(approach, ball.point) < 2 * diameter
            ):
                earlier = _object_track(samples, ball, layout, previous, diameter)
                if len(earlier) > 1 and earlier[1][0] <= contact:
                    endpoint = _pot_endpoint(table, samples, earlier, ball.color, scored)
            route = [ball.point, endpoint] if endpoint is not None else None
            if route is None and setup_frames is not None and not scored:
                route = _safety_route(table, target, layout, ball)
            if route is None:
                continue
            # A direct pot travels away from the incoming cue, never back
            # through it. A second collision cannot explain a different pot.
            incoming = point - cue[max(0, impact - 4)][1]
            if incoming @ (route[1] - ball.point) <= 0:
                continue
            candidates.append((cue, impact, ball, route))
    if len(candidates) != 1:
        return None

    cue, impact, ball, route = candidates[0]
    freeze = min(shot.cue_strike, cue[0][0]) - 0.09
    still = min(samples, key=lambda frame: abs(frame.t - freeze))
    if (
        still.t < shot.clip_start
        or vision._near(still.by_color("white"), cue[0][1], 0.3 * diameter) is None
        or vision._near(still.by_color(ball.color), ball.point, 0.3 * diameter) is None
    ):
        return None
    incoming = _simplify([p for _, p in cue[: impact + 1]], diameter * 0.23)
    outgoing = _simplify([p for _, p in cue[impact:]], diameter * 0.23)
    height, width = table.shape

    def normalized(points: list[np.ndarray]) -> tuple[Point, ...]:
        return tuple((float(x / width), float(y / height)) for x, y in points)

    object_color = "yellow"
    strike_time = None
    if setup_frames is not None:
        color = _object_color(setup_frames, ball, table, shot)
        if color is None:
            return None
        object_color = color
        strike_time = _strike_time(cue[: impact + 1], shot.clip_start)
        if strike_time is None:
            return None

    return Trajectory(
        still.t,
        normalized(incoming + outgoing[1:]),
        normalized(route),
        len(incoming) - 1,
        diameter / (2 * width),
        object_color,
        strike_time,
    )


def _strike_time(cue: list[tuple[float, np.ndarray]], clip_start: float) -> float | None:
    """Estimate when the white left rest, using the first measured steps."""
    t_rest, origin = cue[0]
    first_t, first = cue[1]
    lead = first - origin
    distance = float(np.linalg.norm(lead))
    if distance <= 0 or first_t - t_rest > 0.12:
        return None
    direction = lead / distance
    speeds = [
        float((pos - prev) @ direction) / (t - prev_t)
        for (prev_t, prev), (t, pos) in zip(cue[1:4], cue[2:5])
        if 0 < t - prev_t <= 0.10 and (pos - prev) @ direction > 0
    ]
    onset = first_t - distance / float(np.median(speeds)) if speeds else t_rest
    return min(first_t, max(clip_start, t_rest - 0.04, onset))


def detect_trajectory(
    result: AnalysisResult, shot: ShotRecord, *, live: bool = False
) -> Trajectory | None:
    if shot.pot_status in (PotStatus.NO_POT, PotStatus.FOUL) or shot.possible_replay:
        return None
    if not shot.clip_start + 0.5 <= shot.cue_strike <= shot.clip_end - 0.4:
        return None
    if shot.clip_end - shot.cue_strike > 12:
        return None
    try:
        table, samples, frames = _sample(result, shot, live=live)
        if table is None or len(samples) < 12:
            return None
        trajectory = _measure(table, samples, shot, setup_frames=frames if live else None)
        if (
            live
            and trajectory is not None
            and not _lead_in_registered(result, shot, table, trajectory)
        ):
            return None
        return trajectory
    except (cv2.error, np.linalg.LinAlgError):
        # An unusable camera calibration must not prevent the normal replay.
        return None
