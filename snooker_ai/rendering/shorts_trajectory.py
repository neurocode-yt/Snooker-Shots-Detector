"""Trace a visible pot in one fixed camera view, in the source frame's coordinates."""

from __future__ import annotations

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


def _observations(frame: np.ndarray, table: _Table) -> list[vision._Ball] | None:
    # A camera cut or pan invalidates the mapping back to the frozen image.
    delta = cv2.absdiff(frame[table.rail_pixels], table.rail_values)
    if np.mean(delta.max(axis=1) > 38) > 0.29:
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


def _sample(result: AnalysisResult, shot: ShotRecord) -> tuple[_Table | None, list[vision._Sample]]:
    start = max(shot.clip_start, shot.cue_strike - 0.85)
    end = min(shot.clip_end, shot.cue_strike + 12)
    cap = open_capture(result.source_path, prefer_hwaccel=False)
    samples = []
    table = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 15 <= fps <= 240 or not cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000):
            return None, []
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
            h, w = frame.shape[:2]
            if w > 960:
                frame = cv2.resize(frame, (960, round(960 * h / w)), interpolation=cv2.INTER_AREA)
            if table is None:
                table = _table(frame)
                if table is None:
                    break
            if frame.shape[:2] != table.shape:
                break
            balls = _observations(frame, table)
            if balls is None:
                break
            samples.append(vision._Sample(t, balls))
    finally:
        cap.release()
    return table, samples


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


def _measure(table: _Table, samples: list[vision._Sample], shot: ShotRecord) -> Trajectory | None:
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
            if endpoint is None:
                continue
            # A direct pot travels away from the incoming cue, never back
            # through it. A second collision cannot explain a different pot.
            incoming = point - cue[max(0, impact - 4)][1]
            if incoming @ (endpoint - ball.point) <= 0:
                continue
            candidates.append((cue, impact, ball, endpoint))
    if len(candidates) != 1:
        return None

    cue, impact, ball, endpoint = candidates[0]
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

    return Trajectory(
        still.t,
        normalized(incoming + outgoing[1:]),
        normalized([ball.point, endpoint]),
        len(incoming) - 1,
        diameter / (2 * width),
    )


def detect_trajectory(result: AnalysisResult, shot: ShotRecord) -> Trajectory | None:
    if shot.pot_status in (PotStatus.NO_POT, PotStatus.FOUL) or shot.possible_replay:
        return None
    if not shot.clip_start + 0.5 <= shot.cue_strike <= shot.clip_end - 0.4:
        return None
    if shot.clip_end - shot.cue_strike > 12:
        return None
    try:
        table, samples = _sample(result, shot)
        if table is None or len(samples) < 12:
            return None
        return _measure(table, samples, shot)
    except (cv2.error, np.linalg.LinAlgError):
        # An unusable camera calibration must not prevent the normal replay.
        return None
