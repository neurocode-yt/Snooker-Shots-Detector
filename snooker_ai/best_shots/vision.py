"""Measure visible ball paths in short, stable table-camera windows."""

from __future__ import annotations

from dataclasses import dataclass
from math import acos, degrees
from pathlib import Path

import cv2
import numpy as np

from snooker_ai.config import Config
from snooker_ai.table_detection.localizer import TableLocalizer
from snooker_ai.types import PotStatus, ShotRecord
from snooker_ai.utils.video import open_capture

# Positions are measured in table lengths in a 2:1 image of the cloth.
_LENGTH, _WIDTH = 480, 240
_BALL = 0.0147
_POCKETS = np.array([(0, 0), (0.5, 0), (1, 0), (0, 0.5), (0.5, 0.5), (1, 0.5)])
_OBJECT_COLORS = ("red", "yellow", "green", "brown", "blue", "pink", "black")
_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


@dataclass(frozen=True)
class ShotVisual:
    """Measured geometry, with an explicit unknown contact state."""

    contact: bool | None = None
    quality: float = 0.0
    approach: float = 0.0
    object_travel: float = 0.0
    cut_degrees: float | None = None
    cue_travel: float = 0.0
    cue_cushions: int = 0
    object_cushions: int = 0
    pocketed: bool = False
    safety: bool = False
    escape: bool = False
    settled_at: float | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Ball:
    color: str
    point: np.ndarray


@dataclass(frozen=True)
class _View:
    transform: np.ndarray
    hue: float
    saturation: float
    light: float


@dataclass(frozen=True)
class _Sample:
    t: float
    balls: list[_Ball]

    def by_color(self, color: str) -> list[np.ndarray]:
        return [ball.point for ball in self.balls if ball.color == color]


def _view(localizer: TableLocalizer, frame: np.ndarray) -> _View | None:
    localizer.reset()
    table = localizer.detect(frame)
    if table.contour is None or table.area_ratio < 0.10 or table.confidence < 0.45:
        return None
    corners = table.corners
    if corners is None:
        hull = cv2.convexHull(table.contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.016, 0.023, 0.032, 0.042):
            quad = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(quad) != 4:
                continue
            points = quad.reshape(4, 2).astype(np.float32)
            sums, offsets = points.sum(axis=1), np.diff(points, axis=1).ravel()
            corners = points[[sums.argmin(), offsets.argmin(), sums.argmax(), offsets.argmax()]]
            break
    if corners is None or len(np.unique(corners, axis=0)) != 4:
        return None
    height, width = frame.shape[:2]
    if (
        np.any(corners.min(axis=0) < 4)
        or np.any(corners.max(axis=0) > np.array([width - 5, height - 5]))
        or cv2.contourArea(corners) < 0.13 * height * width
    ):
        # A cropped close-up cannot establish pocket or rail locations.
        return None

    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    if min(sides) < 0.12 * min(height, width):
        return None
    horizontal, vertical = sides[[0, 2]], sides[[1, 3]]
    h_skew = float(abs(np.diff(horizontal)[0]) / horizontal.mean())
    v_skew = float(abs(np.diff(vertical)[0]) / vertical.mean())
    aspect = float(horizontal.mean() / vertical.mean())
    long_is_horizontal = (aspect > 1.23 and h_skew < 0.38) or (
        aspect > 0.82 and v_skew > h_skew + 0.14
    )
    if not long_is_horizontal:
        corners = np.roll(corners, -1, axis=0)
    canonical = np.array([(0, 0), (_LENGTH, 0), (_LENGTH, _WIDTH), (0, _WIDTH)], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(corners, canonical)
    crop = cv2.warpPerspective(frame, transform, (_LENGTH, _WIDTH))
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    center = hsv[12:-12:5, 12:-12:5]
    cloth = center[(center[..., 0] >= 35) & (center[..., 0] <= 95) & (center[..., 1] >= 65)]
    if len(cloth) < 0.8 * center.shape[0] * center.shape[1]:
        return None
    hue, saturation, light = np.median(cloth, axis=0)
    return _View(transform, float(hue), float(saturation), float(light))


def _balls(frame: np.ndarray, view: _View) -> list[_Ball] | None:
    table = cv2.warpPerspective(frame, view.transform, (_LENGTH, _WIDTH))
    hsv = cv2.cvtColor(table, cv2.COLOR_BGR2HSV)
    light = view.light
    green = cv2.inRange(
        hsv,
        (view.hue - 16.0, round(max(68, view.saturation * 0.48)), int(light * 0.53) + 1),
        (view.hue + 16.0, 255, 255),
    )
    if np.mean(green[8:-8:4, 8:-8:4]) < 214.2:
        # Scene cut, material camera change, or too much cloth occlusion.
        return None
    mask = cv2.bitwise_not(green)
    mask[:2, :] = mask[-2:, :] = 0
    mask[:, :2] = mask[:, -2:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    balls = []
    for x, y, w, bh, area in stats[1:]:
        if not (9 <= area <= 205 and 3 <= w <= 28 and 3 <= bh <= 22):
            continue
        if min(w, bh) / max(w, bh) < 0.21 or area < 0.38 * w * bh:
            continue
        # The middle pixels are more reliable than fringes blended with cloth.
        cx, cy = x + w // 2, y + bh // 2
        point = np.array([cx, cy], dtype=float) / _LENGTH
        if np.min(np.linalg.norm(_POCKETS - point, axis=1)) < 0.026:
            continue
        bhue, bsat, bval = np.median(hsv[cy - 1 : cy + 2, cx - 1 : cx + 2].reshape(-1, 3), axis=0)
        if bval < 0.34 * light or (
            bval < 0.48 * light and abs(bhue - view.hue) < 26 and bsat < 215
        ):
            color = "black"
        elif bval >= light * 0.73 and (
            bsat <= 64 or (20 <= bhue <= 110 and bsat <= view.saturation * 0.60)
        ):
            color = "white"
        elif (bhue < 9 or bhue >= 170) and bsat >= 126:
            color = "red"
        elif bhue >= 136:
            color = "pink"
        elif bhue < 23:
            color = "brown"
        elif bhue < 40:
            color = "yellow"
        elif bhue < 87:
            color = "green"
        else:
            color = "blue"
        balls.append(_Ball(color, point))
    return balls


def _norm(point: np.ndarray) -> float:
    return float(np.hypot(*point))


def _near(points: list[np.ndarray], target: np.ndarray, limit: float) -> np.ndarray | None:
    best = min(points, key=lambda point: _norm(point - target), default=None)
    return best if best is not None and _norm(best - target) <= limit else None


def _resting(samples: list[_Sample], color: str) -> list[np.ndarray]:
    if len(samples) < 2:
        return []
    balls = samples[len(samples) // 2].by_color(color)
    result = []
    for position in balls:
        matches = [
            point
            for s in samples
            if (point := _near(s.by_color(color), position, 0.012)) is not None
        ]
        if len(matches) >= max(2, 0.55 * len(samples)):
            result.append(np.median(matches, axis=0))
    return result


def _trace(
    samples: list[_Sample],
    color: str,
    position: np.ndarray,
    *,
    end_on_missing: bool = False,
    seed: list[tuple[float, np.ndarray]] | None = None,
) -> list[tuple[float, np.ndarray]]:
    """Associate coherent ball observations of one color through a camera run."""
    trace = list(seed) if seed is not None else [(samples[0].t, position)]
    last_t, position = trace[-1]
    for sample in samples:
        if sample.t <= last_t:
            continue
        elapsed = sample.t - last_t
        if elapsed > 0.33 and end_on_missing:
            break
        if elapsed <= 0:
            continue
        speed = np.zeros(2)
        if len(trace) >= 2:
            previous_t, previous = trace[-2]
            speed = (position - previous) / (last_t - previous_t)
        advance = position + speed * elapsed
        max_step = min(0.24, 0.014 + 2.8 * elapsed)
        candidates = [p for p in sample.by_color(color) if _norm(p - position) < max_step]
        if not candidates:
            continue
        # Blend prediction and proximity. A cushion or impact can change the
        # velocity abruptly, but should take us to the nearest plausible branch.
        point = min(
            candidates, key=lambda p: 0.65 * _norm(p - advance) + 0.35 * _norm(p - position)
        )
        if _norm(point - advance) > 0.035 + 1.65 * elapsed and _norm(point - position) > 0.032:
            continue
        position, last_t = point, sample.t
        trace.append((last_t, position))
    return trace


def _launch(
    samples: list[_Sample], resting: np.ndarray, strike: float
) -> list[tuple[float, np.ndarray]] | None:
    """Seed the white from a rest observation and a coherent two-step departure."""
    choices = []
    for i, sample in enumerate(samples[2:-1], start=2):
        if sample.t < strike - 0.52 or sample.t > strike + 0.60:
            continue
        previous = samples[i - 2 : i]
        if any(_near(s.by_color("white"), resting, 0.014) is None for s in previous):
            continue
        # An unchanged bright patch close to the resting ball can be part of a
        # player's cue or sleeve. Demand a consistent outgoing direction.
        for point in sample.by_color("white"):
            first = point - resting
            magnitude = _norm(first)
            if not 0.012 < magnitude < 0.21:
                continue
            for next_sample in samples[i + 1 : i + 3]:
                elapsed = next_sample.t - sample.t
                if elapsed <= 0 or elapsed > 0.19:
                    continue
                for later in next_sample.by_color("white"):
                    second = later - point
                    continued = _norm(second)
                    if not 0.005 < continued < 0.30:
                        continue
                    coherence = float(first @ second / (magnitude * continued))
                    if coherence < 0.83:
                        continue
                    rhythm = min(magnitude, continued) / max(magnitude, continued)
                    weight = coherence + 0.23 * rhythm + min(magnitude + continued, 0.29)
                    weight -= 0.36 * abs(sample.t - strike)
                    choices.append(
                        (
                            weight,
                            [(previous[-1].t, resting), (sample.t, point), (next_sample.t, later)],
                        )
                    )
    best = max(choices, default=None, key=lambda item: item[0])
    return best[1] if best else None


def _segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> tuple[float, float]:
    delta = end - start
    denom = float(delta @ delta)
    ratio = float((point - start) @ delta / denom) if denom > 0 else 0.0
    foot = start + np.clip(ratio, 0, 1) * delta
    return _norm(point - foot), ratio


def _blocked(white: np.ndarray, target: np.ndarray, layout: list[_Ball]) -> bool:
    for ball in layout:
        distance, ratio = _segment_distance(ball.point, white, target)
        if 0.025 < ratio < 0.975 and distance < 0.86 * _BALL:
            if _norm(ball.point - white) > _BALL and _norm(ball.point - target) > _BALL:
                return True
    return False


def _rail_contacts(points: list[np.ndarray]) -> int:
    count = 0
    last = -3
    for i in range(1, len(points) - 1):
        before, point, after = points[i - 1 : i + 2]
        if i - last < 3:
            continue
        for axis, edge in enumerate((1.0, 0.5)):
            if min(abs(point[axis]), abs(edge - point[axis])) > 0.032:
                continue
            into = point[axis] - before[axis]
            away = after[axis] - point[axis]
            if into * away < 0 and min(abs(into), abs(away)) > 0.006:
                count += 1
                last = i
                break
    return count


def _travel(points: list[np.ndarray]) -> float:
    return sum(distance for a, b in zip(points, points[1:]) if (distance := _norm(b - a)) > 0.005)


def _target(
    cue: list[tuple[float, np.ndarray]],
    samples: list[_Sample],
    initial: list[_Ball],
    *,
    scoring_color: bool,
) -> tuple[_Ball, int, list[tuple[float, np.ndarray]], bool] | None:
    for i, ((before_t, before), (t, point)) in enumerate(zip(cue, cue[1:]), start=1):
        if t - cue[0][0] > 3 or t - before_t > 0.24:
            break
        if _norm(point - before) < 0.005:
            continue
        possible = sorted(
            (
                (distance, ball)
                for ball in initial
                if (distance := _segment_distance(ball.point, before, point)[0]) < 0.031
            ),
            key=lambda item: item[0],
        )
        for gap, ball in possible:
            after_contact = [sample for sample in samples if sample.t >= before_t - 0.008]
            if len(after_contact) < 3:
                continue
            track = _trace(after_contact, ball.color, ball.point, end_on_missing=True)
            early = [p for when, p in track if when <= t + 0.60]
            if any(_norm(p - ball.point) > 0.022 for p in early):
                return ball, i, track, False
            pocket_distance = float(np.min(np.linalg.norm(_POCKETS - ball.point, axis=1)))
            outcome = [s for s in after_contact if t + 0.24 <= s.t <= t + 0.70]
            limit = 0.060 if scoring_color else 0.039
            if (
                pocket_distance < limit
                and gap < 0.025
                and len(outcome) >= 3
                and not any(
                    _near(s.by_color(ball.color), ball.point, 0.015) is not None for s in outcome
                )
            ):
                # A hanging ball can vanish into the pocket in a single sample.
                return ball, i, track, True
    return None


def _last_motion(trace: list[tuple[float, np.ndarray]]) -> float:
    return max(
        (t for (_, before), (t, point) in zip(trace, trace[1:]) if _norm(point - before) > 0.004),
        default=trace[0][0],
    )


def _rolling_tail(samples: list[_Sample], strike: float) -> bool:
    """Require a settled white and a separate object already rolling at the saved time."""
    later = [s for s in samples if strike + 0.12 <= s.t <= strike + 0.90]
    around = [s for s in samples if strike - 0.57 <= s.t <= strike + 0.58]
    if len(later) < 6 or len(around) < 8 or not _resting(later, "white"):
        return False
    for ball in around[0].balls:
        if ball.color == "white":
            continue
        track = _trace(around, ball.color, ball.point, end_on_missing=True)
        before = [p for t, p in track if t <= strike - 0.04]
        after = [p for t, p in track if t >= strike + 0.04]
        if len(before) < 4 or len(after) < 4:
            continue
        first = before[-1] - before[0]
        second = after[-1] - after[0]
        if _norm(first) >= 0.018 and _norm(second) >= 0.018 and first @ second > 0:
            return True
    return False


def _scoring_color(shot: ShotRecord) -> str | None:
    confirmation = shot.evidence.get("pot_confirmation") or {}
    points = confirmation.get("points")
    confidence = confirmation.get("confidence")
    if (
        shot.pot_status == PotStatus.POT
        and type(points) is int
        and 1 <= points <= 7
        and isinstance(confidence, (int, float))
        and confidence >= 0.75
    ):
        return _OBJECT_COLORS[points - 1]
    return None


def _measure(
    samples: list[_Sample], strike: float, expected_color: str | None = None
) -> ShotVisual:
    setup = [s for s in samples if strike - 1.03 <= s.t <= strike - 0.42]
    whites = _resting(setup, "white")
    if not whites:
        if _rolling_tail(samples, strike):
            return ShotVisual(contact=False, quality=0.75, reasons=("object_already_rolling",))
        return ShotVisual()
    after = [s for s in samples if s.t >= setup[0].t]
    seeds = [seed for start in whites if (seed := _launch(after, start, strike)) is not None]
    if not seeds:
        # Stable cue coverage must straddle the nominal contact. Missing
        # observations or a ball already in motion leave contact unresolved.
        impact = [s for s in after if strike - 0.28 <= s.t <= strike + 0.65]
        if len(impact) >= 5 and any(
            sum(_near(s.by_color("white"), white, 0.012) is not None for s in impact)
            >= 0.85 * len(impact)
            for white in whites
        ):
            return ShotVisual(contact=False, quality=0.75, reasons=("cue_ball_stayed_still",))
        return ShotVisual()
    cue = max(
        (_trace(after, "white", seed[0][1], end_on_missing=True, seed=seed) for seed in seeds),
        key=lambda trace: (_norm(trace[min(10, len(trace) - 1)][1] - trace[0][1]), len(trace)),
    )
    cue_points = [p for _, p in cue]
    cue_cushions = _rail_contacts(cue_points)
    cue_travel = _travel(cue_points)
    initial = [_Ball(color, ball) for color in _OBJECT_COLORS for ball in _resting(setup, color)]
    targets = [ball for ball in initial if expected_color is None or ball.color == expected_color]
    target = _target(cue, samples, targets, scoring_color=expected_color is not None)
    if target is None:
        return ShotVisual(
            contact=True,
            quality=0.48,
            cue_travel=cue_travel,
            cue_cushions=cue_cushions,
            reasons=("visible_cue_launch",),
        )
    object_ball, impact, object_trace, fast_pocket = target
    object_points = [p for _, p in object_trace]
    object_start, object_end = object_points[0], object_points[-1]
    object_cushions = _rail_contacts(object_points)
    pocket = _POCKETS[np.argmin(np.linalg.norm(_POCKETS - object_end, axis=1))]
    pocket_distance = _norm(pocket - object_end)
    object_lost = samples[-1].t - object_trace[-1][0]
    pocketed = fast_pocket or (pocket_distance < 0.049 and object_lost > 0.26)
    approach_cushions = _rail_contacts(cue_points[: impact + 1])
    approach = (
        _travel(cue_points[: impact + 1])
        if approach_cushions
        else _norm(object_start - cue_points[0])
    )
    incoming = cue_points[impact - 1] - cue_points[max(0, impact - 4)]
    outgoing = next(
        (p - object_start for p in object_points if _norm(p - object_start) > 0.023),
        None,
    )
    if outgoing is None and fast_pocket and _norm(pocket - object_start) > 0.020:
        outgoing = pocket - object_start
    cut = None
    if outgoing is not None and _norm(incoming) > 0.006:
        cosine = float((incoming @ outgoing) / (_norm(incoming) * _norm(outgoing)))
        angle = degrees(acos(float(np.clip(cosine, -1, 1))))
        cut = angle if angle <= 89 else None

    # A ball beside a cushion can briefly merge with the rail. Recover a
    # sustained resting white on that same rail before classifying the leave.
    cue_end = cue_points[-1]
    cue_end_t = cue[-1][0]
    if samples[-1].t - cue_end_t > 0.35:
        for axis, edge in enumerate((1.0, 0.5)):
            rail = 0.0 if cue_end[axis] < edge / 2 else edge
            if abs(cue_end[axis] - rail) > 0.045:
                continue
            final_samples = [sample for sample in samples if sample.t >= samples[-1].t - 0.55]
            final_white = [
                p for p in _resting(final_samples, "white") if abs(p[axis] - rail) <= 0.064
            ]
            recovered = _near(final_white, cue_end, 0.13)
            if recovered is not None:
                cue_end, cue_end_t = recovered, final_samples[-1].t
                break

    last_t = min(cue_end_t, object_trace[-1][0] if not pocketed else cue_end_t)
    still = max(_last_motion(cue), _last_motion(object_trace))
    settled = still + 0.28 if last_t - still >= 0.24 else None
    final = [s for s in samples if last_t - 0.38 <= s.t <= last_t + 0.12]
    final_layout = [
        _Ball(color, ball)
        for color in ("red", "yellow", "green", "brown", "blue", "pink", "black")
        for ball in _resting(final, color)
    ]
    safety = (
        settled is not None
        and not pocketed
        and _norm(object_end - object_start) > 0.07
        and _blocked(cue_end, object_end, final_layout)
        and not _blocked(cue_points[0], object_start, initial)
    )
    escape = bool(approach_cushions and _blocked(cue_points[0], object_start, initial))
    reasons = []
    if approach >= 0.57:
        reasons.append("long_cue_to_ball")
    if cut is not None and 42 <= cut <= 82:
        reasons.append("thin_cut")
    if object_cushions and pocketed:
        reasons.append("cushion_pot")
    if cue_cushions >= 2:
        reasons.append("multi_cushion_cue_route")
    if safety:
        reasons.append("cue_ball_left_behind_blocker")
    if escape:
        reasons.append("cushion_escape")
    return ShotVisual(
        contact=True,
        quality=0.83,
        approach=approach,
        object_travel=_travel(object_points),
        cut_degrees=cut,
        cue_travel=cue_travel,
        cue_cushions=cue_cushions,
        object_cushions=object_cushions,
        pocketed=pocketed,
        safety=safety,
        escape=escape,
        settled_at=settled,
        reasons=tuple(reasons),
    )


def _sample(
    cap: cv2.VideoCapture, localizer: TableLocalizer, start: float, end: float, strike: float
) -> list[_Sample]:
    if not cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000):
        return []
    samples = []
    view = None
    next_sample = start
    previous_time = -1.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Use presentation timestamps where available. The frame clock supports
    # builds that return zero timestamps after each seek.
    offset = 0
    while cap.grab():
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t <= previous_time or (offset == 0 and t <= 0 and start > 0.10):
            t = start + offset / fps
        previous_time = t
        offset += 1
        if t > end + 0.05:
            break
        if t + 0.015 < next_sample:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        next_sample += 0.083 if t < strike + 4.0 else 0.16
        if view is None:
            view = _view(localizer, frame)
            if view is None:
                if t > strike - 0.42:
                    break
                continue
        detections = _balls(frame, view)
        if detections is None:
            if t > strike or samples:
                break
            view = None
        else:
            samples.append(_Sample(t, detections))
    return samples


def observe_shots(
    source: Path | str, shots: list[ShotRecord], *, duration: float
) -> dict[int, ShotVisual]:
    """Review each saved stroke up to its action or the next credible strike."""
    cap = open_capture(source, prefer_hwaccel=False)
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) <= 0:
        cap.release()
        raise ValueError("Could not read the saved match video for Best Shots")
    localizer = TableLocalizer(Config({"device": "cpu"}))
    ordered = sorted(shots, key=lambda shot: shot.cue_strike)
    observed = {}
    try:
        for index in range(len(ordered) - 1, -1, -1):
            shot = ordered[index]
            strike = shot.cue_strike
            end = min(duration, strike + 11.4, max(strike + 5.0, shot.clip_end + 8.0))
            for next_index in range(index + 1, len(ordered)):
                following = ordered[next_index]
                following_t = following.cue_strike
                if following_t > end:
                    break
                # Near-duplicates with no measured cue displacement must not
                # hide the outcome of the actual stroke immediately before them.
                displacement = following.evidence.get("cue_displacement_diameters")
                if observed[following.shot_id].contact is False or (
                    isinstance(displacement, (float, int)) and displacement < 0.9
                ):
                    continue
                end = min(end, max(strike + 1.25, following_t - 0.42))
                break
            samples = _sample(cap, localizer, max(0.0, strike - 1.08), end, strike)
            observed[shot.shot_id] = _measure(samples, strike, _scoring_color(shot))
    finally:
        cap.release()
    return {shot.shot_id: observed[shot.shot_id] for shot in ordered}
