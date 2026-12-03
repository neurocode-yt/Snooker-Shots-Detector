"""Check for a visible cue-ball departure in tight, score-confirmed footage.

The close-up check has no table-space geometry. It provides visibility evidence
only and uses a separate short camera run from the full-table analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from snooker_ai.scene_detection.detector import SceneDetector
from snooker_ai.types import ShotRecord
from snooker_ai.utils.video import open_capture


@dataclass(frozen=True)
class _Ball:
    xy: np.ndarray
    diameter: float


@dataclass(frozen=True)
class _Sample:
    time: float
    balls: list[_Ball]


def _cue_candidates(frame: np.ndarray, offset: np.ndarray) -> list[_Ball]:
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    cloth = cv2.inRange(hsv, (35, 65, 40), (100, 255, 255))
    height, width = cloth.shape
    if cv2.countNonZero(cloth) < 0.07 * height * width:
        return []
    # White often looks ivory on a green table under warm broadcast lighting.
    masks = (
        cv2.inRange(hsv, (0, 0, 152), (180, 96, 255)),
        cv2.inRange(hsv, (17, 27, 120), (44, 215, 255)),
    )
    candidates: list[_Ball] = []
    angles = np.arange(12) * (np.pi / 6)
    for pixels in masks:
        contours, _ = cv2.findContours(pixels, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if not 24 <= area <= 0.008 * height * width:
                continue
            perimeter = cv2.arcLength(contour, True)
            x, y, w, h = cv2.boundingRect(contour)
            if not perimeter or 4 * np.pi * area / perimeter**2 < 0.53:
                continue
            if not 0.55 <= w / h <= 1.7:
                continue
            center = np.array([x + w / 2, y + h / 2])
            ring_x = np.rint(center[0] + 0.73 * w * np.cos(angles)).astype(int)
            ring_y = np.rint(center[1] + 0.73 * h * np.sin(angles)).astype(int)
            valid = (0 <= ring_x) & (ring_x < width) & (0 <= ring_y) & (ring_y < height)
            if np.count_nonzero(cloth[ring_y[valid], ring_x[valid]]) < 5:
                continue
            diameter = (w + h) / 2
            stabilized = center - offset
            if any(
                np.linalg.norm(candidate.xy - stabilized) < 0.35 * diameter
                for candidate in candidates
            ):
                continue
            candidates.append(_Ball(stabilized, diameter))
    return candidates


def _record_runs(
    capture: cv2.VideoCapture, strike: float, fps: float, duration: float
) -> list[list[_Sample]]:
    first = max(0, int((strike - 0.85) * fps))
    last = min(math.ceil(duration * fps), math.ceil((strike + 0.86) * fps))
    if last <= first or not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
        return []
    interval = max(1, round(fps / 15))
    runs: list[list[_Sample]] = [[]]
    previous = None
    offset = np.zeros(2)
    window = cv2.createHanningWindow((160, 90), cv2.CV_32F)
    for index in range(first, last):
        if not capture.grab():
            break
        if (index - first) % interval:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            break
        time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(time) or time < 0 or abs(time - index / fps) > 0.4:
            time = index / fps
        scale = min(1.0, 640 / frame.shape[1])
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        if previous is not None:
            cut = SceneDetector.structural_cut_score(previous, small)
            (dx, dy), response = cv2.phaseCorrelate(
                previous.astype(np.float32), small.astype(np.float32), window
            )
            if cut or not math.isfinite(dx + dy) or response < 0.16 or math.hypot(dx, dy) > 4:
                runs.append([])
                offset = np.zeros(2)
            else:
                offset += (dx * frame.shape[1] / 160, dy * frame.shape[0] / 90)
        previous = small
        runs[-1].append(_Sample(time, _cue_candidates(frame, offset)))
    return runs


def _closest(sample: _Sample, origin: _Ball, reach: float) -> _Ball | None:
    options = [
        ball
        for ball in sample.balls
        if 0.62 <= ball.diameter / origin.diameter <= 1.55
        and np.linalg.norm(ball.xy - origin.xy) <= reach * origin.diameter
    ]
    return min(options, key=lambda ball: np.linalg.norm(ball.xy - origin.xy), default=None)


def _motion_quality(run: list[_Sample], strike: float) -> float:
    best = 0.0
    for i, sample in enumerate(run):
        if not strike - 0.47 <= sample.time <= strike + 0.26:
            continue
        earlier = [row for row in run[:i] if sample.time - row.time <= 0.35 + 1e-6]
        future = [row for row in run[i + 1 :] if row.time - sample.time <= 0.53]
        for origin in sample.balls:
            rest = [
                (row.time, ball.xy)
                for row in earlier
                if (ball := _closest(row, origin, 0.35)) is not None
            ]
            if len(rest) < 2 or sample.time - rest[0][0] < 0.16:
                continue
            start = np.median([xy for _, xy in rest] + [origin.xy], axis=0)
            if max(np.linalg.norm(xy - start) for _, xy in rest) > 0.28 * origin.diameter:
                continue
            path = [origin.xy]
            previous = origin
            for row in future:
                ball = _closest(row, previous, 3.8)
                if ball is None:
                    continue
                path.append(ball.xy)
                previous = ball
                if len(path) < 3:
                    continue
                travel = np.linalg.norm(path[-1] - start)
                steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
                total = steps.sum() + np.linalg.norm(path[0] - start)
                initial = max(np.linalg.norm(p - start) for p in path[:3])
                if (
                    total <= 0
                    or travel < 0.88 * origin.diameter
                    or initial < 0.35 * origin.diameter
                    or travel / total < 0.65
                ):
                    continue
                # A fast ball can leave the view after one large step. Do
                # not treat another already-present pale object as that step.
                if np.count_nonzero(steps > 0.14 * origin.diameter) < 2 and any(
                    _closest(row, ball, 0.35) is not None for row in earlier
                ):
                    continue
                best = max(best, min(1.0, 0.59 + 0.12 * travel / origin.diameter))
    return best


def observe_closeups(
    source: str | Path, shots: list[ShotRecord], *, duration: float
) -> dict[int, float]:
    """Return visibility quality for score-backed candidates with tight views."""
    if not shots:
        return {}
    capture = open_capture(source)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not capture.isOpened() or not math.isfinite(fps) or fps < 12:
            return {}
        observed = {}
        for shot in sorted(shots, key=lambda item: item.cue_strike):
            runs = _record_runs(capture, shot.cue_strike, fps, duration)
            quality = max((_motion_quality(run, shot.cue_strike) for run in runs), default=0.0)
            if quality:
                observed[shot.shot_id] = quality
        return observed
    finally:
        capture.release()
