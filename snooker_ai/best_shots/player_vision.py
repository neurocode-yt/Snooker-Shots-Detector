"""Find the shooter next to the cue line and learn the players' visible contrast."""

from collections.abc import Mapping
from pathlib import Path

import cv2
import numpy as np

from snooker_ai.best_shots import vision
from snooker_ai.best_shots.shortlist import shorts_exclusion
from snooker_ai.config import Config
from snooker_ai.table_detection.localizer import TableLocalizer
from snooker_ai.types import AnalysisResult, CameraViewType, PotStatus
from snooker_ai.utils.video import open_capture

_TABLE_CORNER_POINTS = np.float32([[(0, 0), (1, 0), (1, 0.5), (0, 0.5)]])
_RAIL_PADDING = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def _frame(cap: cv2.VideoCapture, seconds: float) -> np.ndarray | None:
    if not cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000):
        return None
    found, frame = cap.read()
    return frame if found else None


def _cue_ray(
    cap: cv2.VideoCapture, localizer: TableLocalizer, strike: float, duration: float
) -> tuple[np.ndarray, np.ndarray] | None:
    samples = vision._sample(cap, localizer, strike - 1.08, min(strike + 1.30, duration), strike)
    setup = [sample for sample in samples if strike - 1.04 <= sample.t <= strike - 0.42]
    seeds = [
        seed
        for white in vision._resting(setup, "white")
        if (seed := vision._launch(samples, white, strike)) is not None
    ]
    if not seeds:
        return None
    traces = [
        vision._trace(samples, "white", seed[0][1], end_on_missing=True, seed=seed)
        for seed in seeds
    ]
    strongest = max(
        traces, key=lambda trace: vision._norm(trace[min(10, len(trace) - 1)][1] - trace[0][1])
    )
    origin, downstream = strongest[0][1], strongest[2][1]
    backwards = origin - downstream
    backwards /= np.linalg.norm(backwards)
    # Intersect behind the white with the table boundary, then continue a
    # short distance off the rail to the side where the shooter is standing.
    gaps = np.where(backwards > 0, [1.0, 0.5] - origin, -origin)
    offsets = np.divide(gaps, backwards, out=np.full(2, np.inf), where=np.abs(backwards) > 1e-9)
    rail = origin + max(0, float(min(offsets))) * backwards
    return rail, rail + 0.12 * backwards


def _clothing_contrast(
    cap: cv2.VideoCapture, localizer: TableLocalizer, strike: float, duration: float
) -> float | None:
    lead_in = _frame(cap, strike - 0.58)
    follow_through = _frame(cap, min(strike + 2.15, duration - 0.055))
    if lead_in is None or follow_through is None or lead_in.shape != follow_through.shape:
        return None
    before = vision._view(localizer, lead_in)
    after = vision._view(localizer, follow_through)
    if before is None or after is None:
        return None
    scale = np.float32(vision._LENGTH)
    transform = np.linalg.inv(before.transform)
    corners = cv2.perspectiveTransform(_TABLE_CORNER_POINTS * scale, transform)[0]
    later = cv2.perspectiveTransform(_TABLE_CORNER_POINTS * scale, np.linalg.inv(after.transform))[
        0
    ]
    height, width = lead_in.shape[:2]
    if np.max(np.linalg.norm(corners - later, axis=1)) > 0.026 * height:
        return None
    ray = _cue_ray(cap, localizer, strike, duration)
    if ray is None:
        return None
    rail, body = cv2.perspectiveTransform(np.float32([ray]) * scale, transform)[0].astype(int)
    patch = cv2.line(np.zeros((height, width), np.uint8), rail, body, 255, round(0.15 * height))
    cloth = cv2.fillConvexPoly(np.zeros_like(patch), corners.astype(np.int32), 255)
    outside = cv2.dilate(cloth, _RAIL_PADDING) == 0
    movement = np.max(cv2.absdiff(lead_in, follow_through), axis=2) > 28
    region = (patch > 0) & outside & movement
    if np.count_nonzero(region) < max(110, 0.00043 * height * width):
        return None
    _, saturation, value = cv2.cvtColor(lead_in, cv2.COLOR_BGR2HSV)[region].T
    # Neutral light sleeves and well-lit colored waistcoats both distinguish
    # an outfit from a dark shirt. Learn which side in this match wears which.
    bright = ((saturation < 65) & (value > 173)) | ((saturation >= 65) & (value > 123))
    return float(np.mean(bright))


def _contrast_threshold(anchors: dict[int, list[float]]) -> tuple[int, float, float] | None:
    if min(len(anchors[0]), len(anchors[1])) < 4:
        return None
    light_side = max(anchors, key=lambda side: np.median(anchors[side]))
    dark_edge = np.quantile(anchors[1 - light_side], 0.75)
    light_edge = np.quantile(anchors[light_side], 0.25)
    if light_edge - dark_edge < 0.13:
        return None
    midpoint = (dark_edge + light_edge) / 2
    uncertainty = max(0.023, 0.14 * (light_edge - dark_edge))
    return light_side, float(midpoint - uncertainty), float(midpoint + uncertainty)


def observe_player_sides(
    result: AnalysisResult,
    shot_ids: set[int],
    known: Mapping[int, int],
    source: str | Path | None,
) -> dict[int, int]:
    duration = result.metadata.duration or result.original_duration
    wide = [
        shot
        for shot in result.shots
        if CameraViewType.MAIN_TABLE.value in shot.camera_views
        and shorts_exclusion(shot, duration) is None
        and shot.cue_strike >= 1.08
    ]
    pending = [shot for shot in wide if shot.shot_id in shot_ids and shot.shot_id not in known]
    if not pending:
        return {}
    anchors = {}
    for side in (0, 1):
        confirmed = [shot for shot in wide if known.get(shot.shot_id) == side]
        pots = [shot for shot in confirmed if shot.pot_status is PotStatus.POT]
        # An All Shots version can reuse score-confirmed identities from a
        # sibling version without having its own pot labels.
        anchors[side] = sorted(
            pots if len(pots) >= 10 else confirmed, key=lambda shot: shot.cue_strike
        )
    if min(len(anchors[0]), len(anchors[1])) < 4:
        return {}
    if source is None:
        proxy = Path(result.proxy_path) if result.proxy_path else None
        source = proxy if proxy is not None and proxy.is_file() else result.source_path
    cap = open_capture(source, prefer_hwaccel=False)
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) <= 0:
            return {}
        localizer = TableLocalizer(Config({"device": "cpu"}))
        observed_anchors = {
            side: [
                value
                for index in np.linspace(0, len(shots) - 1, min(10, len(shots)), dtype=int)
                if (value := _clothing_contrast(cap, localizer, shots[index].cue_strike, duration))
                is not None
            ]
            for side, shots in anchors.items()
        }
        threshold = _contrast_threshold(observed_anchors)
        if threshold is None:
            return {}
        light_side, dark_limit, light_limit = threshold
        observed = {}
        for shot in pending:
            contrast = _clothing_contrast(cap, localizer, shot.cue_strike, duration)
            if contrast is not None and contrast <= dark_limit:
                observed[shot.shot_id] = 1 - light_side
            elif contrast is not None and contrast >= light_limit:
                observed[shot.shot_id] = light_side
        return observed
    finally:
        cap.release()
