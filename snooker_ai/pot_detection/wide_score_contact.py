"""Recover scored strokes when a wide view's cue-ball track changes identity."""

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from snooker_ai.types import CameraViewType, StrikeCandidate
from snooker_ai.utils.video import open_capture
from snooker_ai.utils.work_control import check_pause


@dataclass
class _Ball:
    xy: np.ndarray
    diameter: float


@dataclass
class _Track:
    ball: _Ball
    last_time: float
    rest: deque = field(default_factory=lambda: deque(maxlen=10))
    roll: list = field(default_factory=list)


def _observations(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    cloth = cv2.inRange(hsv, (35, 65, 60), (94, 255, 255))
    white = cv2.inRange(hsv, (0, 0, 155), (179, 100, 255))
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    balls = []
    scale = image.shape[1] / 1280
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        diameter = (width + height) / 2
        area = cv2.contourArea(contour)
        if (not 6 * scale <= diameter <= 24 * scale or not .52 <= width / height <= 1.9
                or area < .43 * width * height):
            continue
        margin = round(diameter)
        patch = cloth[max(0, y-margin):y+height+margin, max(0, x-margin):x+width+margin]
        if cv2.countNonZero(patch) < .48 * patch.size:
            continue
        moments = cv2.moments(contour)
        cx, cy = (moments["m10"] / area, moments["m01"] / area)
        r = max(1, round(diameter * .20))
        u, v = round(cx), round(cy)
        core = hsv[max(0, v-r):v+r+1, max(0, u-r):u+r+1]
        if np.mean((core[:, :, 1] <= 55) & (core[:, :, 2] >= 216)) < .55:
            continue
        balls.append(_Ball(np.array((cx, cy)), diameter))
    return balls


class _WideLaunch:
    def __init__(self):
        self.tracks = []

    def observe(self, t, image):
        balls = _observations(image)
        kept, used, launches = [], set(), []
        for track in self.tracks:
            anchor = np.median([sample.xy for _, sample in track.rest], axis=0)
            diameter = float(np.median([sample.diameter for _, sample in track.rest]))
            armed = (len(track.rest) >= 6 and track.rest[-1][0] - track.rest[0][0] >= .19
                     and max(np.linalg.norm(sample.xy - anchor) for _, sample in track.rest)
                     <= .14 * diameter)
            elapsed = t - track.last_time
            # The bridge can merge with the white shortly before the stroke.
            # Allow a short interruption only after measuring a quiet sphere.
            if not 0 < elapsed <= (.26 if armed and not track.roll else .061):
                continue
            options = [(float(np.linalg.norm(ball.xy-track.ball.xy)), i, ball)
                       for i, ball in enumerate(balls) if i not in used
                       and .55 <= ball.diameter/diameter <= 1.65]
            distance, i, ball = min(options, default=(float("inf"), -1, None))
            if distance > diameter * (min(2.8, 37 * elapsed) if armed else .23):
                if armed:
                    kept.append(track)
                continue
            used.add(i)
            track.ball, track.last_time = ball, t
            if armed and (track.roll or np.linalg.norm(ball.xy-anchor) >= .23 * diameter):
                track.roll.append((t, ball.xy))
                points = np.vstack((anchor, [xy for _, xy in track.roll]))
                net = float(np.linalg.norm(points[-1]-anchor))
                path = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                if t - track.roll[0][0] > .32 or net < .88 * path:
                    continue
                if (len(track.roll) >= 4 and t-track.roll[0][0] >= .11
                        and net >= 1.65 * diameter
                        and all(np.linalg.norm(other.xy-anchor) > .4 * diameter for other in balls)):
                    launches.append((track.rest[-1][0], track.roll[0][0], t, net/diameter))
                    continue
            else:
                track.rest.append((t, ball))
            kept.append(track)
        kept.extend(_Track(ball, t, deque([(t, ball)], maxlen=10))
                    for i, ball in enumerate(balls) if i not in used)
        self.tracks = kept
        return launches


def scoring_wide_contact(source, proposal, features):
    """Require same-view source-pixel rest, launch and continuous roll."""
    if (proposal.evidence.get("score_wide_view_check", 0) < .5
            or proposal.evidence.get("score_assisted_proposal", 0) < .5
            or not 1 <= proposal.evidence.get("score_delta", 0) <= 7):
        return None
    lower, upper = proposal.uncertainty_start, proposal.uncertainty_end
    rows = sorted((f for f in features if lower <= f.t <= upper and f.observation_fps >= 20),
                  key=lambda f: f.t)
    if not rows:
        return None
    times = [f.t for f in rows]
    cap = open_capture(source)
    launches = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps < 20 or not cap.set(cv2.CAP_PROP_POS_MSEC, lower * 1000):
            return None
        sample_step = max(1, round(fps/25))
        tracker = _WideLaunch()
        previous = None
        for index in range(round((upper-lower+.25)*fps) + 1):
            check_pause()
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not np.isfinite(t) or t > upper:
                break
            if t < lower or index % sample_step:
                continue
            at = bisect_left(times, t)
            row = min(rows[max(0, at-1):at+1], key=lambda f: abs(f.t-t))
            if (abs(row.t-t) > .032 or not row.observation_valid or not row.match_context_valid
                    or row.broadcast_replay or row.table_handling or row.rack_idle
                    or row.view_type != CameraViewType.MAIN_TABLE or row.scene_cut_score >= .42
                    or row.camera_motion_magnitude > 1.5):
                tracker.tracks.clear()
                previous = None
                continue
            if previous is None or previous.camera_scene_id != row.camera_scene_id:
                tracker.tracks.clear()
            previous = row
            ok, image = cap.retrieve()
            if not ok:
                break
            launches.extend(tracker.observe(t, image))
    finally:
        cap.release()
    if not launches or launches[-1][1] - launches[0][1] > .25:
        return None
    rest, onset, confirmed, travel = max(launches, key=lambda item: item[3])
    return StrikeCandidate(
        timestamp=onset, confidence=.77, uncertainty_start=rest, uncertainty_end=onset,
        camera_view=CameraViewType.MAIN_TABLE,
        evidence={**proposal.evidence, "score_supported_object_launch": 1.,
                  "native_scoring_wide_launch": 1., "contact_time_upper_bound": 1.,
                  "wide_launch_rest_time": rest, "wide_launch_travel_diameters": travel,
                  "object_launch_confirmation_time": confirmed},
    )
