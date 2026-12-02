"""Recover live contacts hidden by a brief change of camera."""

from bisect import bisect_left, bisect_right
from contextlib import ExitStack

import cv2
import numpy as np

from snooker_ai.types import CameraViewType, StrikeCandidate
from snooker_ai.utils.video import open_capture
from snooker_ai.utils.work_control import check_pause

_MAIN = CameraViewType.MAIN_TABLE
_CLOSEUPS = {CameraViewType.BALL_CLOSEUP, CameraViewType.PLAYER_CLOSEUP}


def _live(frame):
    return (
        frame.match_context_valid
        and not frame.broadcast_replay
        and not frame.table_handling
        and not frame.rack_idle
    )


def _measured(frame):
    return (
        frame.observation_valid
        and frame.observation_fps >= 20
        and _live(frame)
        and frame.table_full_view
        and frame.view_type is _MAIN
        and frame.camera_motion_magnitude <= 1.5
        and frame.cue_ball_quality
        and frame.cue_ball_track_confidence >= 0.75
        and frame.cue_ball_x is not None
        and frame.cue_ball_y is not None
    )


def _track(frames):
    if not (frames and all(_measured(frame) for frame in frames)):
        return None
    if any(
        a.camera_scene_id != b.camera_scene_id or not 0 < b.t - a.t <= 0.069
        for a, b in zip(frames, frames[1:])
    ):
        return None
    return np.array([(frame.cue_ball_x, frame.cue_ball_y) for frame in frames])


def _layout_matches(before, after):
    # Compare the fixed overhead view and require three independently measured
    # coloured anchors to survive the insert. The white is allowed to move.
    if len(before.ball_layout_signature) != 14 or len(after.ball_layout_signature) != 14:
        return False
    prior = np.array(before.ball_layout_signature[2:]).reshape(-1, 2)
    current = np.array(after.ball_layout_signature[2:]).reshape(-1, 2)
    visible = (prior >= 0).all(axis=1) & (current >= 0).all(axis=1)
    return np.count_nonzero(np.linalg.norm(prior[visible] - current[visible], axis=1) <= 0.025) >= 3


def recover_cut_contacts(features, shots, source=None):
    """Recover a measured launch at either edge of a live camera change."""
    with ExitStack() as stack:
        capture = None

        def check_departure(lo, hi):
            nonlocal capture
            if source is None:
                return None
            if capture is None:
                capture = open_capture(source)
                stack.callback(capture.release)
            fps = capture.get(cv2.CAP_PROP_FPS)
            return _departure(capture, lo, hi, fps) if capture.isOpened() and fps >= 20 else None

        recovered = _recover(features, shots, check_departure)
    seen = [shot.cue_strike for shot in shots if not shot.possible_replay]
    seen.extend(contact.timestamp for contact in recovered)
    return recovered + recover_near_cut_launches(features, seen)


def _white_position(frame, confidence=.74):
    if (
        frame.view_type in {_MAIN, CameraViewType.BALL_CLOSEUP, CameraViewType.OTHER}
        and frame.cue_ball_quality
        and frame.cue_ball_track_confidence >= confidence
        and frame.cue_ball_x is not None
        and frame.cue_ball_y is not None
        and np.isfinite([frame.cue_ball_x, frame.cue_ball_y]).all()
    ):
        return np.array([frame.cue_ball_x, frame.cue_ball_y])
    return None


def _near_tip(frame):
    return (
        frame.cue_tip_visible
        and frame.cue_contact_score >= .45
        and 0 < frame.cue_tip_distance_to_ball <= 1.35 * frame.ball_diameter_px
    )


def _same_view(first, second):
    return (first.camera_scene_id == second.camera_scene_id
            and first.view_type == second.view_type)


def recover_near_cut_launches(features, seen=(), *, score_closeup=False):
    """Measure a short white-ball launch in one camera near a tracker reset.

    A dissolve can leave only one or two quiet images in the new view. A
    single quiet image needs independent rest in the outgoing view. All
    displacement is measured within the new view, including reacquisition
    after a few motion-blurred images. A cut or cue movement alone is not proof.
    In an independently confirmed score gap, a settled close-up can supply the
    same proof away from a cut when four quiet observations establish rest.
    """
    rows = [frame for frame in features if frame.observation_fps >= 20]
    cuts = [frame.t for frame in rows if frame.scene_cut_score >= .38]
    if not cuts and not score_closeup:
        return []
    seen = sorted(seen)
    times = [frame.t for frame in rows]
    recovered = []
    for i, anchor in enumerate(rows):
        edge = bisect_left(cuts, anchor.t - .65)
        near_cut = edge < len(cuts) and cuts[edge] <= anchor.t + .22
        if not near_cut and not (score_closeup and anchor.view_type == CameraViewType.BALL_CLOSEUP):
            continue
        near = bisect_left(seen, anchor.t - 1.0)
        if near < len(seen) and seen[near] <= anchor.t + 1.0:
            continue
        if not (_live(anchor) and anchor.camera_motion_magnitude <= 1.0
                and anchor.view_type in {_MAIN, CameraViewType.BALL_CLOSEUP}
                and (anchor.cue_ball_stable_normalized_speed or 0) <= 2.0):
            continue
        origin = _white_position(anchor)
        diameter = anchor.ball_diameter_px
        if origin is None or not 6 <= diameter <= 80:
            continue
        reset = not anchor.observation_valid
        if reset and anchor.scene_cut_score < .38:
            continue

        pre = rows[bisect_left(times, anchor.t - .34):i]
        rest = _quiet_cut_history(pre, anchor, origin, diameter)
        if not near_cut and (reset or len(rest) < 4):
            continue
        outgoing = []
        if reset or not rest:
            outgoing = _outgoing_cut_rest(pre, anchor)
            if not outgoing:
                continue

        roll = []
        for frame in rows[i + 1:bisect_right(times, anchor.t + .38)]:
            previous = roll[-1][0] if roll else anchor
            if (frame.camera_scene_id != anchor.camera_scene_id or not _live(frame)
                    or frame.view_type not in {_MAIN, CameraViewType.BALL_CLOSEUP}
                    or not frame.observation_valid or frame.scene_cut_score >= .38
                    or frame.camera_motion_magnitude > 1.0):
                break
            if not 0 < frame.t - previous.t <= (.20 + 1e-6 if not roll else .125):
                break
            # A view label can settle a few frames after the scene has already
            # changed. The scene ID and measured trajectory still have to agree.
            xy = _white_position(frame, .68 if frame.view_type != anchor.view_type else .74)
            if xy is None:
                continue
            roll.append((frame, xy))
            if len(roll) == 3:
                break
        if len(roll) != 3 or sum(frame.cue_ball_track_confidence >= .74 for frame, _ in roll) < 2:
            continue
        first, last = roll[0][0], roll[-1][0]
        if not any(_near_tip(frame) for frame in outgoing + rest[-4:] + [anchor, first]):
            continue
        points = np.asarray([origin, *(xy for _, xy in roll)])
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        cadence = np.diff([anchor.t, *(frame.t for frame, _ in roll)]) * anchor.observation_fps
        speeds = steps / (cadence * diameter)
        travel = float(np.linalg.norm(points[-1] - points[0]))
        direction = travel / max(float(sum(steps)), 1e-6)
        if (steps[0] < .28 * diameter or min(speeds) < .12 or max(speeds) > 3.4
                or travel < 1.2 * diameter or direction < .96
                or not .055 <= last.t - first.t <= .20 + 1e-6):
            continue
        lower = anchor.t
        if reset:
            lower = max(outgoing[-1].t, anchor.t - .12)
        timestamp = (lower + first.t) / 2
        recovered.append(StrikeCandidate(
            timestamp=timestamp, confidence=.79, camera_view=anchor.view_type,
            uncertainty_start=lower, uncertainty_end=first.t,
            evidence={
                'native_cut_launch' if near_cut else 'native_score_closeup_launch': 1.,
                'cue_ball_motion_confirmed': 1.,
                'contact_time_upper_bound': 1.,
                'refined_ball_motion_start': first.t,
                'cut_launch_samples': float(len(roll)),
                'cut_launch_travel_diameters': travel / diameter,
                'cut_launch_direction_consistency': direction,
            },
        ))
        seen.insert(bisect_right(seen, timestamp), timestamp)
    return recovered


def _quiet_cut_history(pre, anchor, origin, diameter):
    rest = []
    next_t = anchor.t
    for frame in reversed(pre):
        if (not _same_view(anchor, frame) or not _live(frame)
                or not frame.observation_valid or frame.scene_cut_score >= .38
                or frame.camera_motion_magnitude > 1.0 or not 0 < next_t - frame.t <= .065):
            break
        xy = _white_position(frame)
        if xy is None or np.linalg.norm(xy - origin) > .22 * diameter:
            break
        rest.append(frame)
        next_t = frame.t
    return rest[::-1]


def _outgoing_cut_rest(pre, anchor):
    # The two views may have different ball sizes and pixel positions. Check
    # only for rest within the outgoing view, never across the boundary.
    if not pre or not any(f.scene_cut_score >= .38 for f in [*pre, anchor][-5:]):
        return []
    end = next((i for i in range(len(pre) - 1, -1, -1)
                if not _same_view(anchor, pre[i]) and _live(pre[i]) and pre[i].observation_valid
                and pre[i].scene_cut_score < .38 and pre[i].camera_motion_magnitude <= 1.0
                and _white_position(pre[i]) is not None), None)
    if (end is None or end < 3 or anchor.t - pre[end].t > .24
            or not all(_live(frame) for frame in pre[end:])):
        return []
    old = pre[end]
    if not 6 <= old.ball_diameter_px <= 80:
        return []
    rest = _quiet_cut_history(pre[:end], old, _white_position(old), old.ball_diameter_px)
    return [*rest, old] if len(rest) >= 3 else []


def _recover(features, shots, check_departure):
    seen = sorted(shot.cue_strike for shot in shots if not shot.possible_replay)
    times = [frame.t for frame in features]
    last_main = None
    recovered = []
    for i, frame in enumerate(features):
        if frame.view_type is not _MAIN:
            continue
        previous_main = last_main
        last_main = i
        if not i or previous_main is None or previous_main == i - 1:
            continue
        old = features[previous_main]
        if (
            frame.camera_scene_id == old.camera_scene_id
            or not 0.30 <= frame.t - old.t <= 6
            or bisect_left(seen, frame.t + 1.4) > bisect_right(seen, old.t - 0.35)
        ):
            continue
        insert = features[previous_main + 1 : i]
        if (
            not all(_live(sample) and sample.view_type in _CLOSEUPS for sample in insert)
            or insert[-1].t - insert[0].t < 0.24
        ):
            continue
        origin = None
        for end in range(previous_main + 1, max(5, previous_main - 5), -1):
            rest = _track(features[end - 6 : end])
            if rest is not None and np.max(np.ptp(rest, axis=0)) <= 0.14 * old.ball_diameter_px:
                origin = np.median(rest, axis=0)
                break
        if origin is None:
            continue

        departure_checked = False
        has_address = sum(f.cue_tip_visible for f in insert[-12:]) >= 3
        before = features[bisect_left(times, old.t - 0.40) : previous_main + 1]
        for start in range(i, bisect_right(times, frame.t + 0.16)):
            post = features[start : start + 6]
            path = _track(post)
            if path is None or len(path) != 6 or post[0].camera_scene_id != frame.camera_scene_id:
                continue
            start_frame = post[0]
            diameter = start_frame.cue_ball_image_diameter_px or start_frame.ball_diameter_px
            if diameter <= 0:
                continue
            vector = path[-1] - path[0]
            travel = float(np.linalg.norm(vector))
            steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
            if (
                travel < 0.65 * diameter
                or min(steps) < 0.07 * diameter
                or travel < 0.94 * sum(steps)
            ):
                continue
            direction = vector / travel
            offset = path[0] - origin
            along = float(offset @ direction)
            distance = float(np.linalg.norm(offset - along * direction))
            elapsed = max(0.0, along) / travel * (post[-1].t - start_frame.t)
            after = features[start : bisect_right(times, start_frame.t + 0.30)]
            same_layout = any(
                _layout_matches(a, b)
                for a in before
                if _live(a) and a.camera_scene_id == old.camera_scene_id
                for b in after
                if _live(b) and b.camera_scene_id == frame.camera_scene_id
            )
            projected = (
                travel >= 1.2 * diameter
                and min(steps) >= 0.13 * diameter
                and travel >= 0.97 * sum(steps)
                and max(steps) <= 3 * min(steps)
                and distance <= 0.42 * diameter
                and along >= -0.24 * diameter
                and elapsed <= 0.45
                and (same_layout or has_address)
            )
            departure = None
            if not projected:
                # After an object-ball collision the returned trajectory
                # points elsewhere. Require visible departure on the cloth in
                # the close-up and verify the return has the same table layout.
                if departure_checked or not same_layout or np.linalg.norm(offset) < 0.8 * diameter:
                    continue
                departure_checked = True
                departure = check_departure(max(insert[0].t + 0.32, frame.t - 1.35), insert[-1].t)
                if departure is None:
                    continue
            upper = departure if departure is not None else start_frame.t
            timestamp = departure if departure is not None else max(insert[0].t, upper - elapsed)
            contact = StrikeCandidate(
                timestamp=timestamp,
                confidence=0.81,
                camera_view=frame.view_type,
                uncertainty_start=max(old.t, timestamp - 0.16),
                uncertainty_end=upper,
                evidence={
                    "camera_return_launch": 1.0,
                    "camera_return_rest_samples": 6.0,
                    "camera_return_post_samples": 6.0,
                    "camera_return_travel_diameters": travel / diameter,
                    "camera_return_projection_error_diameters": distance / diameter,
                    "camera_return_visible_departure": float(departure is not None),
                    "contact_time_upper_bound": 1.0,
                    "cue_ball_motion_confirmed": 1.0,
                    "refined_ball_motion_start": upper,
                },
            )
            recovered.append(contact)
            seen.insert(bisect_right(seen, timestamp), timestamp)
            break
    return recovered


def cloth_masks(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return (
        cv2.inRange(hsv, (35, 65, 32), (92, 255, 255)),
        cv2.inRange(hsv, (0, 0, 132), (179, 125, 255)),
    )


def departed_ball(history, current_cloth):
    """Find a stationary, ball-sized pale patch that the stroke cleared to cloth."""
    first, middle, last = history
    cloth, pale = last
    if cv2.countNonZero(cv2.bitwise_xor(cloth, current_cloth)) > 0.055 * cloth.size:
        return None
    stable = cv2.bitwise_and(first[1], middle[1])
    stable &= pale
    contours, _ = cv2.findContours(stable, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (5 <= w <= 88 and 5 <= h <= 56 and 0.35 <= w / h <= 5):
            continue
        size = min(w, h)
        if x < size or y < size or x + w + size >= cloth.shape[1] or y + h + size >= cloth.shape[0]:
            continue
        region = np.s_[y - size : y + h + size, x - size : x + w + size]
        if cv2.countNonZero(cloth[region]) < 0.37 * cloth[region].size:
            continue
        # A cue touching the ball can extend the outline. Locate its disk core.
        core = cv2.copyMakeBorder(stable[y : y + h, x : x + w], 1, 1, 1, 1, cv2.BORDER_CONSTANT)
        dist = cv2.distanceTransform(core, cv2.DIST_L2, 3)
        _, radius, _, (u, v) = cv2.minMaxLoc(dist)
        if not 2.4 <= radius <= 24 or 2 * radius < 0.57 * size:
            continue
        cx, cy = x + u - 1, y + v - 1
        rad = max(2, round(0.60 * radius))
        center = np.s_[cy - rad : cy + rad + 1, cx - rad : cx + rad + 1]
        cleared = cv2.countNonZero(current_cloth[center]) / current_cloth[center].size
        if cleared >= 0.56:
            return cx, cy, round(2 * radius, 1)
    return None


def _departure(capture, lower, upper, fps):
    # Decode only the brief insert preceding a measured roll. The first frame
    # used for each pale mask predates the departure by about a quarter-second.
    start = max(0.0, lower - 0.36)
    if not capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000):
        return None
    recent = []
    half = max(1, round(0.12 * fps))
    budget = int((upper - start + 0.12) * fps) + 1
    for _ in range(budget):
        check_pause()
        ok, image = capture.read()
        if not ok:
            break
        stamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not np.isfinite(stamp) or stamp > upper + 1e-6:
            break
        if stamp < start - 0.06:
            continue
        image = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
        recent.append(cloth_masks(image))
        if stamp < lower or len(recent) <= 2 * half:
            continue
        history = [recent[-1 - 2 * half], recent[-1 - half], recent[-2]]
        if departed_ball(history, recent[-1][0]) is not None:
            return stamp
    return None
