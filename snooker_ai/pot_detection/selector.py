"""Apply optional pot selection after the original detector completes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from bisect import bisect_left, bisect_right
from pathlib import Path

import cv2

from snooker_ai.config import Config
from snooker_ai.pot_detection.frame_context import FrameContextDetector
from snooker_ai.pot_detection.scoreboard import ScoreboardReader, ScoreReading
from snooker_ai.pot_detection.source_scores import cached_source_markers, cached_source_scores
from snooker_ai.replay_detection.detector import ReplayDetector
from snooker_ai.types import AnalysisResult, FrameFeatures, PotStatus, ShotRecord, ShotSelection, StrikeCandidate
from snooker_ai.utils.persistence import atomic_text
from snooker_ai.utils.video import open_capture, sampled_frames

SELECTION_POLICY = 12
_SCORE_SCAN_POLICY = 10  # Yellow name bars with white points and black turn arrows.


@dataclass
class StableScore:
    start: float
    end: float
    left: int
    right: int
    active_player: int | None
    confidence: float


def stable_scores(readings: list[ScoreReading], *, max_gap: float = 0.8) -> list[StableScore]:
    groups = []
    for reading in sorted(readings, key=lambda item: item.t):
        if (
            groups
            and reading.t - groups[-1][-1].t <= max_gap
            and (reading.left, reading.right, reading.layout)
            == (groups[-1][-1].left, groups[-1][-1].right, groups[-1][-1].layout)
        ):
            groups[-1].append(reading)
        else:
            groups.append([reading])
    result = []
    for group in groups:
        if len(group) < 2 or group[-1].t - group[0].t < 0.3:
            continue
        known = [item for item in group if item.active_player is not None]
        active = None
        if len(known) >= 2 and group[-1].t - known[-1].t <= max_gap:
            last = known[-1]
            prior = known[-2]
            if last.active_player == prior.active_player and 0.3 <= last.t - prior.t <= max_gap:
                active = last.active_player
        result.append(
            StableScore(
                group[0].t,
                group[-1].t,
                group[0].left,
                group[0].right,
                active,
                min(item.confidence for item in group),
            )
        )
    return result


def classify_shot(
    shot: ShotRecord,
    readings: list[ScoreReading],
    end: float,
    *,
    baseline_seconds: float = 6,
    outcome_deadline: float | None = None,
    max_score_gap: float = 0.8,
):
    strike = shot.cue_strike_timestamp
    before = stable_scores(
        [item for item in readings if strike - baseline_seconds <= item.t < strike - 0.05],
        max_gap=max_score_gap,
    )
    after = stable_scores(
        [item for item in readings if strike + 0.2 <= item.t <= end], max_gap=max_score_gap
    )
    if shot.possible_replay:
        return PotStatus.NO_POT, {"reason": "replay"}
    if not before or not after:
        return PotStatus.UNKNOWN, {"reason": "scoreboard_not_readable_before_and_after"}
    base = before[-1]
    if strike - base.end > baseline_seconds:
        return PotStatus.UNKNOWN, {"reason": "stale_pre_shot_score"}
    evidence = {
        "score_before": [base.left, base.right],
        "active_player": base.active_player,
        "baseline_end": base.end,
    }
    changes = []
    reset = False
    for run in after:
        delta = (run.left - base.left, run.right - base.right)
        if min(delta) < 0:
            if run.left != 0 or run.right != 0:
                return PotStatus.UNKNOWN, {**evidence, "reason": "score_correction_during_outcome"}
            reset = True
            break
        if delta != (0, 0):
            changes.append((run, delta))
    if not changes:
        latest = after[-1]
        evidence.update(score_after=[latest.left, latest.right], confirmation_time=latest.end)
        if reset:
            return PotStatus.UNKNOWN, {**evidence, "reason": "frame_reset_or_score_correction"}
        if outcome_deadline is not None and end + 0.8 < outcome_deadline:
            return PotStatus.UNKNOWN, {
                **evidence,
                "reason": "next_shot_or_video_end_prevented_score_confirmation",
            }
        # A missing scoreboard in the last part of the stroke does not prove
        # that a pot failed to score. Require a stable result near its end.
        required = min(end - 0.8, shot.physical_stop_timestamp + 0.8)
        if latest.end < required:
            return PotStatus.UNKNOWN, {**evidence, "reason": "score_update_window_incomplete"}
        return PotStatus.NO_POT, {**evidence, "reason": "score_unchanged"}
    run, delta = changes[-1]
    evidence.update(
        score_after=[run.left, run.right],
        score_delta=list(delta),
        confirmation_time=run.end,
        confidence=min(base.confidence, run.confidence),
        score_update_time=run.start,
    )
    if any(change[1][0] > 0 and change[1][1] > 0 for change in changes):
        return PotStatus.UNKNOWN, {**evidence, "reason": "both_players_scored"}
    side = 0 if delta[0] > 0 else 1
    points = delta[side]
    if not 1 <= points <= 15:
        return PotStatus.UNKNOWN, {**evidence, "reason": "score_jump_not_a_single_scoring_stroke"}
    if not reset and (after[-1].left, after[-1].right) == (base.left, base.right):
        return PotStatus.UNKNOWN, {**evidence, "reason": "score_corrected_back"}
    if base.active_player is not None and side != base.active_player:
        if 4 <= points <= 7:
            return PotStatus.FOUL, {**evidence, "reason": "opponent_received_points"}
        return PotStatus.UNKNOWN, {**evidence, "reason": "turn_indicator_conflicts_with_score"}
    if base.active_player is None and points >= 4:
        return PotStatus.UNKNOWN, {**evidence, "reason": "foul_or_pot_without_turn_indicator"}
    return PotStatus.POT, {
        **evidence,
        "points": points,
        "scoring_player": side,
        "reason": "striker_score_increased",
    }


class PotSelector:
    def __init__(self, config: Config, job_dir: Path):
        self.config, self.job_dir = config, Path(job_dir)
        self.settings = dict(config.get("pot_selection", {}))
        self.reader = ScoreboardReader(float(self.settings.get("min_digit_confidence", 0.78)))

    def _outcome_deadline(self, shot):
        grace = float(self.settings.get("score_update_grace_seconds", 8))
        end = max(shot.physical_stop_timestamp, shot.cue_strike_timestamp) + grace
        update = shot.evidence.get('score_update_time')
        # A source-observed delayed update can extend this shot's OCR window.
        # Classification still needs fresh stable readings and stops before
        # the next stroke; a score hint alone never decides pot versus foul.
        if isinstance(update, (int, float)) and shot.cue_strike_timestamp+.2 < update <= shot.cue_strike_timestamp+25:
            end = max(end, update+1.)
        return end

    def _signature(self, result: AnalysisResult):
        source = Path(result.source_path)
        stat = source.stat()
        return hashlib.sha256(
            json.dumps(
                {
                    "policy": _SCORE_SCAN_POLICY,
                    "source": str(source.resolve()),
                    "size": stat.st_size,
                    "mtime": stat.st_mtime_ns,
                    "settings": self.settings,
                    "digit_templates": hashlib.sha256(
                        (Path(__file__).with_name("assets") / "score_digits.npz").read_bytes()
                    ).hexdigest(),
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()

    def scan(self, result: AnalysisResult, progress=None) -> list[ScoreReading]:
        complete = cached_source_scores(result.source_path, result.original_duration, self.config, self.job_dir)
        if complete is not None:
            return complete
        baseline = max(float(self.settings.get("max_baseline_seconds", 25)),
                       float(self.settings.get("baseline_seconds", 6)))
        intervals = []
        shots = sorted(result.shots, key=lambda shot: shot.cue_strike_timestamp)
        live_times = [s.cue_strike_timestamp for s in shots if not s.possible_replay]
        for i, shot in enumerate(shots):
            if shot.possible_replay:
                continue
            following = (
                live_times[bisect_right(live_times, shot.cue_strike_timestamp)] - 0.1
                if bisect_right(live_times, shot.cue_strike_timestamp) < len(live_times)
                else result.original_duration
            )
            start = max(0.0, shot.cue_strike_timestamp - baseline)
            end = min(
                result.original_duration,
                following,
                self._outcome_deadline(shot),
            )
            if end <= start:
                continue
            if intervals and start <= intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], max(end, intervals[-1][1]))
            else:
                intervals.append((start, end))
        signature = self._signature(result)
        # Inserting a recovered stroke can shift every numbered window. Keep
        # complete source/range matches available even if an earlier new window
        # subsequently overwrites their old ordinal file.
        completed = {}
        for path in (self.job_dir / "pot_score_cache").glob("window_*.json"):
            try:
                data = json.loads(path.read_text("utf-8"))
                if data["signature"] == signature and data.get("complete", True):
                    completed[tuple(data["range"])] = [ScoreReading(**item) for item in data["readings"]]
            except (OSError, ValueError, KeyError, TypeError):
                continue
        readings = []
        period = 1 / max(0.5, float(self.settings.get("sample_fps", 2)))
        checkpoint_every = max(1, int(self.settings.get("checkpoint_every_samples", 120)))
        cap = None
        try:
            for i, (start, end) in enumerate(intervals):
                cache = self.job_dir / "pot_score_cache" / f"window_{i:04d}.json"
                saved = None
                partial = None
                try:
                    data = json.loads(cache.read_text("utf-8"))
                    if data["signature"] == signature and data["range"] == [start, end]:
                        decoded = [ScoreReading(**item) for item in data["readings"]]
                        if data.get("complete", True):
                            saved = decoded
                        else:
                            partial = (
                                decoded,
                                int(data["next_index"]),
                                float(data["next_sample_time"]),
                            )
                except (OSError, ValueError, KeyError, TypeError):
                    pass
                if saved is None and (start, end) in completed:
                    saved = completed[(start, end)]
                    atomic_text(cache, json.dumps({"signature": signature, "range": [start, end],
                        "complete": True, "readings": [asdict(item) for item in saved]}))
                if saved is None:
                    if cap is None:
                        cap = open_capture(
                            result.source_path,
                            prefer_hwaccel=bool(self.config.get("analysis.hwaccel_decode", True)),
                        )
                        if not cap.isOpened():
                            raise RuntimeError("Cannot open source for pot confirmation")
                    fps = cap.get(cv2.CAP_PROP_FPS) or result.metadata.fps
                    if fps <= 0:
                        raise RuntimeError("Cannot determine source cadence for pot confirmation")
                    if partial is not None:
                        saved, index, next_sample = partial
                        if not cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                            raise RuntimeError("Cannot seek to saved scoreboard checkpoint")
                        if abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - index) > 0.5:
                            raise RuntimeError(
                                "Decoder did not reach the saved scoreboard checkpoint"
                            )
                    else:
                        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
                        index = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                        next_sample = start
                    frames = sampled_frames(
                        cap,
                        proxy_fps=fps,
                        to_source=lambda t: t,
                        start_time=start,
                        end_time=end,
                        sample_period=period,
                        start_idx=index,
                        next_sample_time=next_sample,
                    )
                    if saved is None:
                        saved = []
                    sampled = 0
                    try:
                        for frame_idx, t, frame in frames:
                            while next_sample <= t + 1e-9:
                                next_sample += period
                            reading = self.reader.read(frame, t)
                            if reading is not None:
                                saved.append(reading)
                            sampled += 1
                            if sampled == 1 or sampled % checkpoint_every == 0:
                                atomic_text(
                                    cache,
                                    json.dumps(
                                        {
                                            "signature": signature,
                                            "range": [start, end],
                                            "complete": False,
                                            "next_index": frame_idx + 1,
                                            "next_sample_time": next_sample,
                                            "readings": [asdict(item) for item in saved],
                                        }
                                    ),
                                )
                            if progress and sampled % 20 == 0:
                                progress(
                                    (i + (t - start) / max(end - start, 0.001))
                                    / max(len(intervals), 1),
                                    f"Checking pot scores at {t:.1f}s",
                                )
                    finally:
                        frames.close()
                    atomic_text(
                        cache,
                        json.dumps(
                            {
                                "signature": signature,
                                "range": [start, end],
                                "complete": True,
                                "readings": [asdict(item) for item in saved],
                            }
                        ),
                    )
                readings.extend(saved)
                if progress:
                    progress(
                        (i + 1) / max(len(intervals), 1),
                        f"Confirming pots: score window {i + 1}/{len(intervals)}",
                    )
        finally:
            if cap is not None:
                cap.release()
        return sorted(
            {round(item.t, 6): item for item in readings}.values(), key=lambda item: item.t
        )

    def apply(
        self,
        result: AnalysisResult,
        progress=None,
        selection: ShotSelection = ShotSelection.POTS_ONLY,
    ) -> AnalysisResult:
        selection = ShotSelection(selection)
        include_fouls = selection is ShotSelection.POTS_AND_FOULS
        markers = cached_source_markers(result.source_path, result.original_duration, self.config, self.job_dir)
        if markers:
            # A saved slim timeline has no image features. Graphical pairing
            # still owns replay spans; contact anchors only locate saved shots.
            anchors = [FrameFeatures(t=s.cue_strike) for s in result.shots]
            anchors += [FrameFeatures(**marker) for marker in markers]
            candidates = [StrikeCandidate(timestamp=s.cue_strike, confidence=s.strike_confidence)
                          for s in result.shots]
            ReplayDetector(self.config).mark_candidates(candidates, sorted(anchors, key=lambda f: f.t))
            for shot, candidate in zip(result.shots, candidates):
                if candidate.possible_replay:
                    shot.possible_replay = True
                    shot.evidence.update(candidate.evidence)
        readings = sorted(self.scan(result, progress), key=lambda reading: reading.t)
        reading_times = [reading.t for reading in readings]
        # Frame openings can precede the first detected shot's OCR window.
        # Keep source observations already made by the whole-match pass.
        frame_readings = {round(r.t, 6): r for r in readings}
        for feature in result.features:
            if feature.scoreboard_reading and feature.match_context_valid and not feature.broadcast_replay:
                reading = ScoreReading(**feature.scoreboard_reading)
                frame_readings.setdefault(round(reading.t, 6), reading)
        frames = FrameContextDetector(self.config, self.job_dir).identify(
            result, sorted(frame_readings.values(), key=lambda r: r.t), progress)
        # Saved All shots detection must still associate delayed score updates.
        from snooker_ai.pot_detection.recall import scoring_gap_proposals
        matched = {}
        scoring_gap_proposals(readings, result.shots, result.original_duration, matched_updates=matched)
        for shot in result.shots:
            shot.evidence.update(matched.get(shot.cue_strike_timestamp, {}))
        grace = float(self.settings.get("score_update_grace_seconds", 8))
        baseline = float(self.settings.get("baseline_seconds", 6))
        max_baseline = float(self.settings.get("max_baseline_seconds", 25))
        max_score_gap = max(0.8, 1.6 / max(0.5, float(self.settings.get("sample_fps", 2))))
        counts = {status.value: 0 for status in PotStatus}
        shots = sorted(result.shots, key=lambda shot: shot.cue_strike_timestamp)
        live = [s for s in shots if not s.possible_replay]
        live_times = [s.cue_strike_timestamp for s in live]
        for i, shot in enumerate(shots):
            next_index = bisect_right(live_times, shot.cue_strike_timestamp)
            prior_index = bisect_left(live_times, shot.cue_strike_timestamp)-1
            previous = live[prior_index] if prior_index >= 0 else None
            following = (
                live_times[next_index] - 0.1
                if next_index < len(live_times)
                else result.original_duration
            )
            end = min(
                result.original_duration,
                following,
                self._outcome_deadline(shot),
            )
            strike = shot.cue_strike_timestamp
            baseline_seconds = max(
                baseline, min(max_baseline, strike - (previous.cue_strike_timestamp + .2 if previous else 0))
            )
            window = readings[bisect_left(reading_times, strike - baseline_seconds):
                              bisect_right(reading_times, end)]
            status, evidence = classify_shot(
                shot,
                window,
                end,
                baseline_seconds=baseline_seconds,
                outcome_deadline=self._outcome_deadline(shot),
                max_score_gap=max_score_gap,
            )
            if (
                include_fouls
                and status is PotStatus.UNKNOWN
                and evidence.get("reason")
                in {"foul_or_pot_without_turn_indicator", "turn_indicator_conflicts_with_score"}
            ):
                # The increase is confirmed even when its pot/foul attribution
                # is uncertain. This workflow deliberately includes both.
                status = PotStatus.POINTS
                evidence["reason"] = "confirmed_points_change"
            scoring = status in (
                {PotStatus.POT, PotStatus.FOUL, PotStatus.POINTS}
                if include_fouls
                else {PotStatus.POT}
            )
            if scoring and previous is not None:
                if (
                    previous.pot_status is PotStatus.UNKNOWN
                    and shot.cue_strike_timestamp < previous.physical_stop_timestamp + grace
                    and evidence.get("score_update_time", end) < shot.cue_strike_timestamp + 2
                ):
                    status = PotStatus.UNKNOWN
                    evidence["reason"] = "delayed_previous_shot_score_is_ambiguous"
            counts[status.value] += 1
            base_included = shot.evidence.setdefault("pots_only_base_included", shot.included)
            base_review = shot.evidence.setdefault(
                "pots_only_base_review_required", shot.manual_review_required
            )
            shot.pot_status = status
            shot.evidence["pot_confirmation"] = evidence
            if not shot.evidence.get("pots_only_manual_override", False):
                kept_statuses = (
                    {PotStatus.POT, PotStatus.FOUL, PotStatus.POINTS}
                    if include_fouls
                    else {PotStatus.POT}
                )
                context = shot.evidence.get('frame_context', {})
                bookend = not shot.possible_replay and (context.get('first') or context.get('last'))
                shot.included = bool(base_included and (status in kept_statuses or bookend))
                shot.manual_review_required = bool(base_review or status is PotStatus.UNKNOWN)
        result.selection = selection
        result.pot_selection_summary = {
            **counts,
            "included": sum(shot.included for shot in shots),
            "method": "stable_score_and_striker",
            "policy": SELECTION_POLICY,
            "selection": selection.value,
            "score_readings": len(readings),
            "score_layouts": sorted({item.layout for item in readings}),
            "frames": frames,
            "frame_context_shots": sum(s.included and bool(
                s.evidence.get('frame_context', {}).get('first') or
                s.evidence.get('frame_context', {}).get('last')) for s in shots),
            "non_scoring_context_shots": sum(s.included and s.pot_status not in (
                {PotStatus.POT, PotStatus.FOUL, PotStatus.POINTS} if include_fouls else {PotStatus.POT})
                and bool(s.evidence.get('frame_context', {}).get('first') or
                         s.evidence.get('frame_context', {}).get('last')) for s in shots),
        }
        result.edited_duration = sum(shot.duration() for shot in shots if shot.included)
        result.pause_removed_seconds = max(0.0, result.original_duration - result.edited_duration)
        atomic_text(
            self.job_dir / "pot_selection.json",
            json.dumps(
                {
                    "summary": result.pot_selection_summary,
                    "shots": [
                        {
                            "shot_id": shot.shot_id,
                            "strike": shot.cue_strike_timestamp,
                            "status": shot.pot_status.value,
                            "included": shot.included,
                            "evidence": shot.evidence["pot_confirmation"],
                            "frame_context": shot.evidence.get("frame_context"),
                        }
                        for shot in shots
                    ],
                },
                indent=2,
            ),
        )
        return result
