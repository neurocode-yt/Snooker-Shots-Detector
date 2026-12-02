"""Recognize both sides of the red rack replay without treating table cloth as a wipe."""

from pathlib import Path

import cv2
import numpy as np

from snooker_ai.replay_detection.detector import ReplayDetector
from snooker_ai.scene_detection.view_classifier import ViewClassifier
from snooker_ai.types import FrameFeatures, StrikeCandidate


def test_rack_wipes_pair_and_leave_the_original_strike_live(config):
    fixture = Path(__file__).parent / "fixtures/murphy_replay"
    signatures = [ViewClassifier.replay_stinger_signature(cv2.imread(str(fixture / name)))
                  for name in ("opening.png", "closing.png")]
    assert all(len(signature) == 197 for signature in signatures)
    features = [FrameFeatures(t=t, appearance_signature=signature)
                for t, signature in zip((1951.5, 1959.5), signatures, strict=True)]
    strikes = [StrikeCandidate(timestamp=t, confidence=.9) for t in (1942.92, 1953.68, 1962.72)]
    detector = ReplayDetector(config)
    assert not detector._stinger_intervals(features[:1], strikes)
    detector.mark_candidates(strikes, features)
    assert [candidate.possible_replay for candidate in strikes] == [False, True, False]


def test_rack_wipe_does_not_accept_unstructured_red_and_green():
    image = np.full((180, 320, 3), (10, 150, 10), np.uint8)
    image[:, 175:] = (10, 15, 230)
    assert not ViewClassifier.replay_stinger_signature(image)
