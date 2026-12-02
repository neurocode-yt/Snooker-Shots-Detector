"""Classical digit-template OCR for supported broadcast score overlays."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass
class ScoreReading:
    t: float
    left: int
    right: int
    active_player: int | None
    confidence: float
    layout: str


def _glyph(mask: np.ndarray) -> tuple[np.ndarray, float, int] | None:
    points = cv2.findNonZero(mask)
    if points is None:
        return None
    x, y, w, h = cv2.boundingRect(points)
    if h < 4 or w < 1:
        return None
    cropped = mask[y : y + h, x : x + w]
    _, hierarchy = cv2.findContours(cropped, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = sum(item[3] >= 0 for item in hierarchy[0]) if hierarchy is not None else 0
    resized = cv2.resize(cropped.astype(np.float32) / 255, (24, 36), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(resized, (3, 3), 0.6), w / h, holes


@lru_cache(maxsize=1)
def _digit_templates():
    asset = Path(__file__).with_name("assets") / "score_digits.npz"
    if asset.is_file():
        with np.load(asset, allow_pickle=False) as data:
            return [
                (int(digit), (image.copy(), float(aspect), int(holes)))
                for digit, image, aspect, holes in zip(
                    data["digits"], data["images"], data["aspects"], data["holes"]
                )
            ]
    templates = []
    for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_PLAIN):
        for scale in (0.45, 0.65, 0.85, 1.0, 1.3):
            for thickness in (1, 2):
                for digit in range(10):
                    mask = np.zeros((64, 48), np.uint8)
                    cv2.putText(mask, str(digit), (5, 46), font, scale, 255, thickness, cv2.LINE_AA)
                    templates.append((digit, _glyph((mask > 100).astype(np.uint8) * 255)))
    # Fallback for development checkouts without the packaged glyph samples.
    try:
        from PIL import Image, ImageDraw, ImageFont

        fonts = Path("C:/Windows/Fonts")
        for name in (
            "arial.ttf",
            "arialbd.ttf",
            "segoeui.ttf",
            "segoeuib.ttf",
            "calibri.ttf",
            "calibrib.ttf",
        ):
            if not (fonts / name).is_file():
                continue
            for size in (18, 24, 32):
                font = ImageFont.truetype(str(fonts / name), size)
                for digit in range(10):
                    canvas = Image.new("L", (64, 64))
                    ImageDraw.Draw(canvas).text((5, 5), str(digit), font=font, fill=255)
                    templates.append(
                        (digit, _glyph((np.asarray(canvas) > 100).astype(np.uint8) * 255))
                    )
    except ImportError:
        pass
    return templates


@lru_cache(maxsize=1)
def _template_bank():
    templates = [(digit, value) for digit, value in _digit_templates() if value is not None]
    return (
        np.asarray([digit for digit, _ in templates]),
        np.stack([value[0] for _, value in templates]),
        np.asarray([value[1] for _, value in templates]),
        np.asarray([value[2] for _, value in templates]),
    )


@lru_cache(maxsize=1)
def _qualifying_template_bank():
    asset = Path(__file__).with_name("assets") / "qualifying_score_digits.npz"
    with np.load(asset, allow_pickle=False) as data:
        return tuple(data[key] for key in ("digits", "images", "aspects", "holes"))


@lru_cache(maxsize=2048)
def _match_digit(shape: tuple, pixels: bytes, qualifying: bool = False):
    glyph = _glyph(np.frombuffer(pixels, dtype=np.uint8).reshape(shape))
    if glyph is None:
        return None
    image, aspect, holes = glyph
    digits, targets, aspects, template_holes = (
        _qualifying_template_bank() if qualifying else _template_bank()
    )
    sums = targets.sum(axis=(1, 2)) + image.sum()
    values = (
        2 * np.minimum(targets, image).sum(axis=(1, 2)) / np.maximum(sums, 0.001)
        - 0.12 * np.abs(aspects - aspect)
        - 0.12 * np.abs(template_holes - holes)
    )
    scores = np.zeros(10)
    np.maximum.at(scores, digits, values)
    order = np.argsort(scores)
    best = int(order[-1])
    return best, float(scores[best]), float(scores[best] - scores[order[-2]])


def read_digits(
    mask: np.ndarray, *, min_confidence: float = 0.78, qualifying: bool = False
) -> tuple[int, float] | None:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    components = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if (
            h < max(5, 0.18 * mask.shape[0])
            or area < 4
            or w > 1.1 * h
            or y + h < 0.62 * mask.shape[0]
        ):
            continue
        components.append((x, label, (x, y, w, h)))
    components.sort()
    if not 1 <= len(components) <= 3:
        return None
    digits, confidences = [], []
    for _, label, (x, y, w, h) in components:
        pixels = (labels[y : y + h, x : x + w] == label).astype(np.uint8) * 255
        match = _match_digit(pixels.shape, pixels.tobytes(), qualifying)
        if match is None:
            return None
        best, confidence, margin = match
        if confidence < min_confidence or margin < 0.025:
            return None
        digits.append(str(best))
        confidences.append(confidence)
    value = int("".join(digits))
    return value, min(confidences)


class ScoreboardReader:
    def __init__(self, min_confidence: float = 0.78):
        self.min_confidence = min_confidence

    def _light_digits(self, crop):
        primary = read_digits((crop > 180).astype(np.uint8)*255,
                              min_confidence=self.min_confidence)
        if primary is not None:
            return primary
        agreed = []
        for thresholds in ((150, 160), (130, 140), (110, 120)):
            alternatives = [read_digits((crop > threshold).astype(np.uint8)*255,
                                        min_confidence=self.min_confidence)
                            for threshold in thresholds]
            if all(item is not None for item in alternatives) and alternatives[0][0] == alternatives[1][0]:
                agreed.append((alternatives[0][0], min(item[1] for item in alternatives)))
        if agreed and len({item[0] for item in agreed}) == 1:
            return max(agreed, key=lambda item: item[1])
        return None

    @staticmethod
    def _pair(hsv: np.ndarray, h: int, top: int):
        w = hsv.shape[1]
        bright = (
            ((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 170))
            | (
                (hsv[:, :, 0] >= 18)
                & (hsv[:, :, 0] <= 40)
                & (hsv[:, :, 1] > 100)
                & (hsv[:, :, 2] > 170)
            )
        ).astype(np.uint8) * 255
        bright[: int(h * 0.72) - top] = 0
        bright[:, : int(w * 0.37)] = 0
        bright[:, int(w * 0.63) :] = 0
        horizontal = cv2.morphologyEx(
            bright, cv2.MORPH_OPEN, np.ones((1, max(3, round(w * 0.12))), np.uint8)
        )
        bright = cv2.subtract(bright, horizontal)
        # Hands and shirts above the overlay can touch a score box and make
        # its connected component too tall. Anchor both boxes to the common
        # bright score row before extracting their contours.
        left_rows = np.count_nonzero(bright[:, round(w * 0.39) : round(w * 0.48)], axis=1)
        right_rows = np.count_nonzero(bright[:, round(w * 0.52) : round(w * 0.61)], axis=1)
        common = ((left_rows >= w * 0.025) & (right_rows >= w * 0.025)).astype(np.uint8)
        common = cv2.morphologyEx(
            common[:, None], cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)
        ).ravel()
        changes = np.diff(np.r_[0, common, 0].astype(np.int8))
        bands = [
            (start, end)
            for start, end in zip(np.where(changes == 1)[0], np.where(changes == -1)[0])
            if 0.012 * h <= end - start <= 0.065 * h
        ]
        # Captions below the scores (for example Average Frame Time) can
        # contain bright text in both columns. Choose a band only after its
        # filled rectangular boxes have been verified.
        candidates = list(reversed(bands)) if bands else [(0, len(bright))]
        for y0, y1 in candidates:
            candidate = bright.copy()
            candidate[:y0] = 0
            candidate[y1:] = 0
            candidate[:, round(w * 0.48) : round(w * 0.52)] = 0
            pair = ScoreboardReader._find_box_pair(candidate, h, w)
            if pair is not None:
                return pair, candidate
        return None

    @staticmethod
    def _find_box_pair(bright: np.ndarray, h: int, w: int):
        solid = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 1), np.uint8))
        contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if (
                0.018 * w <= bw <= 0.085 * w
                and 0.012 * h <= bh <= 0.065 * h
                and 0.8 <= bw / bh <= 4.5
                and cv2.contourArea(contour) / (bw * bh) >= 0.48
            ):
                boxes.append((x, y, bw, bh))
        pairs = [
            (left, right)
            for left in boxes
            for right in boxes
            if 0.39 <= (left[0] + left[2] / 2) / w <= 0.48
            and 0.52 <= (right[0] + right[2] / 2) / w <= 0.61
            and abs(left[1] - right[1]) <= max(left[3], right[3]) * 0.25
            and abs(left[3] - right[3]) <= max(left[3], right[3]) * 0.35
        ]
        if not pairs:
            return None
        return max(pairs, key=lambda pair: sum(box[2] * box[3] for box in pair))

    def read(self, frame: np.ndarray, t: float) -> ScoreReading | None:
        # All supported overlays live in the bottom 28%. Keep a small border
        # for the original morphology and use full-image dimensions for gates.
        h = frame.shape[0]
        top = max(0, int(h * 0.72) - 4)
        frame = frame[top:]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        yellow_bar = self._read_yellow_name_bar(hsv, h, t)
        if yellow_bar is not None:
            return yellow_bar
        qualifying_bar = self._qualifying_bar(hsv, h, top)
        if qualifying_bar is not None:
            return self._read_qualifying_bar(frame, hsv, t, qualifying_bar)
        found = self._pair(hsv, h, top)
        if found is not None:
            pair, bright = found
            readings = []
            for x, y, w, h in pair:
                crop = frame[y : y + h, x : x + w]
                cloth = bright[y : y + h, x : x + w]
                # Fill text holes so its black pixels can be isolated from the
                # black background outside slanted score-box edges.
                contours, _ = cv2.findContours(cloth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                interior = np.zeros_like(cloth)
                cv2.drawContours(interior, contours, -1, 255, -1)
                interior = cv2.erode(interior, np.ones((3, 3), np.uint8))
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                digits = ((gray < 115) & (interior > 0)).astype(np.uint8) * 255
                reading = read_digits(digits, min_confidence=self.min_confidence)
                if reading is None:
                    # Thin antialiased strokes can disappear at the dark mask
                    # threshold. Require agreement at two brighter thresholds;
                    # retain the same glyph confidence and ambiguity gates.
                    alternatives = [read_digits(
                        ((gray < threshold) & (interior > 0)).astype(np.uint8)*255,
                        min_confidence=self.min_confidence) for threshold in (120, 130)]
                    if all(item is not None for item in alternatives) and alternatives[0][0] == alternatives[1][0]:
                        reading = (alternatives[0][0], min(item[1] for item in alternatives))
                if reading is None:
                    return None
                readings.append(reading)
            indicators = []
            arrows = []
            for side, (x, y, w, h) in enumerate(pair):
                indicator_span = min(round(h * 1.2), round(frame.shape[1] * 0.023))
                x0, x1 = (
                    (max(0, x - indicator_span), x - 2)
                    if side == 0
                    else (x + w + 2, min(frame.shape[1], x + w + indicator_span))
                )
                area = hsv[y : y + h, x0:x1]
                colored = (
                    (area[:, :, 1] > 130)
                    & (area[:, :, 2] > 120)
                    & (
                        ((area[:, :, 0] >= 95) & (area[:, :, 0] <= 135))
                        | ((area[:, :, 0] >= 18) & (area[:, :, 0] <= 40))
                    )
                )
                indicators.append(float(np.mean(colored)) if colored.size else 0.0)
                arrows.append(self._red_turn_arrow(area, h, side))
            active = (
                int(np.argmax(indicators))
                if max(indicators) > 0.025 and abs(indicators[0] - indicators[1]) > 0.025
                else None
            )
            if active is None and sum(arrows) == 1:
                active = arrows.index(True)
            return ScoreReading(
                t,
                readings[0][0],
                readings[1][0],
                active,
                min(item[1] for item in readings),
                "paired_boxes",
            )
        return (self._read_outer_scores(frame, hsv, h, top, t)
                or self._read_central_panel(frame, hsv, h, top, t))

    @staticmethod
    def _qualifying_bar(hsv, height, top):
        """Locate the red frame counter and its flanking white point boxes."""
        width = hsv.shape[1]
        x0, x1 = round(width * .43), round(width * .57)
        y0, y1 = max(0, round(height * .84) - top), round(height * .95) - top
        center = hsv[y0:y1, x0:x1]
        red = cv2.inRange(center, (0, 145, 115), (12, 255, 255)) | cv2.inRange(
            center, (167, 145, 115), (179, 255, 255)
        )
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            x, y = x + x0, y + y0
            if not (.09 * width <= bw <= .115 * width and .035 * height <= bh <= .052 * height
                    and 3.1 <= bw / bh <= 4.9 and abs(x + bw / 2 - width / 2) < .012 * width
                    and cv2.contourArea(contour) >= .70 * bw * bh):
                continue
            half = round(bw * .14)
            centers = (round(x - bw * .18), round(x + bw * 1.18))
            inset = max(1, round(bh * .06))
            crops = tuple((slice(y + inset, y + bh - 1), slice(c - half, c + half)) for c in centers)
            if all(np.mean((hsv[crop][:, :, 1] < 70) & (hsv[crop][:, :, 2] > 175)) > .65
                   for crop in crops):
                return y, bh, crops
        return None

    def _read_qualifying_bar(self, frame, hsv, t, bar) -> ScoreReading | None:
        y, bh, crops = bar
        scores = []
        for crop in crops:
            gray = cv2.cvtColor(frame[crop], cv2.COLOR_BGR2GRAY)
            agreed = [score for threshold in (120, 145, 170, 190)
                      if (score := read_digits((gray < threshold).astype(np.uint8) * 255,
                                               min_confidence=self.min_confidence,
                                               qualifying=True)) is not None]
            if len(agreed) < 2 or len({score for score, _ in agreed}) != 1:
                return None
            scores.append(max(agreed, key=lambda item: item[1]))

        width = hsv.shape[1]
        turns = []
        for side, center in enumerate((.126, .874)):
            x0, x1 = round(width * center - bh * .55), round(width * center + bh * .55)
            turns.append(self._red_turn_arrow(hsv[y:y + bh, x0:x1], bh, 1 - side))
        active = turns.index(True) if sum(turns) == 1 else None
        return ScoreReading(t, scores[0][0], scores[1][0], active,
                            min(item[1] for item in scores), "red_frame_counter")

    def _read_yellow_name_bar(self, hsv: np.ndarray, height: int, t: float) -> ScoreReading | None:
        """Read the white score boxes between yellow names and a teal frame counter."""
        w = hsv.shape[1]
        yellow = cv2.inRange(hsv, (18, 115, 170), (40, 255, 255))
        left_rows = np.count_nonzero(yellow[:, round(w*.26):round(w*.35)], axis=1)
        right_rows = np.count_nonzero(yellow[:, round(w*.65):round(w*.74)], axis=1)
        rows = (left_rows > w*.06) & (right_rows > w*.06)
        if np.count_nonzero(rows) < height*.012:
            return None

        white = cv2.inRange(hsv, (0, 0, 177), (179, 66, 255))
        white[~rows] = 0
        white[:, :round(w*.37)] = 0
        white[:, round(w*.63):] = 0
        pair = self._find_box_pair(white, height, w)
        if pair is None:
            return None
        (lx, ly, lw, lh), (rx, ry, rw, rh) = pair
        if abs(lw-rw) > max(lw, rw)*.20 or not .06*w <= rx-lx-lw <= .14*w:
            return None
        panel = hsv[max(ly, ry):min(ly+lh, ry+rh), lx+lw:rx]
        teal = cv2.inRange(panel, (55, 75, 65), (105, 255, 225))
        if np.mean(teal > 0) < .60:
            return None

        scores = []
        turns = []
        for side, (x, y, bw, bh) in enumerate(pair):
            inset = max(1, round(bh*.07))
            crop = hsv[y+inset:y+bh-inset, x+inset:x+bw-inset, 2]
            alternatives = [read_digits((crop < threshold).astype(np.uint8)*255,
                                        min_confidence=self.min_confidence)
                            for threshold in (145, 165, 180)]
            agreed = [item for item in alternatives if item is not None]
            if len(agreed) < 2 or len({score for score, _ in agreed}) != 1:
                return None
            scores.append(max(agreed, key=lambda item: item[1]))

            span = round(bh*.85)
            x0, x1 = (max(0, x-span), x) if side == 0 else (x+bw, min(w, x+bw+span))
            dark = (hsv[y:y+bh, x0:x1, 2] < 105).astype(np.uint8)*255
            contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            turned = False
            for contour in contours:
                tx, ty, tw, th = cv2.boundingRect(contour)
                if not (.20*bh <= tw <= .70*bh and .38*bh <= th <= .85*bh
                        and abs(ty+th/2-bh/2) < .17*bh
                        and .30 <= cv2.contourArea(contour)/(tw*th) <= .65):
                    continue
                shape = dark[ty:ty+th, tx:tx+tw]
                band = max(1, tw//3)
                outer, inner = (shape[:, :band], shape[:, -band:]) if side == 0 else (
                    shape[:, -band:], shape[:, :band])
                turned = np.count_nonzero(outer) < .65*np.count_nonzero(inner)
                if turned:
                    break
            turns.append(turned)
        active = turns.index(True) if sum(turns) == 1 else None
        return ScoreReading(t, scores[0][0], scores[1][0], active,
                            min(item[1] for item in scores), "yellow_name_bar")

    @staticmethod
    def _red_turn_arrow(area, height, side):
        if not area.size:
            return False
        red = (cv2.inRange(area, (0, 115, 55), (12, 255, 255))
               | cv2.inRange(area, (165, 115, 55), (179, 255, 255)))
        contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (.20*height <= w <= .65*height and .28*height <= h <= .75*height
                    and abs(y + h/2 - height/2) < .18*height
                    and .32 <= cv2.contourArea(contour)/(w*h) <= .70):
                continue
            # The arrow points outwards. A red flag stripe or a rectangular
            # sponsor graphic does not narrow toward that edge.
            shape = red[y:y+h, x:x+w]
            if side == 1:
                shape = shape[:, ::-1]
            third = max(1, w//3)
            if np.count_nonzero(shape[:, :third]) < .62*np.count_nonzero(shape[:, -third:]):
                return True
        return False

    def _read_central_panel(self, frame, hsv, h, top, t) -> ScoreReading | None:
        """White points flank a neutral frame-count panel on a dark name bar."""
        w = frame.shape[1]
        neutral = cv2.inRange(hsv, (0, 0, 105), (179, 45, 225))
        neutral[:round(h*.74)-top] = 0
        neutral[:, :round(w*.42)] = 0
        neutral[:, round(w*.58):] = 0
        neutral = cv2.morphologyEx(neutral, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(neutral, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (.045*w <= bw <= .13*w and .018*h <= bh <= .065*h
                    and 1.5 <= bw/bh <= 5 and abs((x+bw/2)/w-.5) < .035
                    and cv2.contourArea(contour)/(bw*bh) >= .75):
                continue
            readings = []
            # Leave a measured gap beside the neutral panel. Its frame counts
            # are dark digits and must never be mistaken for white points.
            gap = max(1, round(bh*.06))
            for x0, x1 in ((max(0, x-round(bh*2.5)), x-gap),
                           (x+bw+gap, min(w, x+bw+round(bh*2.5)))):
                crop = cv2.cvtColor(frame[y:y+bh, x0:x1], cv2.COLOR_BGR2GRAY)
                reading = read_digits((crop > 180).astype(np.uint8)*255,
                                      min_confidence=self.min_confidence)
                if reading is None:
                    break
                readings.append(reading)
            if len(readings) != 2:
                continue
            indicators = []
            for x0, x1 in ((max(0, x-round(bh*7)), max(0, x-round(bh*2.5))),
                           (min(w, x+bw+round(bh*2.5)), min(w, x+bw+round(bh*7)))):
                area = hsv[y:y+bh, x0:x1]
                marker = cv2.inRange(area, (45, 80, 40), (100, 255, 245))
                shapes, _ = cv2.findContours(marker, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                indicators.append(any(
                    .20*bh <= cv2.boundingRect(c)[2] <= 1.2*bh
                    and .25*bh <= cv2.boundingRect(c)[3] <= bh
                    and .035*bh*bh <= cv2.contourArea(c) <= .6*bh*bh for c in shapes))
            active = indicators.index(True) if sum(indicators) == 1 else None
            return ScoreReading(t, readings[0][0], readings[1][0], active,
                                min(item[1] for item in readings), 'central_panel')
        return None

    def _read_outer_scores(self, frame, hsv, h, top, t) -> ScoreReading | None:
        """Older Eurosport layout: frame count in yellow, points outside it."""
        w = frame.shape[1]
        yellow = (
            (hsv[:, :, 0] >= 18)
            & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] > 100)
            & (hsv[:, :, 2] > 170)
        ).astype(np.uint8) * 255
        yellow[: int(h * 0.72)-top] = 0
        contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            if not (
                0.055 * w <= bw <= 0.10 * w
                and 0.016 * h <= bh <= 0.065 * h
                and abs((x + bw / 2) / w - 0.5) < 0.035
                and 2 <= bw / bh <= 4
            ):
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # The yellow panel can bleed into the adjacent crop by a pixel or
            # two. Its edge and the red break counter are not white points.
            gray[hsv[:, :, 1] >= 100] = 0
            readings = []
            for x0, x1 in (
                (max(0, x - round(bh * 1.6)), x),
                (x + bw, min(w, x + bw + round(bh * 1.6))),
            ):
                crop = gray[y : y + bh, x0:x1]
                reading = self._light_digits(crop)
                if reading is None:
                    break
                readings.append(reading)
            if len(readings) != 2:
                continue
            # The white turn marker is at the outer edge of each name panel.
            indicators = []
            for center in (x - bw * 4.35, x + bw * 5.12):
                x0, x1 = max(0, round(center - bh * 0.5)), min(w, round(center + bh * 0.5))
                crop = gray[y : y + bh, x0:x1]
                contours, _ = cv2.findContours(
                    (crop > 200).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                circular = False
                for item in contours:
                    _, _, cw, ch = cv2.boundingRect(item)
                    circular |= (
                        0.7 <= cw / max(ch, 1) <= 1.3
                        and 0.35 * bh <= ch <= 0.75 * bh
                        and cv2.contourArea(item) / max(cw * ch, 1) > 0.55
                    )
                indicators.append(circular)
            active = indicators.index(True) if sum(indicators) == 1 else None
            return ScoreReading(
                t,
                readings[0][0],
                readings[1][0],
                active,
                min(item[1] for item in readings),
                "outer_scores",
            )
        return None
