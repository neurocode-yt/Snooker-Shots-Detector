"""Read the two player-name strips on a recognized broadcast scoreboard."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from unicodedata import normalize

import cv2
import numpy as np

from snooker_ai.pot_detection.scoreboard import ScoreboardReader
from snooker_ai.types import AnalysisResult

NamePair = tuple[str, str]

_UPLOAD_PREFIX = re.compile(r"^(?:\d{8}-\d{6}_)?[0-9a-f]{7,32}_", re.IGNORECASE)
_VIDEO_SUFFIX = re.compile(r"\.(?:mp4|mov|mkv|webm|avi|m4v|mts|ts)$", re.IGNORECASE)
_MATCH_SEPARATOR = re.compile(r"\s+(?:vs\.?|versus|v\.?)\s+", re.IGNORECASE)
_TITLE_SUFFIX = re.compile(r"\s+[-–—|]\s+|\s*\[|\s+\d{4}\b", re.IGNORECASE)
_SCRATCH_OCR_SCRIPT = r"""
param([string]$ImageDirectory)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$language = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]::new('en-US')
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
if ($null -eq $engine) {
    $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
}
if ($null -eq $engine) { return }
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1
} | Select-Object -First 1
function Wait-Operation($Operation, $ResultType) {
    $task = $asTask.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.GetAwaiter().GetResult()
}
$results = foreach ($image in (Get-ChildItem -LiteralPath $ImageDirectory -Filter '*.png')) {
    $file = Wait-Operation ([Windows.Storage.StorageFile]::GetFileFromPathAsync($image.FullName)) ([Windows.Storage.StorageFile])
    $stream = Wait-Operation ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    try {
        $decoder = Wait-Operation ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Wait-Operation ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        try {
            $result = Wait-Operation ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
            [PSCustomObject]@{ file = $image.BaseName; text = $result.Text }
        } finally { $bitmap.Dispose() }
    } finally { $stream.Dispose() }
}
ConvertTo-Json -InputObject @($results) -Compress
"""


def _name(text: str) -> str:
    name = " ".join(normalize("NFKC", text).split()).strip(" .-")
    if (
        not 2 <= len(name) <= 64
        or not name[0].isalpha()
        or not all(char.isalpha() or char in " .-'’‐‑" for char in name)
    ):
        return ""
    return re.sub(r"\bUn[ ‐‑]Nooh\b", "Un-Nooh", name, flags=re.IGNORECASE)


def _matchup(title: str) -> NamePair | None:
    title = _VIDEO_SUFFIX.sub("", PureWindowsPath(title).name)
    title = _UPLOAD_PREFIX.sub("", title).replace("_", " ")
    pair = _MATCH_SEPARATOR.split(title, maxsplit=1)
    if len(pair) != 2:
        return None
    left, right = (_name(_TITLE_SUFFIX.split(part, maxsplit=1)[0]) for part in pair)
    if not left or not right or _key(left) == _key(right):
        return None
    return left, right


def _key(text: str) -> str:
    return "".join(char for char in normalize("NFKD", text.casefold()) if char.isalpha())


def _select_names(readings: list[NamePair], fallback: NamePair | None) -> NamePair:
    names_by_key: dict[NamePair, NamePair] = {}
    votes: Counter[NamePair] = Counter()
    for left, right in readings:
        names = (_name(left), _name(right))
        if not all(names):
            continue
        key = (_key(names[0]), _key(names[1]))
        if key[0] == key[1]:
            continue
        names_by_key[key] = names
        votes[key] += 1

    if votes:
        (best, hits), *other = votes.most_common(2)
        unique = not other or hits > other[0][1]
        if fallback is not None:
            fallback_key = (_key(fallback[0]), _key(fallback[1]))
            if unique and best == fallback_key:
                return fallback
            if unique and best == fallback_key[::-1]:
                return fallback[::-1]
        names = names_by_key[best]
        if unique and hits >= 2 and all(" " in name for name in names):
            return names

    return fallback or ("", "")


def _name_crops(frame: np.ndarray, reader: ScoreboardReader, time: float) -> list[np.ndarray]:
    reading = reader.read(frame, time)
    if reading is None or reading.layout not in {"red_frame_counter", "yellow_name_bar"}:
        return []
    height, width = frame.shape[:2]
    top = max(0, int(height * 0.72) - 4)
    hsv = cv2.cvtColor(frame[top:], cv2.COLOR_BGR2HSV)
    if reading.layout == "red_frame_counter":
        bar = reader._qualifying_bar(hsv, height, top)
        if bar is None:
            return []
        y, size, _ = bar
        regions = ((0.12, 0.39), (0.61, 0.885))
    else:
        yellow = cv2.inRange(hsv, (18, 115, 170), (40, 255, 255))
        across_left = np.count_nonzero(yellow[:, round(width * 0.26) : round(width * 0.35)], axis=1)
        across_right = np.count_nonzero(
            yellow[:, round(width * 0.65) : round(width * 0.74)], axis=1
        )
        runs = np.flatnonzero((across_left > width * 0.06) & (across_right > width * 0.06))
        if not len(runs):
            return []
        y = int(runs[0])
        size = int(runs[-1] - y + 1)
        regions = ((0.132, 0.38), (0.62, 0.866))

    crops = []
    for x0, x1 in regions:
        strip = hsv[y : y + size, round(width * x0) : round(width * x1)]
        saturation, lightness = strip[:, :, 1], strip[:, :, 2]
        if reading.layout == "red_frame_counter":
            ink = (saturation < 125) & (lightness > 135)
        else:
            ink = lightness < 120
        mask = np.where(ink, 0, 255).astype(np.uint8)
        # Tiny broadcast letters are easier for the OCR engine to read
        # after resizing, with a white margin clear of the score-box edges.
        scale = min(4.0, 1900 / mask.shape[1])
        enlarged = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        crops.append(cv2.copyMakeBorder(enlarged, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255))
    return crops


def _scoreboard_crops(result: AnalysisResult) -> list[list[np.ndarray]]:
    if not Path(result.source_path).is_file():
        return []
    strikes = sorted(
        shot.cue_strike
        for shot in result.shots
        if not shot.possible_replay and shot.linked_live_shot_id is None and shot.cue_strike >= 0
    )
    if not strikes:
        return []
    indexes = sorted({round((len(strikes) - 1) * fraction) for fraction in (0, 0.25, 0.5, 0.75, 1)})
    reader = ScoreboardReader()
    captured = []
    cap = cv2.VideoCapture(result.source_path)
    try:
        for index in indexes:
            time = strikes[index]
            cap.set(cv2.CAP_PROP_POS_MSEC, time * 1000)
            ok, frame = cap.read()
            if ok and (crops := _name_crops(frame, reader, time)):
                captured.append(crops)
    finally:
        cap.release()
    return captured


def _scoreboard_names(result: AnalysisResult) -> list[NamePair]:
    powershell = shutil.which("powershell.exe")
    if powershell is None:
        return []
    try:
        crops = _scoreboard_crops(result)
        if not crops:
            return []
        with TemporaryDirectory(prefix="snooker-name-ocr-") as temp:
            directory = Path(temp)
            for index, pair in enumerate(crops):
                for side, crop in enumerate(pair):
                    success, data = cv2.imencode(".png", crop)
                    if not success:
                        return []
                    (directory / f"{index}-{side}.png").write_bytes(data.tobytes())
            script = directory / "read-scoreboard.ps1"
            script.write_text(_SCRATCH_OCR_SCRIPT, encoding="utf-8")
            command = [
                powershell,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-File",
                str(script),
                "-ImageDirectory",
                temp,
            ]
            completed = subprocess.run(
                command,
                capture_output=True,
                encoding="utf-8",
                check=True,
                timeout=12,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            data = json.loads(completed.stdout)
    except (OSError, ValueError, cv2.error, subprocess.SubprocessError):
        return []
    if not isinstance(data, list):
        return []
    names = {
        row["file"]: row["text"]
        for row in data
        if isinstance(row, dict)
        and isinstance(row.get("file"), str)
        and isinstance(row.get("text"), str)
    }
    return [
        (names.get(f"{index}-0", ""), names.get(f"{index}-1", "")) for index in range(len(crops))
    ]


def match_player_names(result: AnalysisResult, *, source_name: str | None = None) -> NamePair:
    """Use a stable scoreboard reading and fall back to a clear matchup title."""
    container = result.metadata.probe_raw.get("format", {})
    tags = container.get("tags", {}) if isinstance(container, dict) else {}
    title = tags.get("title") if isinstance(tags, dict) else None
    fallback = next(
        (
            pair
            for value in (source_name, title, result.source_path)
            if isinstance(value, str) and (pair := _matchup(value)) is not None
        ),
        None,
    )
    return _select_names(_scoreboard_names(result), fallback)
