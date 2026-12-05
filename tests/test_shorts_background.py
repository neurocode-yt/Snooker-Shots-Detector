"""Verify matching poster and rendered motion backdrops."""

import subprocess

import numpy as np
from PIL import Image, ImageDraw

from snooker_ai.rendering.shorts_background import blurred_background, video_layers
from snooker_ai.utils.ffmpeg import find_ffmpeg


def _source(top):
    image = Image.new("RGB", (320, 180), (40, 140, 75))
    draw = ImageDraw.Draw(image)
    draw.rectangle((105, 0, 214, 90), fill=top)
    draw.rectangle((0, 0, 100, 179), fill=(200, 30, 25))
    draw.rectangle((220, 0, 319, 179), fill=(210, 35, 30))
    return image


def test_center_crop_excludes_outer_colors_and_dim_values():
    source = _source((40, 140, 75))
    poster = blurred_background(source, (1080, 1920))

    assert poster.mode == "RGB"
    assert poster.size == (1080, 1920)
    assert poster.getbbox() == (0, 0, 1080, 1920)
    assert poster.getpixel((0, 0)) == (28, 100, 54)
    assert poster.getpixel((1079, 1919)) == poster.getpixel((0, 0))


def test_ffmpeg_background_follows_source_and_matches_tinted_poster():
    sources = [_source((60, 90, 190)), _source((120, 200, 20))]
    canvas = (1080, 1920)
    tint = "#172533"
    graph = video_layers(
        "0:v:0",
        "base",
        canvas_size=canvas,
        foreground=(1080, 608, 0, 656),
        fps=4,
        tint=tint,
    )
    completed = subprocess.run(
        [
            find_ffmpeg(),
            "-hide_banner",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "320x180",
            "-framerate",
            "4",
            "-i",
            "pipe:0",
            "-filter_complex",
            graph,
            "-map",
            "[base]",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        input=b"".join(source.tobytes() for source in sources),
        capture_output=True,
        check=True,
    )
    rendered = np.frombuffer(completed.stdout, dtype=np.uint8).reshape(2, canvas[1], canvas[0], 3)
    for video_frame, source in zip(rendered, sources, strict=True):
        poster = np.asarray(blurred_background(source, canvas, tint=tint))
        differences = np.abs(video_frame[0:640].astype(np.int16) - poster[0:640])
        assert differences.mean() < 4
        # The regular foreground keeps its original saturated red edge.
        assert np.abs(video_frame[960, 100].astype(int) - np.array([200, 30, 25])).max() <= 3
    motion = np.abs(rendered[0, :640].astype(np.int16) - rendered[1, :640])
    assert motion.mean() > 20
