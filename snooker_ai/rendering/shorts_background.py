"""Source-derived portrait backgrounds shared by Shorts previews and renders."""

from __future__ import annotations

from PIL import Image, ImageColor, ImageEnhance, ImageFilter, ImageOps

_DOWNSCALE = 6
_BLUR_RADIUS = 6.5
_BRIGHTNESS = 0.72
_TINT_AMOUNT = 0.10


def _working_size(size: tuple[int, int]) -> tuple[int, int]:
    width, height = size
    return (
        max(2, round(width / (2 * _DOWNSCALE)) * 2),
        max(2, round(height / (2 * _DOWNSCALE)) * 2),
    )


def blurred_background(
    source: Image.Image, size: tuple[int, int], *, tint: str = "#000000"
) -> Image.Image:
    """Scale a center crop to the portrait canvas with a soft, dim backdrop."""
    small = ImageOps.fit(source.convert("RGB"), _working_size(size), Image.Resampling.BOX)
    blurred = small.filter(ImageFilter.GaussianBlur(_BLUR_RADIUS))
    dimmed = ImageEnhance.Brightness(blurred).enhance(_BRIGHTNESS)
    tint_rgb = ImageColor.getcolor(tint, "RGB")
    if any(tint_rgb):
        dimmed = Image.blend(dimmed, Image.new("RGB", small.size, tint_rgb), _TINT_AMOUNT)
    return dimmed.resize(size, Image.Resampling.BILINEAR)


def video_layers(
    input_label: str,
    prefix: str,
    *,
    canvas_size: tuple[int, int],
    foreground: tuple[int, int, int, int],
    fps: float,
    tint: str = "#000000",
) -> str:
    """Composite the regular foreground over the synchronized blurred source."""
    width, height = canvas_size
    small_w, small_h = _working_size(canvas_size)
    fg_w, fg_h, x, y = foreground
    tint_rgb = ImageColor.getcolor(tint, "RGB")
    amount = _TINT_AMOUNT if any(tint_rgb) else 0
    scale = _BRIGHTNESS * (1 - amount)
    levels = ":".join(
        f"{channel}=val*{scale:.4f}+{component * amount:.2f}"
        for channel, component in zip("rgb", tint_rgb, strict=True)
    )
    return (
        f"[{input_label}]fps={fps},setsar=1,split=2[{prefix}_raw_fg][{prefix}_raw_bg];"
        f"[{prefix}_raw_fg]scale={fg_w}:{fg_h}:flags=bicubic,setsar=1[{prefix}_fg];"
        f"[{prefix}_raw_bg]crop=w='min(iw,ih*{width}/{height})':"
        f"h='min(ih,iw*{height}/{width})':exact=1,"
        f"scale={small_w}:{small_h}:flags=area,format=gbrp,"
        f"gblur=sigma={_BLUR_RADIUS}:steps=3,"
        f"lutrgb={levels},"
        f"scale={width}:{height}:flags=bilinear,format=yuv420p,setsar=1[{prefix}_bg];"
        f"[{prefix}_bg][{prefix}_fg]overlay=x={x}:y={y}:shortest=1[{prefix}]"
    )
