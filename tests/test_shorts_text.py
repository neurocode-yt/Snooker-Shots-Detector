"""Verify configurable Shorts text and historical export compatibility."""

import json

import pytest
from pydantic import ValidationError

from snooker_ai.rendering.shorts import (
    HEIGHT,
    WIDTH,
    ShortsManager,
    ShortsSettings,
    shot_filename,
    shot_title,
    title_overlay,
)
from tests import test_shorts

saved_shorts = test_shorts.saved_shorts


def test_defaults_keep_player_title_and_add_bottom_text():
    settings = ShortsSettings(player_names="Match", shot_names={3: "Player"})
    assert settings.top_text == ""
    assert settings.bottom_text == "Snooker 2026"

    overlay = title_overlay(settings, 3)
    footer = overlay.crop((0, HEIGHT - 320, WIDTH, HEIGHT))
    expected = title_overlay(settings.model_copy(update={"bottom_text": "Snooker 2026"}), 3)
    assert footer.getbbox() is not None
    assert overlay.tobytes() == expected.tobytes()
    assert (
        title_overlay(settings.model_copy(update={"bottom_text": ""}), 3)
        .crop((0, HEIGHT - 320, WIDTH, HEIGHT))
        .getbbox()
        is None
    )


def test_custom_header_changes_the_overlay_and_keeps_shot_identity():
    settings = ShortsSettings(
        player_names="Match", shot_names={3: "Player"}, top_text=" Club  Final ", bottom_text=""
    )
    assert settings.top_text == "Club Final"
    assert shot_title(settings, 3) == "Player - Shot 03"
    assert shot_filename(settings, 3) == "Player - Shot 03.mp4"

    overlay = title_overlay(settings, 3)
    assert (
        overlay.tobytes()
        == title_overlay(ShortsSettings(player_names="Club Final", bottom_text=""), 3).tobytes()
    )
    assert overlay.tobytes() != title_overlay(settings, 4).tobytes()


@pytest.mark.parametrize("replay", [False, True])
def test_number_toggle_keeps_multiline_title_and_file_identity(replay):
    settings = ShortsSettings(
        player_names="Match", top_text="Final\nBlue", show_shot_number=False, bottom_text=""
    )
    image = title_overlay(settings, 3, replay=replay)
    assert image.tobytes() == title_overlay(settings, 4, replay=replay).tobytes()
    numbered = settings.model_copy(update={"show_shot_number": True})
    assert image.tobytes() != title_overlay(numbered, 3, replay=replay).tobytes()
    assert shot_filename(settings, 3) == "Match - Shot 03.mp4"
    assert image.getbbox()[3] > settings.title_y + settings.name_size


def test_long_footer_fits_the_canvas():
    footer = "W" * 160
    settings = ShortsSettings(player_names="Match", bottom_text=footer)
    image = title_overlay(settings, 3)
    box = image.crop((0, HEIGHT - 320, WIDTH, HEIGHT)).getbbox()
    assert box is not None
    assert 40 <= box[0] < box[2] <= WIDTH - 40


@pytest.mark.parametrize("field", ["top_text", "bottom_text"])
def test_overlay_text_has_a_length_limit(field):
    with pytest.raises(ValidationError):
        ShortsSettings.model_validate({"player_names": "Match", field: "x" * 161})


def test_resumed_old_batch_keeps_original_footer_and_presentation(saved_shorts, monkeypatch):
    config, store, result = saved_shorts
    rendered = []

    def render(result, shot, settings, output, config):
        rendered.append(
            (shot.shot_id, settings.top_text, settings.bottom_text, settings.presentation)
        )
        if shot.shot_id == 3 and len(rendered) == 2:
            raise RuntimeError("Simulate interruption")
        test_shorts.fake_render(result, shot, settings, output, config)

    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", render)
    manager = ShortsManager(config, store)
    try:
        settings = ShortsSettings(player_names="Match", bottom_text="", presentation="single")
        started = manager.submit(result.job_id, settings)
        batch_id = started["batch_id"]
        failed = test_shorts.wait_batch(manager, result.job_id, batch_id)
        assert failed["status"] == "failed"
        directory = manager.directory(result.job_id, batch_id)
        manifest = directory / "manifest.json"
        old = json.loads(manifest.read_text("utf-8"))
        del (
            old["settings"]["top_text"],
            old["settings"]["bottom_text"],
            old["settings"]["presentation"],
        )
        manifest.write_text(json.dumps(old), encoding="utf-8")

        manager.resume(result.job_id, batch_id)
        resumed = test_shorts.wait_batch(manager, result.job_id, batch_id)
        assert resumed["status"] == "completed"
        assert resumed["clips"][0] == failed["clips"][0]
        assert resumed["settings"] == old["settings"]
        assert rendered == [(1, "", "", "single"), (3, "", "", "single"), (3, "", "", "single")]
    finally:
        manager.close()
