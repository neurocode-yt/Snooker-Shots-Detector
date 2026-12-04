from __future__ import annotations

from snooker_ai.best_shots import player_names
from snooker_ai.types import AnalysisResult, VideoMetadata


def _result(path: str, title: str = "") -> AnalysisResult:
    return AnalysisResult(
        job_id="match",
        source_path=path,
        metadata=VideoMetadata(path=path, probe_raw={"format": {"tags": {"title": title}}}),
    )


def test_uploaded_filename_recovers_both_player_names_without_ocr(monkeypatch):
    monkeypatch.setattr(player_names, "_scoreboard_names", lambda _: [])
    result = _result(
        r"G:\Snooker\20261202-131814_261d9a68986949788c826f56d5e12e9e_"
        "Thepchaiya_Un_Nooh_vs_Fergal_Quinn_-_2025_Qualifying_Round_1.mp4"
    )
    assert player_names.match_player_names(result) == ("Thepchaiya Un-Nooh", "Fergal Quinn")


def test_scoreboard_reorders_title_to_match_the_left_and_right_scores(monkeypatch):
    monkeypatch.setattr(
        player_names, "_scoreboard_names", lambda _: [("FERGAL QUINN", "THEPCHAIYA UN-NOOH")]
    )
    result = _result("video.mp4", "Thepchaiya Un-Nooh v. Fergal Quinn")
    assert player_names.match_player_names(result) == ("Fergal Quinn", "Thepchaiya Un-Nooh")


def test_same_pair_from_two_scoreboard_frames_can_supply_unknown_title(monkeypatch):
    monkeypatch.setattr(
        player_names,
        "_scoreboard_names",
        lambda _: [
            ("Mark Selby", "Matthew Selt"),
            ("", "Matthew Selt"),
            ("Mark Selby", "Matthew Selt"),
            ("Mark Selhy", "Matthew Selt"),
        ],
    )
    assert player_names.match_player_names(_result("video.mp4")) == ("Mark Selby", "Matthew Selt")


def test_ambiguous_scoreboard_without_title_leaves_manual_labels_unset(monkeypatch):
    monkeypatch.setattr(
        player_names,
        "_scoreboard_names",
        lambda _: [("Mark Selby", "Matthew Selt"), ("Matthew Selt", "Mark Selby")],
    )
    assert player_names.match_player_names(_result("Round 2 highlights.mp4")) == ("", "")


def test_explicit_matchup_title_takes_priority_over_other_title_sources(monkeypatch):
    monkeypatch.setattr(player_names, "_scoreboard_names", lambda _: [])
    result = _result("Shaun_Murphy_vs_Jack_Lisowski.mp4", "Neil Robertson vs John Higgins")
    assert player_names.match_player_names(
        result, source_name="Mark Selby vs Luca Brecel [Final]"
    ) == ("Mark Selby", "Luca Brecel")
