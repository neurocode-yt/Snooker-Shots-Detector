"""Render an approved Shorts selection from saved shot IDs and reviewed trims."""

import argparse
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from snooker_ai.config import default_config
from snooker_ai.rendering.shorts import PRESETS, ShortsSettings, render_short, shot_filename
from snooker_ai.types import AnalysisResult, ShotRecord
from tools.shorts_shortlist import shorts_exclusion


class Pick(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    shot_id: int
    cue_strike: float
    player: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    clip_start: float | None = None
    clip_end: float | None = None


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job_id: str
    match: str
    shots: list[Pick] = Field(min_length=1)


def approved_shots(result: AnalysisResult, selection: Selection) -> list[tuple[Pick, ShotRecord]]:
    """Bind reviewed picks to the saved timeline before starting a render."""
    if selection.job_id != result.job_id:
        raise ValueError("Selection belongs to a different processed job")
    picks = [pick.shot_id for pick in selection.shots]
    if len(set(picks)) != len(picks):
        raise ValueError("Each shot must appear once in the selection")

    by_id = {shot.shot_id: shot for shot in result.shots}
    duration = result.metadata.duration or result.original_duration
    approved = []
    for pick in selection.shots:
        shot = by_id.get(pick.shot_id)
        if shot is None or shorts_exclusion(shot, duration) is not None:
            raise ValueError(f"Shot {pick.shot_id} is unavailable for Shorts")
        if abs(shot.cue_strike - pick.cue_strike) > 0.025:
            raise ValueError(f"Shot {pick.shot_id} strike changed since review")
        start = shot.clip_start if pick.clip_start is None else pick.clip_start
        end = shot.clip_end if pick.clip_end is None else pick.clip_end
        if not 0 <= start <= shot.cue_strike < end <= duration + 0.05:
            raise ValueError(f"Shot {pick.shot_id} has invalid reviewed trim")
        reviewed = shot.model_copy(
            update={
                "clip_start": start,
                "clip_start_timestamp": start,
                "clip_end": end,
                "clip_end_timestamp": end,
            }
        )
        approved.append((pick, reviewed))
    return approved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path, help="Processed job's timeline.json")
    parser.add_argument("selection", type=Path, help="Reviewed selection JSON")
    parser.add_argument("output_dir", type=Path, help="Directory for the individual MP4s")
    args = parser.parse_args()

    try:
        result = AnalysisResult.model_validate_json(args.timeline.read_bytes())
        selection = Selection.model_validate_json(args.selection.read_bytes())
        shots = approved_shots(result, selection)
        preset = "snooker"
        style = {key: value for key, value in PRESETS[preset].items() if key != "label"}
        style["video_zoom"] = 1.18
        settings = ShortsSettings(
            player_names=selection.match,
            shot_names={pick.shot_id: pick.player for pick, _ in shots},
            preset=preset,
            **style,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = default_config()
    for rank, (pick, shot) in enumerate(shots, 1):
        output = args.output_dir / f"{rank:02d} - {shot_filename(settings, pick.shot_id)}"
        render_short(result, shot, settings, output, config)
        print(output, flush=True)


if __name__ == "__main__":
    main()
