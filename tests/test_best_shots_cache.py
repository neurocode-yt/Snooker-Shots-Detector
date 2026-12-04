from snooker_ai.best_shots import service
from snooker_ai.config import Config
from snooker_ai.jobs.store import JobStore
from snooker_ai.types import AnalysisResult, ShotRecord, VideoMetadata


def test_detection_cache_tracks_saved_edits_without_changing_selection(tmp_path, monkeypatch):
    source = tmp_path / "match.mp4"
    source.write_bytes(b"fake source")
    store = JobStore(Config({"paths": {"jobs_dir": str(tmp_path / "jobs")}}))
    job_id = store.create(source)
    result = AnalysisResult(
        job_id=job_id,
        source_path=str(source),
        metadata=VideoMetadata(path=str(source), duration=30),
        shots=[
            ShotRecord(shot_id=1, clip_start=0, cue_strike=2, clip_end=5),
            ShotRecord(shot_id=2, clip_start=10, cue_strike=12, clip_end=16),
        ],
    )
    store.save_analysis(result)
    store.update_progress(job_id, 1, "ready_for_review", "Saved shots", shots_detected=2)
    saved_before = store.load_selection_analysis(job_id).model_dump()
    scans = []

    def detect(saved):
        ids = [shot.shot_id for shot in saved.shots if shot.included]
        scans.append(ids)
        return {
            "eligible_shots": len(ids),
            "analyzed_shots": len(ids),
            "shots": [{"shot_id": shot_id} for shot_id in ids],
        }

    monkeypatch.setattr(service, "detect_best_shots", detect)
    assert service.best_shots_for_job(store, job_id, 1)["shots"] == [
        {"shot_id": 1, "player_id": None}
    ]
    assert service.best_shots_for_job(store, job_id, 2)["shots"] == [
        {"shot_id": 1, "player_id": None},
        {"shot_id": 2, "player_id": None},
    ]
    assert scans == [[1, 2]]
    assert store.load_selection_analysis(job_id).model_dump() == saved_before

    result.shots[0].included = False
    store.save_analysis(result)
    assert service.best_shots_for_job(store, job_id, 2)["shots"] == [
        {"shot_id": 2, "player_id": None}
    ]
    assert scans == [[1, 2], [2]]
