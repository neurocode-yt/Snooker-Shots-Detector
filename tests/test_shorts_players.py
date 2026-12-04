"""Player-scoped Shorts suggestions and rendering stay local to the dialog."""

from fastapi.testclient import TestClient

from apps.api.main import create_app
from snooker_ai.best_shots.player_catalog import MatchPlayers
from snooker_ai.best_shots import service
from tests import test_shorts

saved_shorts = test_shorts.saved_shorts


def test_filtering_creates_only_the_selected_players_clips(saved_shorts, monkeypatch):
    config, store, result = saved_shorts
    catalog = MatchPlayers(("Thepchaiya Un-Nooh", "Fergal Quinn"), {1: "left", 3: "right"})
    monkeypatch.setattr("apps.api.shorts.match_player_catalog", lambda *_: catalog)
    monkeypatch.setattr("snooker_ai.rendering.shorts.match_player_catalog", lambda *_: catalog)
    monkeypatch.setattr("snooker_ai.rendering.shorts.render_short", test_shorts.fake_render)

    timeline_before = store.load_selection_analysis(result.job_id).model_dump()
    with TestClient(create_app(config)) as client:
        base = f"/api/jobs/{result.job_id}/shorts"
        setup = client.get(base)
        assert setup.json()["players"] == [
            {"id": "left", "name": "Thepchaiya Un-Nooh"},
            {"id": "right", "name": "Fergal Quinn"},
        ]
        assert [(s["shot_id"], s["player_id"]) for s in setup.json()["shots"]] == [
            (1, "left"),
            (3, "right"),
        ]

        response = client.post(base, json={"player_names": "Thepchaiya", "player_id": "left"})
        assert response.status_code == 202
        batch_id = response.json()["batch_id"]
        batch = test_shorts.wait_batch(client.app.state.shorts_manager, result.job_id, batch_id)
        assert batch["total"] == 1
        assert [clip["shot_id"] for clip in batch["clips"]] == [1]
        data = client.get(f"{base}/{batch_id}").json()
        assert data["clips"][0]["player_id"] == "left"
        assert client.get(f"{base}/{batch_id}/clips/3").status_code == 404
        assert client.get(base).json()["selection_changed"] is False

    assert store.load_selection_analysis(result.job_id).model_dump() == timeline_before


def test_player_filter_applies_before_best_shot_limit(saved_shorts, monkeypatch):
    _, store, result = saved_shorts
    catalog = MatchPlayers(("Thepchaiya Un-Nooh", "Fergal Quinn"), {1: "left", 3: "right"})
    scanned = []

    def detect(saved):
        scanned.append(saved.job_id)
        return {"shots": [{"shot_id": 1}, {"shot_id": 3}, {"shot_id": 2}]}

    monkeypatch.setattr(service, "match_player_catalog", lambda *_: catalog)
    monkeypatch.setattr(service, "detect_best_shots", detect)
    assert service.best_shots_for_job(store, result.job_id, 1)["shots"] == [
        {"shot_id": 1, "player_id": "left"},
    ]
    assert service.best_shots_for_job(store, result.job_id, 1, "right")["shots"] == [
        {"shot_id": 3, "player_id": "right"},
    ]
    assert scanned == [result.job_id]
