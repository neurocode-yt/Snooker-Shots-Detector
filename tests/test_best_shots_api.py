"""HTTP contract for on-demand Best Shots detection."""

from types import SimpleNamespace
from unittest.mock import Mock, call, sentinel

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api import shorts as shorts_api

ROUTE = "/api/jobs/processed-match/shorts/best-shots"


@pytest.fixture
def endpoint(monkeypatch):
    app = FastAPI()
    detect = Mock(return_value={"shots": [], "analyzed_shots": 17, "eligible_shots": 17})
    monkeypatch.setattr(shorts_api, "best_shots_for_job", detect)
    shorts_api.install_shorts_routes(app, SimpleNamespace(store=sentinel.store), Mock(), Mock())
    return TestClient(app), detect


def test_best_shots_returns_detection_result_with_requested_limit(endpoint):
    client, detect = endpoint

    default = client.get(ROUTE)
    custom = client.get(ROUTE, params={"limit": 3})

    assert default.status_code == custom.status_code == 200
    assert default.json() == custom.json() == detect.return_value
    assert detect.call_args_list == [
        call(sentinel.store, "processed-match", 5, None),
        call(sentinel.store, "processed-match", 3, None),
    ]


@pytest.mark.parametrize("limit", [0, 21, "many"])
def test_invalid_limits_are_rejected_before_detection(endpoint, limit):
    client, detect = endpoint

    response = client.get(ROUTE, params={"limit": limit})

    assert response.status_code == 422
    detect.assert_not_called()


def test_concurrent_detection_reports_conflict(endpoint):
    client, detect = endpoint
    detect.side_effect = shorts_api.BestShotsBusy("Best Shots detection is already running")

    response = client.get(ROUTE)

    assert response.status_code == 409
    assert response.json() == {"detail": "Best Shots detection is already running"}


def test_playback_bounds_include_a_measured_safety_leave_without_recomputing(endpoint):
    client, detect = endpoint
    suggestions = [
        {
            "shot_id": 120,
            "cue_strike": 5060,
            "clip_start": 5058,
            "clip_end": 5063,
            "observed_stop": 5069.25,
        },
        {
            "shot_id": 65,
            "cue_strike": 2941,
            "clip_start": 2939,
            "clip_end": 2946,
            "observed_stop": 2976,
        },
        {"shot_id": 122, "cue_strike": 5101, "clip_start": 5099, "clip_end": 5108},
    ]
    detect.return_value["shots"] = suggestions

    response = client.get(ROUTE)

    assert response.status_code == 200
    assert [(shot["preview_start"], shot["preview_end"]) for shot in response.json()["shots"]] == [
        (5058, 5069.25),
        (2939, 2946),
        (5099, 5108),
    ]
    assert all("preview_end" not in shot for shot in suggestions)


def test_best_shots_passes_player_filter_and_rejects_unknown_players(endpoint):
    client, detect = endpoint
    assert client.get(ROUTE, params={"player_id": "right"}).status_code == 200
    detect.assert_called_once_with(sentinel.store, "processed-match", 5, "right")
    assert client.get(ROUTE, params={"player_id": "arbitrary name"}).status_code == 422
    assert detect.call_count == 1
