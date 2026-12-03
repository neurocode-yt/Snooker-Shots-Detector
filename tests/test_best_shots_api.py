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
        call(sentinel.store, "processed-match", 5),
        call(sentinel.store, "processed-match", 3),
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
