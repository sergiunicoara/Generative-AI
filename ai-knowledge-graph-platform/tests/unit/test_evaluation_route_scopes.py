"""Every /evaluation route needs the "read" scope, as /kpis does (offline: no database, no model)."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.auth.dependencies import get_current_user
from api.routes import evaluation, kpis

ROUTES = [
    ("get", "/evaluation/summary"),
    ("post", "/evaluation/retrieval-trajectory/score"),
    ("post", "/evaluation/retrieval-stages/score"),
]


def _client(scope: str) -> TestClient:
    app = FastAPI()
    app.include_router(evaluation.router, prefix="/evaluation")
    app.include_router(kpis.router, prefix="/kpis")
    app.dependency_overrides[get_current_user] = lambda: {"sub": "u", "tenant": "aerospace", "scope": scope}
    return TestClient(app)


@pytest.mark.parametrize("method, path", ROUTES)
@pytest.mark.parametrize("scope", ["", "write ingest"])
def test_a_token_without_the_read_scope_is_refused(method, path, scope):
    response = _client(scope).request(method, path, json={} if method == "post" else None)
    assert response.status_code == 403 and "read" in response.json()["detail"]


def test_the_summary_is_served_to_a_read_token_for_its_own_tenant_like_the_kpi_summary():
    summary = AsyncMock(return_value={"ok": True})
    with patch("graphrag.business_matrix.kpi_tracker.KPITracker.get_summary", summary):
        client = _client("read")
        first, second = client.get("/evaluation/summary"), client.get("/kpis/summary")
    assert first.status_code == second.status_code == 200 and first.json() == second.json() == {"ok": True}
    assert [call.kwargs["tenant"] for call in summary.await_args_list] == ["aerospace", "aerospace"]
