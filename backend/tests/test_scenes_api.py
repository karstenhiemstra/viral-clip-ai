"""API tests for /api/scenes/plan."""

from __future__ import annotations

import httpx
import respx

from app.services.footage import COMMONS_API_URL, PEXELS_SEARCH_URL, PIXABAY_SEARCH_URL
from app.services.settings_store import set_secret
from tests.test_footage import PEXELS_RESPONSE, PIXABAY_RESPONSE


def _mock_all_footage_sources():
    respx.get(PEXELS_SEARCH_URL).mock(return_value=httpx.Response(200, json=PEXELS_RESPONSE))
    respx.get(PIXABAY_SEARCH_URL).mock(return_value=httpx.Response(200, json=PIXABAY_RESPONSE))
    respx.get(COMMONS_API_URL).mock(return_value=httpx.Response(200, json={"query": {"search": []}}))


@respx.mock
def test_plan_endpoint_returns_scenes_with_footage(client, db):
    set_secret(db, "pexels_api_key", "good-pexels-key")
    set_secret(db, "pixabay_api_key", "good-pixabay-key")
    _mock_all_footage_sources()

    resp = client.post(
        "/api/scenes/plan",
        json={"script": "Orcas hunt near the coast.\nThe boat follows at a distance.", "use_llm": False, "target_seconds": 3.0},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["scenes"]) == 2
    assert all(s["footage"] is not None for s in body["scenes"])
    assert body["used_llm"] is False


@respx.mock
def test_plan_endpoint_uses_the_shot_seconds_from_a_saved_style(client, db):
    _mock_all_footage_sources()
    # Build the ReferenceStyle row directly: analyzing a real reference video isn't the point of this test
    # (that's covered in tests/test_styles_api.py) - here we only need a saved shot_seconds to pick up.
    from app.models import ReferenceStyle

    row = ReferenceStyle(name="Test style", profile={}, render_params={"shot_seconds": 5.5})
    db.add(row)
    db.commit()
    db.refresh(row)

    resp = client.post(
        "/api/scenes/plan",
        json={"script": "One short beat.\nAnother short beat.\nA third one here.", "use_llm": False, "reference_style_id": row.id},
    )
    assert resp.status_code == 200, resp.text
    # can't observe target_seconds directly, but scenes should have merged toward ~5.5s rather than ~3s
    body = resp.json()
    assert len(body["scenes"]) <= 2


def test_plan_endpoint_unknown_style_is_404(client):
    resp = client.post("/api/scenes/plan", json={"script": "Hello.", "reference_style_id": 999999, "use_llm": False})
    assert resp.status_code == 404


@respx.mock
def test_plan_endpoint_handles_a_whitespace_only_script(client):
    _mock_all_footage_sources()
    resp = client.post("/api/scenes/plan", json={"script": "   \n\n  ", "use_llm": False})
    assert resp.status_code == 200
    assert resp.json()["scenes"] == []


def test_plan_endpoint_rejects_a_truly_empty_script(client):
    resp = client.post("/api/scenes/plan", json={"script": "", "use_llm": False})
    assert resp.status_code == 422
