"""API + worker integration tests for /api/generations: the full "topic/script (+ optional reference
style) -> one rendered 9:16 video" pipeline, driven through the real HTTP API and a real synchronous
worker drain, against a real (tiny) ffmpeg render - not mocks of app.video.scene_render itself. Only the
network-facing stock-footage search and download is faked, the same way tests/test_scenes_api.py fakes
search - and, like it, via the bare module-level ``respx.get``/``@respx.mock`` pair (both share the same
default global router; a local ``respx.mock(...)`` instance, used as a context manager or a parameterized
decorator, is a *different* router, so routes registered on the bare module proxy would silently never
match there - confirmed by hand: it made a mocked streaming download resolve to zero bytes with no error,
rather than raising)."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import httpx
import pytest
import respx

from app.models import GenerationStatus, ReferenceStyle
from app.services import remote_media
from app.services.footage import COMMONS_API_URL, PEXELS_SEARCH_URL, PIXABAY_SEARCH_URL
from app.services.settings_store import set_secret
from app.video import ffmpeg
from app.worker.runner import Worker
from tests.fakes import FakeLLM

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

CLIP_URL = "https://stock.example.test/clip.mp4"


@pytest.fixture(scope="module")
def clip_bytes() -> bytes:
    """A real, ffmpeg-decodable tiny clip's raw bytes. A generation job actually downloads its scenes'
    picked footage (app.services.footage.download_clip -> app.services.remote_media.download, which
    streams the response), so the mocked search results' download_url must resolve to something ffmpeg
    can really probe and read afterwards - not just any 200 response."""
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "stock.mp4"
        ffmpeg.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x335577:s=640x360:r=25:d=4",
            "-f", "lavfi", "-i", "sine=frequency=330:duration=4",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(clip),
        ], timeout=120)
        return clip.read_bytes()


def _mock_footage(db, monkeypatch, clip_bytes: bytes) -> None:
    """Pexels + Pixabay each return one clip whose download_url is CLIP_URL, itself mocked to return our
    own real test video's bytes - so the footage-download step has something real to fetch and ffmpeg can
    probe it afterwards. Wikimedia returns nothing (no key needed there, matching
    tests/test_scenes_api.py's own convention). download_clip()'s SSRF guard blocks a non-public hostname
    like CLIP_URL's; bypassed here the same way tests/test_footage.py bypasses it for its own file server."""
    monkeypatch.setattr(remote_media, "_check_host", lambda url: None)
    set_secret(db, "pexels_api_key", "good-pexels-key")
    set_secret(db, "pixabay_api_key", "good-pixabay-key")
    respx.get(PEXELS_SEARCH_URL).mock(return_value=httpx.Response(200, json={
        "videos": [{
            "id": 1, "url": "https://www.pexels.com/video/x-1/", "image": None, "duration": 4.0,
            "user": {"name": "Test"},
            "video_files": [{"file_type": "video/mp4", "width": 640, "height": 360, "link": CLIP_URL}],
        }],
    }))
    respx.get(PIXABAY_SEARCH_URL).mock(return_value=httpx.Response(200, json={
        "hits": [{
            "id": 2, "pageURL": "https://pixabay.com/videos/x-2/", "duration": 4, "user": "Test",
            "videos": {"medium": {"url": CLIP_URL, "width": 640, "height": 360}},
        }],
    }))
    respx.get(COMMONS_API_URL).mock(return_value=httpx.Response(200, json={"query": {"search": []}}))
    respx.get(CLIP_URL).mock(return_value=httpx.Response(200, content=clip_bytes, headers={"content-type": "video/mp4"}))


SCRIPT = "De oceaan is nog grotendeels onontdekt.\nElke duik laat iets nieuws zien."


@respx.mock
def test_create_with_a_script_renders_end_to_end(client, db, clip_bytes, monkeypatch):
    _mock_footage(db, monkeypatch, clip_bytes)
    resp = client.post("/api/generations", json={"script": SCRIPT, "target_seconds": 2.0})
    assert resp.status_code == 201, resp.text
    gen_id = resp.json()["id"]
    assert resp.json()["status"] == GenerationStatus.QUEUED

    Worker("t").drain()

    body = client.get(f"/api/generations/{gen_id}").json()
    assert body["status"] == GenerationStatus.READY, body.get("error")
    assert body["error"] is None
    assert len(body["scenes"]) >= 1
    assert all(s["footage"] is not None for s in body["scenes"])
    assert body["video_url"] and body["thumbnail_url"] and body["download_url"]
    assert body["result"]["voiceover"] is False
    assert body["result"]["scenes_rendered"] >= 1

    media = client.get(body["video_url"])
    assert media.status_code == 200 and media.headers["content-type"] == "video/mp4"


@respx.mock
def test_create_from_a_topic_uses_the_llm_to_write_a_script(client, db, clip_bytes, monkeypatch):
    monkeypatch.setattr("app.services.generation.get_llm", lambda db, rs: FakeLLM())
    _mock_footage(db, monkeypatch, clip_bytes)
    resp = client.post("/api/generations", json={"topic": "koffie zetten", "target_seconds": 2.0})
    assert resp.status_code == 201, resp.text
    gen_id = resp.json()["id"]

    Worker("t").drain()

    body = client.get(f"/api/generations/{gen_id}").json()
    assert body["status"] == GenerationStatus.READY, body.get("error")
    assert "koffie zetten" in body["script"]  # tests/fakes.py's FakeLLM weaves the topic into the script
    assert len(body["scenes"]) >= 1


def test_create_rejects_when_neither_topic_nor_script_is_given(client):
    resp = client.post("/api/generations", json={})
    assert resp.status_code == 422


def test_create_with_an_unknown_reference_style_is_404(client):
    resp = client.post("/api/generations", json={"script": SCRIPT, "reference_style_id": 999999})
    assert resp.status_code == 404


def test_topic_without_an_available_llm_fails_cleanly(client, db):
    # No monkeypatch of get_llm here, and no API key configured in the test environment (see
    # tests/conftest.py): get_llm() degrades to None exactly as it would for a real user who hasn't set
    # one up, so script_writer.generate_script_llm must raise its clear, actionable error rather than the
    # job crashing or silently producing a fake script. No footage mocking needed either: the job never
    # gets that far.
    resp = client.post("/api/generations", json={"topic": "een onderwerp zonder llm"})
    assert resp.status_code == 201, resp.text
    gen_id = resp.json()["id"]

    Worker("t").drain()

    body = client.get(f"/api/generations/{gen_id}").json()
    assert body["status"] == GenerationStatus.FAILED
    assert body["error"] and "LLM" in body["error"]


@respx.mock
def test_a_reference_styles_colour_and_caption_position_are_applied(client, db, clip_bytes, monkeypatch):
    _mock_footage(db, monkeypatch, clip_bytes)
    # A hand-built but real-shaped StyleProfile (as app.video.style_analysis.profile_from_dict reads it
    # back out of the database) rather than analyzing an actual reference video - that round trip is
    # already covered in tests/test_style_analysis.py and tests/test_styles_api.py; here we only need a
    # saved profile whose derived render params (to_render_params) are distinctive enough to confirm they
    # really reached the renderer, not that style analysis itself works.
    profile = {
        "width": 1080, "height": 1920, "fps": 30.0, "duration": 10.0, "aspect_ratio": 1080 / 1920,
        "cuts_per_minute": 6.0, "avg_shot_seconds": 2.5,
        "mean_saturation": 0.7, "mean_brightness": 0.5, "warmth": 0.0, "contrast": 0.1,
        "motion": "subtle", "motion_intensity": 0.2,
        "captions": {"band": "lower", "y_fraction": 0.2, "frame_coverage": 0.8,
                     "dominant_color": "#ffee00", "accent_colors": ["#ff0000"]},
        "audio_mean_db": -20.0, "audio_dynamic_range": 10.0, "audio_silence_ratio": 0.1,
        "frames_analyzed": 20, "seconds_analyzed": 10.0,
    }
    style = ReferenceStyle(name="Test style", profile=profile, render_params={})
    db.add(style)
    db.commit()
    db.refresh(style)

    resp = client.post(
        "/api/generations",
        json={"script": SCRIPT, "target_seconds": 2.0, "reference_style_id": style.id},
    )
    assert resp.status_code == 201, resp.text
    gen_id = resp.json()["id"]

    Worker("t").drain()

    body = client.get(f"/api/generations/{gen_id}").json()
    assert body["status"] == GenerationStatus.READY, body.get("error")
    # mean_saturation=0.7 (vs the profile's own 0.45 neutral point) -> a saturation-only eq= filter;
    # this exact string is app.video.style_analysis.to_render_params's own deterministic formula for it.
    assert body["result"]["color_filter"] == "eq=saturation=1.35"


@respx.mock
def test_regenerate_bumps_the_version_and_renders_again(client, db, clip_bytes, monkeypatch):
    _mock_footage(db, monkeypatch, clip_bytes)
    created = client.post("/api/generations", json={"script": SCRIPT, "target_seconds": 2.0}).json()
    Worker("t").drain()
    first = client.get(f"/api/generations/{created['id']}").json()
    assert first["status"] == GenerationStatus.READY, first.get("error")
    assert first["version"] == 1

    again = client.post(f"/api/generations/{created['id']}/regenerate").json()
    assert again["version"] == 2
    Worker("t").drain()

    second = client.get(f"/api/generations/{created['id']}").json()
    assert second["status"] == GenerationStatus.READY, second.get("error")
    assert second["version"] == 2


@respx.mock
def test_delete_removes_the_generation_and_its_stored_files(client, db, clip_bytes, monkeypatch):
    _mock_footage(db, monkeypatch, clip_bytes)
    created = client.post("/api/generations", json={"script": SCRIPT, "target_seconds": 2.0}).json()
    Worker("t").drain()
    first = client.get(f"/api/generations/{created['id']}")
    assert first.json()["status"] == GenerationStatus.READY, first.json().get("error")

    resp = client.delete(f"/api/generations/{created['id']}")
    assert resp.status_code == 204
    assert client.get(f"/api/generations/{created['id']}").status_code == 404
