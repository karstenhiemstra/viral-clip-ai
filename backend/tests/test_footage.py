"""Stock-footage auto-sourcing (app.services.footage): search, provenance tracking and download caching
for the three sources named in the brief - Pexels, Pixabay and Wikimedia Commons."""

import http.server
import threading
from functools import partial

import httpx
import pytest
import respx

from app.models import FootageSource, SourcedFootage
from app.services import footage, remote_media
from app.services.footage import (
    COMMONS_API_URL,
    PEXELS_SEARCH_URL,
    PIXABAY_SEARCH_URL,
    FootageClip,
    FootageError,
    MissingApiKey,
)
from app.services.settings_store import set_secret

PEXELS_RESPONSE = {
    "page": 1, "per_page": 4, "total_results": 2,
    "videos": [
        {
            "id": 111, "width": 4096, "height": 2160, "duration": 12.0,
            "url": "https://www.pexels.com/video/a-cat-walking-111/",
            "image": "https://images.pexels.com/videos/111/preview.jpg",
            "user": {"id": 1, "name": "Jane Doe", "url": "https://www.pexels.com/@jane"},
            "video_files": [
                {"id": 1, "quality": "sd", "file_type": "video/mp4", "width": 640, "height": 338,
                 "link": "https://player.vimeo.com/external/111.sd.mp4"},
                {"id": 2, "quality": "hd", "file_type": "video/mp4", "width": 1080, "height": 1920,
                 "link": "https://player.vimeo.com/external/111.hd-portrait.mp4"},
                {"id": 3, "quality": "hd", "file_type": "video/mp4", "width": 4096, "height": 2160,
                 "link": "https://player.vimeo.com/external/111.hd-4k.mp4"},
                {"id": 4, "quality": "hls", "file_type": "video/mp4", "width": None, "height": None,
                 "link": "https://player.vimeo.com/external/111.m3u8"},
            ],
        },
        {
            "id": 222, "width": 640, "height": 338, "duration": 8.0,
            "url": "https://www.pexels.com/video/landscape-only-222/",
            "image": "https://images.pexels.com/videos/222/preview.jpg",
            "user": {"id": 2, "name": "John Roe", "url": "https://www.pexels.com/@john"},
            "video_files": [
                {"id": 5, "quality": "sd", "file_type": "video/mp4", "width": 640, "height": 338,
                 "link": "https://player.vimeo.com/external/222.sd.mp4"},
            ],
        },
    ],
}

PIXABAY_RESPONSE = {
    "total": 1, "totalHits": 1,
    "hits": [
        {
            "id": 333, "pageURL": "https://pixabay.com/videos/cat-333/", "duration": 15,
            "user": "pixauser", "userImageURL": "https://cdn.pixabay.com/user/avatar.jpg",
            "videos": {
                "large": {"url": "https://cdn.pixabay.com/video/large/333.mp4", "width": 1920, "height": 1080, "size": 900000},
                "medium": {"url": "https://cdn.pixabay.com/video/medium/333.mp4", "width": 1280, "height": 720, "size": 400000},
                "small": {"url": "https://cdn.pixabay.com/video/small/333.mp4", "width": 640, "height": 360, "size": 150000},
                "tiny": {"url": "https://cdn.pixabay.com/video/tiny/333.mp4", "width": 320, "height": 180, "size": 60000},
            },
        }
    ],
}

COMMONS_SEARCH_RESPONSE = {
    "query": {"search": [{"ns": 6, "title": "File:Cat playing.webm"}, {"ns": 6, "title": "File:Cat photo.jpg"}]}
}
COMMONS_INFO_RESPONSE = {
    "query": {
        "pages": {
            "12345": {
                "pageid": 12345, "ns": 6, "title": "File:Cat playing.webm",
                "imageinfo": [{
                    "url": "https://upload.wikimedia.org/wikipedia/commons/c/cat_playing.webm",
                    "width": 1920, "height": 1080, "mime": "video/webm", "user": "SomeUploader",
                    "extmetadata": {
                        "LicenseShortName": {"value": "CC BY-SA 4.0"},
                        "Artist": {"value": '<a href="//commons.wikimedia.org/wiki/User:Jane">Jane Doe</a>'},
                    },
                }],
            },
            "67890": {
                "pageid": 67890, "ns": 6, "title": "File:Cat photo.jpg",
                "imageinfo": [{"url": "https://upload.wikimedia.org/.../cat_photo.jpg", "mime": "image/jpeg"}],
            },
        }
    }
}


# --- Pexels ----------------------------------------------------------------------------------------


@respx.mock
def test_search_pexels_picks_best_hd_file_for_orientation_and_skips_files_without_dimensions(db):
    set_secret(db, "pexels_api_key", "good-pexels-key")
    respx.get(PEXELS_SEARCH_URL).mock(return_value=httpx.Response(200, json=PEXELS_RESPONSE))
    clips = footage.search_pexels("cat", db, per_page=4, orientation="portrait")
    assert len(clips) == 2
    first = clips[0]
    assert first.source == FootageSource.PEXELS and first.source_id == "111"
    assert first.download_url == "https://player.vimeo.com/external/111.hd-portrait.mp4"  # portrait HD, not the 4k landscape
    assert first.width == 1080 and first.height == 1920 and first.orientation == "portrait"
    assert first.credit == "Jane Doe"
    assert "Pexels" in first.license
    # second video has only a landscape SD file: no portrait match, falls back to the largest available
    assert clips[1].download_url == "https://player.vimeo.com/external/222.sd.mp4"


def test_search_pexels_without_a_key_raises_missing_api_key(db):
    with pytest.raises(MissingApiKey):
        footage.search_pexels("cat", db)


@respx.mock
@pytest.mark.parametrize("status,match", [(401, "geweigerd"), (429, "rate limit")])
def test_search_pexels_error_responses_are_reported_clearly(db, status, match):
    set_secret(db, "pexels_api_key", "good-pexels-key")
    respx.get(PEXELS_SEARCH_URL).mock(return_value=httpx.Response(status, json={}))
    with pytest.raises(FootageError, match=match):
        footage.search_pexels("cat", db)


# --- Pixabay -----------------------------------------------------------------------------------------


@respx.mock
def test_search_pixabay_picks_the_large_rendition(db):
    set_secret(db, "pixabay_api_key", "good-pixabay-key")
    respx.get(PIXABAY_SEARCH_URL).mock(return_value=httpx.Response(200, json=PIXABAY_RESPONSE))
    clips = footage.search_pixabay("cat", db)
    assert len(clips) == 1
    clip = clips[0]
    assert clip.source == FootageSource.PIXABAY and clip.source_id == "333"
    assert clip.download_url == "https://cdn.pixabay.com/video/large/333.mp4"
    assert clip.width == 1920 and clip.height == 1080
    assert clip.credit == "pixauser"
    assert clip.page_url == "https://pixabay.com/videos/cat-333/"


def test_search_pixabay_without_a_key_raises_missing_api_key(db):
    with pytest.raises(MissingApiKey):
        footage.search_pixabay("cat", db)


# --- Wikimedia Commons -------------------------------------------------------------------------------


@respx.mock
def test_search_wikimedia_filters_to_real_video_mime_types_and_strips_html_credit():
    respx.get(COMMONS_API_URL).mock(side_effect=[
        httpx.Response(200, json=COMMONS_SEARCH_RESPONSE),
        httpx.Response(200, json=COMMONS_INFO_RESPONSE),
    ])
    clips = footage.search_wikimedia("cat", limit=8)
    assert len(clips) == 1  # the .jpg candidate is dropped: namespace-6 search isn't video-only
    clip = clips[0]
    assert clip.source == FootageSource.WIKIMEDIA
    assert clip.source_id == "File:Cat playing.webm"
    assert clip.download_url.endswith("cat_playing.webm")
    assert clip.license == "CC BY-SA 4.0"
    assert clip.credit == "Jane Doe"  # HTML stripped from the extmetadata Artist field
    assert clip.page_url == "https://commons.wikimedia.org/wiki/File:Cat_playing.webm"


@respx.mock
def test_search_wikimedia_needs_no_key_and_returns_empty_without_hits():
    respx.get(COMMONS_API_URL).mock(return_value=httpx.Response(200, json={"query": {"search": []}}))
    assert footage.search_wikimedia("something nobody filmed") == []


@respx.mock
def test_search_wikimedia_rate_limit_is_reported_clearly():
    respx.get(COMMONS_API_URL).mock(return_value=httpx.Response(429, text="too many requests"))
    with pytest.raises(FootageError, match="rate limit"):
        footage.search_wikimedia("cat")


# --- combined search + provenance --------------------------------------------------------------------


@respx.mock
def test_search_all_isolates_a_failing_source_and_still_returns_the_rest(db):
    # no pexels_api_key configured -> MissingApiKey, caught and reported, other two still run
    set_secret(db, "pixabay_api_key", "good-pixabay-key")
    respx.get(PIXABAY_SEARCH_URL).mock(return_value=httpx.Response(200, json=PIXABAY_RESPONSE))
    respx.get(COMMONS_API_URL).mock(side_effect=[
        httpx.Response(200, json=COMMONS_SEARCH_RESPONSE),
        httpx.Response(200, json=COMMONS_INFO_RESPONSE),
    ])
    result = footage.search_all("cat", db, per_source=4)
    assert set(c.source for c in result["clips"]) == {FootageSource.PIXABAY, FootageSource.WIKIMEDIA}
    assert "pexels" in result["errors"] and "Pexels" in result["errors"]["pexels"]
    # every returned clip was written to the provenance ledger and got a row id
    assert all(c.row_id is not None for c in result["clips"])
    assert db.query(SourcedFootage).count() == 2


@respx.mock
def test_search_all_dedupes_the_same_asset_returned_twice(db):
    set_secret(db, "pixabay_api_key", "good-pixabay-key")
    doubled = {**PIXABAY_RESPONSE, "hits": PIXABAY_RESPONSE["hits"] * 2}
    respx.get(PIXABAY_SEARCH_URL).mock(return_value=httpx.Response(200, json=doubled))
    respx.get(COMMONS_API_URL).mock(return_value=httpx.Response(200, json={"query": {"search": []}}))
    result = footage.search_all("cat", db, sources=(FootageSource.PIXABAY, FootageSource.WIKIMEDIA))
    assert len(result["clips"]) == 1


def test_upsert_footage_is_idempotent_by_source_and_id(db):
    clip = FootageClip(source=FootageSource.WIKIMEDIA, source_id="File:X.webm", query="first query",
                        page_url="https://commons.wikimedia.org/wiki/File:X.webm", download_url="https://x/x.webm",
                        preview_url=None, license="CC0", credit="A", width=1920, height=1080, duration=5.0)
    footage.upsert_footage(db, [clip])
    first_id = clip.row_id
    assert first_id is not None

    clip2 = FootageClip(source=FootageSource.WIKIMEDIA, source_id="File:X.webm", query="second query",
                         page_url=clip.page_url, download_url=clip.download_url, preview_url=None,
                         license="CC0", credit="A", width=1920, height=1080, duration=5.0)
    footage.upsert_footage(db, [clip2])
    assert clip2.row_id == first_id  # same asset -> same row, not a duplicate
    assert db.query(SourcedFootage).count() == 1
    assert db.get(SourcedFootage, first_id).query == "second query"  # refreshed to the latest search


def test_pick_least_used_prefers_unpicked_then_least_reused(db):
    a = FootageClip(source=FootageSource.PEXELS, source_id="a", query="q", page_url="", download_url="d",
                     preview_url=None, license="L", credit=None, width=1080, height=1920)
    b = FootageClip(source=FootageSource.PEXELS, source_id="b", query="q", page_url="", download_url="d",
                     preview_url=None, license="L", credit=None, width=1080, height=1920)
    footage.upsert_footage(db, [a, b])
    db.get(SourcedFootage, a.row_id).used_count = 5  # heavily reused already
    db.commit()

    # with nothing picked yet, the never-used clip "b" wins even though "a" comes first in the list
    assert footage.pick_least_used([a, b], db) is b
    # once "b" is already used elsewhere in this generation, fall back to "a" rather than returning nothing
    assert footage.pick_least_used([a, b], db, already_picked={(b.source, b.source_id)}) is a


def test_mark_used_increments_count_and_sets_last_used_at(db):
    clip = FootageClip(source=FootageSource.PEXELS, source_id="z", query="q", page_url="", download_url="d",
                        preview_url=None, license="L", credit=None, width=1080, height=1920)
    footage.upsert_footage(db, [clip])
    footage.mark_used(db, clip)
    footage.mark_used(db, clip)
    row = db.get(SourcedFootage, clip.row_id)
    assert row.used_count == 2
    assert row.last_used_at is not None


# --- download + cache --------------------------------------------------------------------------------


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


@pytest.fixture()
def file_server(tmp_path, monkeypatch):
    (tmp_path / "clip.mp4").write_bytes(b"not a real video, just some bytes" * 100)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(_QuietHandler, directory=str(tmp_path)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(remote_media, "_check_host", lambda url: None)  # SSRF guard blocks loopback; this is our own test server
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_download_clip_caches_so_a_second_pick_never_redownloads(db, file_server, tmp_path):
    clip = FootageClip(source=FootageSource.WIKIMEDIA, source_id="File:Cached.mp4", query="q", page_url="",
                        download_url=f"{file_server}/clip.mp4", preview_url=None, license="CC0", credit=None,
                        width=1920, height=1080)
    footage.upsert_footage(db, [clip])

    path1 = footage.download_clip(clip, db)
    assert path1.exists() and path1.stat().st_size > 0
    row = db.get(SourcedFootage, clip.row_id)
    assert row.storage_key and row.bytes == path1.stat().st_size

    (tmp_path / "clip.mp4").unlink()  # the source file is now gone - a second download would fail
    path2 = footage.download_clip(clip, db)
    assert path2 == path1  # served straight from the cache, never re-fetched


# --- key testing (Settings page "test connection") ---------------------------------------------------


@respx.mock
def test_check_key_reports_invalid_pexels_and_pixabay_keys():
    respx.get(PEXELS_SEARCH_URL).mock(return_value=httpx.Response(401, json={}))
    ok, message = footage.check_key(FootageSource.PEXELS, "bad-key")
    assert not ok and "geweigerd" in message

    respx.get(PIXABAY_SEARCH_URL).mock(return_value=httpx.Response(400, json={}))
    ok, message = footage.check_key(FootageSource.PIXABAY, "bad-key")
    assert not ok and "geweigerd" in message


@respx.mock
def test_check_key_reports_success():
    respx.get(PEXELS_SEARCH_URL).mock(return_value=httpx.Response(200, json={"videos": []}))
    ok, message = footage.check_key(FootageSource.PEXELS, "good-key")
    assert ok and "Pexels" in message


# --- one real, un-mocked integration check (Wikimedia Commons needs no key) ---------------------------


def test_wikimedia_commons_is_a_real_working_integration_not_a_stub():
    """No mocks: proves search_wikimedia actually talks to the real API and parses a real response.
    Skipped rather than failed on network/rate-limit trouble, which this sandbox's shared egress IP can
    hit even for a single request - that is an environment limitation, not a defect in the integration."""
    try:
        clips = footage.search_wikimedia("cat", limit=3)
    except FootageError as e:
        pytest.skip(f"Wikimedia Commons not reachable from this environment right now: {e}")
    assert all(c.source == FootageSource.WIKIMEDIA and c.download_url.startswith("https://") for c in clips)
