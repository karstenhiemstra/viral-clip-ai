"""API tests for /api/styles: analyze (upload or existing Video), list, get. Uses a real small ffmpeg-
encoded clip (not a mock) so the whole analyze_reference pipeline runs end-to-end through the endpoint."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

FONT = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "Poppins-Bold.ttf"


def _reference_clip(tmp_path) -> Path:
    out = tmp_path / "reference.mp4"
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x4060A0:s=360x640:d=4:r=8",
        "-vf", f"drawtext=fontfile={FONT}:text='CLIP TITLE':fontsize=40:fontcolor=white:bordercolor=black:"
        "borderw=6:x=(w-text_w)/2:y=h*0.72",
        "-pix_fmt", "yuv420p", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def test_analyze_upload_stores_and_returns_a_profile(client, tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    clip = _reference_clip(tmp_path)
    with clip.open("rb") as f:
        resp = client.post("/api/styles/analyze", files={"file": ("reference.mp4", f, "video/mp4")}, data={"name": "Mijn referentie"})
    assert resp.status_code == 201, resp.text
    body = resp.json()
    assert body["name"] == "Mijn referentie"
    assert body["profile"]["captions"]["band"] == "lower"
    assert body["profile"]["captions"]["frame_coverage"] > 0.8
    assert body["render_params"]["caption_y"] is not None
    assert body["source_video_id"] is None

    listed = client.get("/api/styles").json()["items"]
    assert any(item["id"] == body["id"] for item in listed)

    fetched = client.get(f"/api/styles/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["profile"] == body["profile"]


def test_analyze_requires_a_file_or_video_id(client):
    resp = client.post("/api/styles/analyze", data={})
    assert resp.status_code == 400


def test_analyze_unknown_video_id_is_404(client):
    resp = client.post("/api/styles/analyze", data={"video_id": "999999"})
    assert resp.status_code == 404


def test_get_unknown_style_is_404(client):
    resp = client.get("/api/styles/999999")
    assert resp.status_code == 404


def test_analyze_video_without_local_media_is_a_clean_400(client, db):
    from app.models import Video

    video = Video(title="Geen lokaal bestand", source="manual")
    db.add(video)
    db.commit()
    db.refresh(video)

    resp = client.post("/api/styles/analyze", data={"video_id": str(video.id)})
    assert resp.status_code == 400
    assert "lokaal bestand" in resp.json()["detail"].lower()


def test_analyze_rejects_a_file_that_is_not_actually_a_video(client, tmp_path):
    garbage = tmp_path / "not_a_video.mp4"
    garbage.write_bytes(b"this is not a real video file")
    with garbage.open("rb") as f:
        resp = client.post("/api/styles/analyze", files={"file": ("not_a_video.mp4", f, "video/mp4")})
    assert resp.status_code in (400, 502)
