"""Reference-video style extraction endpoints (app.video.style_analysis): analyze an uploaded reference
clip or an already-imported Video, store the result, and list/fetch saved style profiles so a later
generate workflow can reuse one without re-analyzing its reference."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.ai.pipeline import media_path
from app.api.videos import VIDEO_EXTS, _save_upload
from app.db import get_db
from app.models import ReferenceStyle, Video
from app.video import ffmpeg
from app.video.style_analysis import (
    StyleAnalysisError,
    analyze_reference,
    profile_from_dict,
    to_render_params,
)

router = APIRouter(prefix="/api/styles", tags=["styles"])


def _out(row: ReferenceStyle) -> dict:
    return {
        "id": row.id,
        "name": row.name,
        "source_video_id": row.source_video_id,
        "source_filename": row.source_filename,
        "profile": row.profile,
        "render_params": row.render_params,
        "created_at": row.created_at.isoformat(),
        "updated_at": row.updated_at.isoformat(),
    }


@router.get("")
def list_styles(db: Session = Depends(get_db)):
    rows = db.query(ReferenceStyle).order_by(ReferenceStyle.created_at.desc()).all()
    return {"items": [_out(r) for r in rows]}


@router.get("/{style_id}")
def get_style(style_id: int, db: Session = Depends(get_db)):
    row = db.get(ReferenceStyle, style_id)
    if not row:
        raise HTTPException(status_code=404, detail="Stijlprofiel niet gevonden")
    return _out(row)


@router.post("/analyze", status_code=201)
def analyze(
    file: UploadFile | None = File(None),
    video_id: int | None = Form(None),
    name: str = Form(""),
    db: Session = Depends(get_db),
):
    """Analyze a reference video's editing style and store it. Give either ``file`` (a reference clip you
    have the rights to analyze - never anything ripped from a platform for use as render source material)
    or ``video_id`` of an already-imported ``Video``."""
    if not file and not video_id:
        raise HTTPException(status_code=400, detail="Geef een bestand of video_id op")
    tmp_path: Path | None = None
    source_filename = ""
    video: Video | None = None
    try:
        if video_id:
            video = db.get(Video, video_id)
            if not video:
                raise HTTPException(status_code=404, detail="Video niet gevonden")
            path = media_path(video)
            if not path:
                raise HTTPException(status_code=400, detail="Geen lokaal bestand voor deze video (nog niet gedownload?)")
            source_filename = video.title or path.name
        else:
            assert file is not None
            tmp_path = _save_upload(file, VIDEO_EXTS)
            path = tmp_path
            source_filename = file.filename or "referentie"

        try:
            profile = analyze_reference(path)
        except StyleAnalysisError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except ffmpeg.FFmpegError as e:
            raise HTTPException(status_code=502, detail=str(e)) from e

        row = ReferenceStyle(
            name=name or source_filename,
            source_video_id=video.id if video else None,
            source_filename=source_filename,
            profile=profile.to_dict(),
            render_params=to_render_params(profile),
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        return _out(row)
    finally:
        if tmp_path:
            tmp_path.unlink(missing_ok=True)


def load_profile(row: ReferenceStyle):
    """Rebuild the ``StyleProfile`` dataclass this row's JSON holds - for callers inside the app (scene
    decomposition, the generate pipeline) that want the typed object rather than the API's plain dict."""
    return profile_from_dict(row.profile)
