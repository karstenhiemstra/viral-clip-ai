"""Generate API: topic or script (+ optional reference style) -> one full generated 9:16 video.
Ties together app.ai.script_writer, app.ai.scene_planner and app.video.scene_render behind a single
Edit-like queued-job resource (app.models.Generation)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Body, Depends, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.serializers import iso, media_url, slugify
from app.db import get_db
from app.models import Generation, GenerationStatus, Job, JobStatus, JobType, ReferenceStyle
from app.services import queue
from app.services.storage import get_storage

router = APIRouter(prefix="/api/generations", tags=["generations"])


class GenerationIn(BaseModel):
    topic: str | None = Field(None, max_length=300)
    script: str | None = Field(None, max_length=20000)
    reference_style_id: int | None = None
    orientation: Literal["portrait", "landscape"] = "portrait"
    target_seconds: float | None = Field(None, gt=0, le=15)
    music: bool = True

    @model_validator(mode="after")
    def _topic_or_script(self) -> GenerationIn:
        if not (self.topic or "").strip() and not (self.script or "").strip():
            raise ValueError("Geef een onderwerp (om een script te laten schrijven) of een eigen script op.")
        return self


def _get(db: Session, generation_id: int) -> Generation:
    g = db.get(Generation, generation_id)
    if g is None:
        raise HTTPException(status_code=404, detail="Generatie niet gevonden")
    return g


def generation_out(db: Session, g: Generation) -> dict:
    job = db.get(Job, g.job_id) if g.job_id else None
    active = job is not None and job.status in JobStatus.ACTIVE and g.status != GenerationStatus.READY
    return {
        "id": g.id,
        "topic": g.topic,
        "script": g.script,
        "reference_style_id": g.reference_style_id,
        "orientation": g.orientation,
        "target_seconds": g.target_seconds,
        "music": g.music,
        "status": g.status,
        "error": g.error,
        "version": g.version,
        "progress": round(job.progress, 1) if active else (100.0 if g.status == GenerationStatus.READY else 0.0),
        "stage": job.message if active else None,
        "video_url": media_url(g.render_key, g.updated_at),
        "thumbnail_url": media_url(g.thumbnail_key, g.updated_at),
        "download_url": f"/api/generations/{g.id}/download" if g.render_key else None,
        "scenes": g.scenes,
        "result": g.render_meta or None,
        "created_at": iso(g.created_at),
        "updated_at": iso(g.updated_at),
    }


def _queue(db: Session, g: Generation) -> None:
    g.status, g.error = GenerationStatus.QUEUED, None
    job = queue.enqueue(
        db, JobType.GENERATE_VIDEO, payload={"generation_id": g.id, "version": g.version}, priority=80,
        title=f"Genereren: {g.topic or g.script}"[:300], dedupe=False, commit=False,
    )
    db.flush()
    g.job_id = job.id
    db.commit()


@router.get("")
def list_generations(db: Session = Depends(get_db)):
    rows = db.scalars(select(Generation).order_by(Generation.id.desc()).limit(30)).all()
    return {"generations": [generation_out(db, g) for g in rows]}


@router.post("", status_code=201)
def create_generation(body: GenerationIn = Body(...), db: Session = Depends(get_db)):
    if body.reference_style_id is not None and db.get(ReferenceStyle, body.reference_style_id) is None:
        raise HTTPException(status_code=404, detail="Stijlprofiel niet gevonden")
    g = Generation(
        topic=(body.topic or "").strip()[:300], script=(body.script or "").strip(),
        reference_style_id=body.reference_style_id, orientation=body.orientation,
        target_seconds=body.target_seconds, music=body.music, status=GenerationStatus.QUEUED,
    )
    db.add(g)
    db.flush()
    _queue(db, g)
    return generation_out(db, g)


@router.get("/{generation_id}")
def get_generation(generation_id: int, db: Session = Depends(get_db)):
    return generation_out(db, _get(db, generation_id))


@router.post("/{generation_id}/regenerate")
def regenerate(generation_id: int, db: Session = Depends(get_db)):
    """Same script + style: plans scenes and sources footage again (other queries/picks if an LLM or the
    footage catalogue has since changed) and re-renders."""
    g = _get(db, generation_id)
    g.version += 1
    _queue(db, g)
    return generation_out(db, g)


@router.get("/{generation_id}/download")
def download(generation_id: int, db: Session = Depends(get_db)):
    g = _get(db, generation_id)
    if not g.render_key:
        raise HTTPException(status_code=404, detail="Deze generatie is nog niet klaar")
    storage = get_storage()
    public = storage.public_url(g.render_key)
    if public:
        return RedirectResponse(public)
    path = storage.local_path(g.render_key)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Bestand niet gevonden")
    return FileResponse(path, media_type="video/mp4", filename=f"generation-{slugify(g.topic or 'video', 30)}-{g.id}.mp4")


@router.delete("/{generation_id}", status_code=204)
def delete_generation(generation_id: int, db: Session = Depends(get_db)):
    g = _get(db, generation_id)
    storage = get_storage()
    for key in (g.render_key, g.thumbnail_key):
        if key:
            storage.delete(key)
    db.delete(g)
    db.commit()
