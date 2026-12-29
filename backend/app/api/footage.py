"""Stock-footage search endpoints (app.services.footage): used by the generate workflow to source b-roll
per scene, and directly by the Settings/Generate UI to preview what a query returns."""

from __future__ import annotations

from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import FootageSource
from app.services import footage

router = APIRouter(prefix="/api/footage", tags=["footage"])


def _clip_out(clip: footage.FootageClip) -> dict:
    return {**asdict(clip), "orientation": clip.orientation}


@router.get("/search")
def search(
    q: str = Query(..., min_length=1, max_length=200),
    per_source: int = Query(4, ge=1, le=20),
    orientation: Literal["portrait", "landscape"] = "portrait",
    sources: str | None = Query(None, description="komma-gescheiden subset van pexels,pixabay,wikimedia"),
    db: Session = Depends(get_db),
):
    wanted = tuple(s.strip() for s in sources.split(",") if s.strip()) if sources else None
    if wanted:
        wanted = tuple(s for s in wanted if s in FootageSource.ALL)
    result = footage.search_all(q, db, per_source=per_source, sources=wanted, orientation=orientation)
    return {"clips": [_clip_out(c) for c in result["clips"]], "errors": result["errors"]}
