"""Script -> scene plan endpoint (app.ai.scene_planner): splits a script into scenes sized to a
reference style's own pacing (optional) and assigns a licensed stock-footage clip to each scene."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.ai.llm import LLMError, UsageMeter, get_llm
from app.ai.scene_planner import plan_scenes_with_footage
from app.db import get_db
from app.models import FootageSource, ReferenceStyle
from app.services.settings_store import load_settings

router = APIRouter(prefix="/api/scenes", tags=["scenes"])


class ScenePlanRequest(BaseModel):
    script: str = Field(..., min_length=1, max_length=20000)
    reference_style_id: int | None = None
    target_seconds: float | None = Field(None, gt=0, le=15)
    orientation: Literal["portrait", "landscape"] = "portrait"
    sources: list[str] | None = None
    per_scene_candidates: int = Field(4, ge=1, le=10)
    use_llm: bool = True


@router.post("/plan")
def plan(body: ScenePlanRequest = Body(...), db: Session = Depends(get_db)):
    target_seconds = body.target_seconds
    if body.reference_style_id is not None:
        style_row = db.get(ReferenceStyle, body.reference_style_id)
        if not style_row:
            raise HTTPException(status_code=404, detail="Stijlprofiel niet gevonden")
        if target_seconds is None:
            target_seconds = (style_row.render_params or {}).get("shot_seconds")

    wanted_sources = tuple(s for s in (body.sources or []) if s in FootageSource.ALL) or None

    llm = None
    warning: str | None = None
    if body.use_llm:
        try:
            llm = get_llm(db, load_settings(db))
        except LLMError as e:
            warning = f"LLM niet beschikbaar, teruggevallen op heuristische footage-queries: {e}"

    meter = UsageMeter()
    scenes = plan_scenes_with_footage(
        body.script,
        db,
        llm=llm,
        meter=meter,
        target_seconds=target_seconds or 3.0,
        orientation=body.orientation,
        sources=wanted_sources,
        per_scene_candidates=body.per_scene_candidates,
    )
    return {
        "scenes": [s.to_dict() for s in scenes],
        "used_llm": llm is not None,
        "warning": warning,
        "usage": {"input_tokens": meter.input_tokens, "output_tokens": meter.output_tokens, "cost_usd": round(meter.cost_usd, 5)},
    }
