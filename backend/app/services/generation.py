"""Orchestrates one ``Generation``: script (given, or AI-written from a topic) -> scene plan with a
sourced, licensed clip per scene (``app.ai.scene_planner``) -> downloaded footage -> one styled, rendered
9:16 video (``app.video.scene_render``). Mirrors ``app.edit.service.run_edit_job``'s status-machine/queue
shape, but the footage is auto-sourced stock b-roll per scene rather than cuts of the user's own uploads.
"""

from __future__ import annotations

import logging
import random
import shutil
import uuid
from pathlib import Path

from app.ai.llm import LLMError, UsageMeter, get_llm
from app.ai.scene_planner import plan_scenes_with_footage
from app.ai.script_writer import ScriptGenerationError, generate_script_llm
from app.config import get_settings
from app.db import SessionLocal
from app.edit.analysis import music_files
from app.models import Generation, GenerationStatus, ReferenceStyle
from app.services import footage
from app.services.queue import JobCancelled, JobContext, PermanentJobError
from app.services.settings_store import load_settings
from app.services.storage import get_storage
from app.video import ffmpeg
from app.video.scene_render import SceneRenderError, render_scenes
from app.video.style_analysis import profile_from_dict, to_render_params

log = logging.getLogger(__name__)


def _music_path(generation: Generation, rng: random.Random) -> Path | None:
    if not generation.music:
        return None
    files = music_files(get_settings().music_dir)
    return rng.choice(files) if files else None


def run_generation_job(ctx: JobContext) -> str:
    gen_id, version = int(ctx.payload["generation_id"]), int(ctx.payload.get("version", 0))
    with SessionLocal() as db:
        gen = db.get(Generation, gen_id)
        if gen is None:
            return "Generatie bestaat niet meer"
        if version and version != gen.version:
            return "Verouderde opdracht overgeslagen (er is een nieuwere versie)"
        gen.status, gen.error = GenerationStatus.PLANNING, None
        db.commit()
        tmp = get_settings().tmp_dir / f"gen-{gen.id}-{uuid.uuid4().hex[:8]}"
        try:
            rs = load_settings(db)
            style_row = db.get(ReferenceStyle, gen.reference_style_id) if gen.reference_style_id else None
            try:
                llm = get_llm(db, rs)
            except LLMError:
                llm = None  # an explicitly-chosen provider is missing its key: degrade to heuristic/no-topic below

            # 1. Script: use what was given, or write one from the topic (LLM only - see script_writer).
            if not gen.script.strip():
                if not gen.topic.strip():
                    raise PermanentJobError("Geen script en geen onderwerp opgegeven.")
                ctx.progress(3, "script", "Script schrijven")
                try:
                    result = generate_script_llm(gen.topic, llm, language=rs.ai.output_language, meter=UsageMeter())
                except ScriptGenerationError as e:
                    raise PermanentJobError(str(e)) from e
                gen.script = result.script
                db.commit()

            # 2. Scenes + footage (reuses the scene-planner built for /api/scenes/plan).
            ctx.progress(10, "scenes", "Scènes plannen en beeldmateriaal zoeken")
            target_seconds = gen.target_seconds
            if target_seconds is None and style_row is not None:
                target_seconds = (style_row.render_params or {}).get("shot_seconds")
            scenes = plan_scenes_with_footage(
                gen.script, db, llm=llm, target_seconds=target_seconds or 3.0, orientation=gen.orientation,
            )
            if not scenes:
                raise PermanentJobError("Het script leverde geen enkele scène op.")
            gen.scenes = [s.to_dict() for s in scenes]
            db.commit()

            # 3. Download every scene's picked footage to a local file.
            ctx.progress(25, "footage", "Beeldmateriaal downloaden")
            media_paths: dict[int, Path] = {}
            for i, s in enumerate(scenes):
                if s.footage is None:
                    continue
                try:
                    media_paths[s.index] = footage.download_clip(s.footage, db)
                except Exception as e:  # a single source being unreachable should not fail the whole generation
                    log.warning("Generation %s scene %s: footage download failed: %s", gen.id, s.index, e)
                ctx.progress(25 + 15 * (i + 1) / len(scenes), "footage", "Beeldmateriaal downloaden")
            if not media_paths:
                raise PermanentJobError(
                    "Voor geen enkele scène kon beeldmateriaal gedownload worden (geen bronnen bereikbaar)."
                )

            # 4. Render: style's measured parameters (if any), the local music folder for the audio bed.
            gen.status = GenerationStatus.RENDERING
            db.commit()
            render_params = to_render_params(profile_from_dict(style_row.profile)) if style_row and style_row.profile else {}
            rng = random.Random(gen.seed)
            music = _music_path(gen, rng)
            ctx.progress(42, "render", "Video renderen")
            meta = render_scenes(
                scenes, media_paths, tmp / "generation.mp4", tmp / "thumb.jpg", tmp,
                render_params=render_params, music_path=music,
                progress=lambda f: ctx.progress(42 + 50 * f, "render", "Video renderen"),
            )
            storage = get_storage()
            for key in (gen.render_key, gen.thumbnail_key):
                if key:
                    storage.delete(key)
            tag = uuid.uuid4().hex[:8]
            db.refresh(gen)
            if gen.version != (version or gen.version):
                return "Resultaat weggegooid: de generatie is intussen aangepast"
            gen.render_key = storage.put_file(f"generations/{gen.id}/video-{tag}.mp4", tmp / "generation.mp4", "video/mp4")
            gen.thumbnail_key = storage.put_file(f"generations/{gen.id}/thumb-{tag}.jpg", tmp / "thumb.jpg", "image/jpeg")
            gen.render_meta = meta
            gen.status = GenerationStatus.READY
            db.commit()
            note = "" if meta["captioned"] else " (geen captions)"
            return f"Generatie klaar ({meta['duration']:.1f}s, {meta['scenes_rendered']} scènes{note}, geen voice-over)"
        except JobCancelled:
            db.rollback()
            gen.status, gen.error = GenerationStatus.FAILED, "Geannuleerd"
            db.commit()
            raise
        except (SceneRenderError, PermanentJobError, ValueError) as e:
            db.rollback()
            gen.status, gen.error = GenerationStatus.FAILED, str(e)
            db.commit()
            raise PermanentJobError(str(e)) from e
        except ffmpeg.FFmpegError as e:
            db.rollback()
            gen.status, gen.error = GenerationStatus.FAILED, f"Renderen mislukt: {str(e)[-1500:]}"
            db.commit()
            raise
        except Exception as e:
            db.rollback()
            gen.status, gen.error = GenerationStatus.FAILED, f"Mislukt: {str(e)[-1500:]}"
            db.commit()
            raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
