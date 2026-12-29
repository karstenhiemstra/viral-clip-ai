"""Database schema.

Design notes
------------
* All timestamps are stored as naive UTC (``utcnow()``) so SQLite and Postgres behave the same.
* Flexible/evolving data (scores, signals, feature vectors, settings) lives in JSON columns so the
  scoring model can grow without migrations. Stable, filterable fields are real columns.
* ``Clip.features`` stores the full feature vector at scoring time. Together with ``ClipFeedback`` and
  ``ClipPerformance`` this is the training data for the personal learning system.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class CreatorPriority:
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    ALL = (LOW, NORMAL, HIGH)


class VideoStatus:
    DISCOVERED = "discovered"  # found, not (yet) selected for analysis
    SKIPPED = "skipped"  # filtered out (too short, too old, ...)
    QUEUED = "queued"
    AWAITING_MEDIA = "awaiting_media"  # needs a video file or transcript from an allowed source
    AWAITING_KEY = "awaiting_key"  # has the video, but transcription needs an OpenAI key (or an .srt)
    ANALYZING = "analyzing"
    ANALYZED = "analyzed"
    FAILED = "failed"


class ClipStatus:
    AWAITING_MEDIA = "awaiting_media"  # scored from transcript, no source video to render yet
    PENDING_RENDER = "pending_render"
    RENDERING = "rendering"
    READY = "ready"
    FAILED = "failed"


class JobStatus:
    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting"  # blocked on user input (e.g. media upload)
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ACTIVE = (QUEUED, RUNNING, WAITING)


class JobType:
    SCAN_CREATOR = "scan_creator"
    ANALYZE_VIDEO = "analyze_video"
    RENDER_CLIP = "render_clip"
    TRAIN_MODEL = "train_model"
    IMPORT_MEDIA = "import_media"
    RENDER_EDIT = "render_edit"
    GENERATE_VIDEO = "generate_video"


class EditStatus:
    QUEUED = "queued"
    RENDERING = "rendering"
    READY = "ready"
    FAILED = "failed"


class GenerationStatus:
    QUEUED = "queued"
    PLANNING = "planning"  # writing the script (if needed) and picking footage per scene
    RENDERING = "rendering"
    READY = "ready"
    FAILED = "failed"


class Rating:
    VIRAL = "viral"
    GOOD = "good"
    BAD = "bad"
    REJECT = "reject"
    ALL = (VIRAL, GOOD, BAD, REJECT)


class Creator(Base):
    __tablename__ = "creators"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    youtube_channel_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    handle: Mapped[str | None] = mapped_column(String(120))
    description: Mapped[str | None] = mapped_column(Text)
    thumbnail_url: Mapped[str | None] = mapped_column(String(500))
    subscriber_count: Mapped[int | None] = mapped_column(Integer)
    video_count: Mapped[int | None] = mapped_column(Integer)
    uploads_playlist_id: Mapped[str | None] = mapped_column(String(64))

    priority: Mapped[str] = mapped_column(String(16), default=CreatorPriority.NORMAL)
    language: Mapped[str] = mapped_column(String(8), default="nl")
    # Per-creator overrides; None = use global setting.
    clip_min_seconds: Mapped[float | None] = mapped_column(Float)
    clip_max_seconds: Mapped[float | None] = mapped_column(Float)
    max_clips_per_video: Mapped[int | None] = mapped_column(Integer)
    min_video_minutes: Mapped[float | None] = mapped_column(Float)
    scan_enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    auto_analyze: Mapped[bool] = mapped_column(Boolean, default=True)
    extra_settings: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)

    last_scanned_at: Mapped[datetime | None] = mapped_column(DateTime)
    last_scan_status: Mapped[str | None] = mapped_column(String(32))
    last_scan_error: Mapped[str | None] = mapped_column(Text)
    last_scan_new_videos: Mapped[int] = mapped_column(Integer, default=0)
    last_video_published_at: Mapped[datetime | None] = mapped_column(DateTime)
    last_video_title: Mapped[str | None] = mapped_column(String(500))

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    videos: Mapped[list[Video]] = relationship(back_populates="creator")


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(primary_key=True)
    # Null for local uploads that are not linked to a YouTube video.
    youtube_video_id: Mapped[str | None] = mapped_column(String(32), unique=True, index=True)
    creator_id: Mapped[int | None] = mapped_column(ForeignKey("creators.id", ondelete="SET NULL"), index=True)
    title: Mapped[str] = mapped_column(String(500), default="")
    description: Mapped[str | None] = mapped_column(Text)
    channel_title: Mapped[str | None] = mapped_column(String(200))
    published_at: Mapped[datetime | None] = mapped_column(DateTime, index=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float)
    view_count: Mapped[int | None] = mapped_column(Integer)
    like_count: Mapped[int | None] = mapped_column(Integer)
    comment_count: Mapped[int | None] = mapped_column(Integer)
    thumbnail_url: Mapped[str | None] = mapped_column(String(500))
    tags: Mapped[list[str]] = mapped_column(JSONType, default=list)
    language: Mapped[str | None] = mapped_column(String(8))
    is_short: Mapped[bool] = mapped_column(Boolean, default=False)
    live_status: Mapped[str | None] = mapped_column(String(16))
    source: Mapped[str] = mapped_column(String(16), default="discovery")  # discovery | manual | upload

    status: Mapped[str] = mapped_column(String(24), default=VideoStatus.DISCOVERED, index=True)
    skip_reason: Mapped[str | None] = mapped_column(String(200))
    prescore: Mapped[float | None] = mapped_column(Float)  # metadata-based priority 0-100
    prescore_details: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    crowd_hotspots: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list)

    media_key: Mapped[str | None] = mapped_column(String(500))  # storage key of the source video
    media_meta: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    media_origin: Mapped[str | None] = mapped_column(String(32))  # upload | inbox | url

    discovered_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    analyzed_at: Mapped[datetime | None] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    creator: Mapped[Creator | None] = relationship(back_populates="videos")
    transcript: Mapped[Transcript | None] = relationship(
        back_populates="video", uselist=False, cascade="all, delete-orphan"
    )
    clips: Mapped[list[Clip]] = relationship(back_populates="video", cascade="all, delete-orphan")


class Transcript(Base):
    __tablename__ = "transcripts"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), unique=True)
    source: Mapped[str] = mapped_column(String(32))  # openai_whisper | faster_whisper | upload_srt | ...
    language: Mapped[str | None] = mapped_column(String(8))  # spoken language = caption language
    # detected_language, caption_language, translation_applied (always false), confidence, languages, ...
    language_info: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True, default=None)
    # [[start, end, "word"], ...] - compact on purpose (a 30 min video is ~5k words).
    words: Mapped[list[list[Any]]] = mapped_column(JSONType, default=list)
    full_text: Mapped[str] = mapped_column(Text, default="")
    word_timing: Mapped[str] = mapped_column(String(16), default="exact")  # exact | interpolated
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    video: Mapped[Video] = relationship(back_populates="transcript")


class AnalysisRun(Base):
    __tablename__ = "analysis_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(String(16), default="running")
    llm_provider: Mapped[str | None] = mapped_column(String(32))
    models: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    config: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    # Every candidate that was considered, with scores - lets the UI explain "why not this moment".
    candidates: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list)
    stage_log: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    error: Mapped[str | None] = mapped_column(Text)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)


class Clip(Base):
    __tablename__ = "clips"
    __table_args__ = (Index("ix_clips_score_created", "viral_score", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    creator_id: Mapped[int | None] = mapped_column(ForeignKey("creators.id", ondelete="SET NULL"), index=True)
    run_id: Mapped[int | None] = mapped_column(ForeignKey("analysis_runs.id", ondelete="SET NULL"))
    rank: Mapped[int] = mapped_column(Integer, default=0)

    start_time: Mapped[float] = mapped_column(Float)
    end_time: Mapped[float] = mapped_column(Float)
    duration: Mapped[float] = mapped_column(Float)
    # Source-time segments kept after dead-air removal: [[start, end], ...]
    segments: Mapped[list[list[float]]] = mapped_column(JSONType, default=list)
    transcript_text: Mapped[str] = mapped_column(Text, default="")
    words: Mapped[list[list[Any]]] = mapped_column(JSONType, default=list)  # source-time words

    title: Mapped[str | None] = mapped_column(String(300))  # suggested on-screen hook / post caption
    hook_text: Mapped[str | None] = mapped_column(Text)
    explanation: Mapped[str | None] = mapped_column(Text)  # why the AI picked it
    category: Mapped[str | None] = mapped_column(String(32), index=True)
    tags: Mapped[list[str]] = mapped_column(JSONType, default=list)
    emphasis_words: Mapped[list[str]] = mapped_column(JSONType, default=list)
    # Up to 3 short, verbatim quotes from the clip for the "keyword_banner" caption preset (see
    # app.video.captions.banner_events); empty for clips analysed before this field, or in heuristic mode.
    banner_phrases: Mapped[list[str]] = mapped_column(JSONType, default=list)
    flags: Mapped[list[str]] = mapped_column(JSONType, default=list)

    viral_score: Mapped[float] = mapped_column(Float, index=True)
    scores: Mapped[dict[str, float]] = mapped_column(JSONType, default=dict)  # dimension scores (scoring.DIMENSIONS)
    stage_scores: Mapped[dict[str, float]] = mapped_column(JSONType, default=dict)  # stop/hold/engage
    signals: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    features: Mapped[dict[str, float]] = mapped_column(JSONType, default=dict)
    score_breakdown: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)

    status: Mapped[str] = mapped_column(String(24), default=ClipStatus.PENDING_RENDER, index=True)
    caption_preset: Mapped[str | None] = mapped_column(String(32))
    # Captions edited by the user: [{"start", "end", "text"}] in clip time. None = automatic from the words.
    captions: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONType, nullable=True, default=None)
    layout: Mapped[str | None] = mapped_column(String(32))
    render_key: Mapped[str | None] = mapped_column(String(500))
    thumbnail_key: Mapped[str | None] = mapped_column(String(500))
    render_meta: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    render_error: Mapped[str | None] = mapped_column(Text)

    rating: Mapped[str | None] = mapped_column(String(16), index=True)
    published: Mapped[bool] = mapped_column(Boolean, default=False)
    published_url: Mapped[str | None] = mapped_column(String(500))

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    video: Mapped[Video] = relationship(back_populates="clips")
    creator: Mapped[Creator | None] = relationship()
    feedback: Mapped[list[ClipFeedback]] = relationship(back_populates="clip", cascade="all, delete-orphan")
    performance: Mapped[list[ClipPerformance]] = relationship(
        back_populates="clip", cascade="all, delete-orphan", order_by="ClipPerformance.recorded_at"
    )


class ClipFeedback(Base):
    __tablename__ = "clip_feedback"

    id: Mapped[int] = mapped_column(primary_key=True)
    clip_id: Mapped[int] = mapped_column(ForeignKey("clips.id", ondelete="CASCADE"), index=True)
    rating: Mapped[str] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    clip: Mapped[Clip] = relationship(back_populates="feedback")


class ClipPerformance(Base):
    """A snapshot of a published clip's real-world stats (one row per measurement)."""

    __tablename__ = "clip_performance"

    id: Mapped[int] = mapped_column(primary_key=True)
    clip_id: Mapped[int] = mapped_column(ForeignKey("clips.id", ondelete="CASCADE"), index=True)
    platform: Mapped[str] = mapped_column(String(16), default="tiktok")
    post_url: Mapped[str | None] = mapped_column(String(500))
    views: Mapped[int | None] = mapped_column(Integer)
    likes: Mapped[int | None] = mapped_column(Integer)
    comments: Mapped[int | None] = mapped_column(Integer)
    shares: Mapped[int | None] = mapped_column(Integer)
    saves: Mapped[int | None] = mapped_column(Integer)
    watch_time_seconds: Mapped[float | None] = mapped_column(Float)
    avg_watch_seconds: Mapped[float | None] = mapped_column(Float)
    avg_percentage_watched: Mapped[float | None] = mapped_column(Float)
    completion_rate: Mapped[float | None] = mapped_column(Float)
    followers_gained: Mapped[int | None] = mapped_column(Integer)
    extra: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    recorded_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    clip: Mapped[Clip] = relationship(back_populates="performance")


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_claim", "status", "priority", "created_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    type: Mapped[str] = mapped_column(String(32), index=True)
    status: Mapped[str] = mapped_column(String(16), default=JobStatus.QUEUED)
    priority: Mapped[int] = mapped_column(Integer, default=50)  # higher = sooner
    payload: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    creator_id: Mapped[int | None] = mapped_column(ForeignKey("creators.id", ondelete="CASCADE"), index=True)
    video_id: Mapped[int | None] = mapped_column(ForeignKey("videos.id", ondelete="CASCADE"), index=True)
    clip_id: Mapped[int | None] = mapped_column(ForeignKey("clips.id", ondelete="CASCADE"), index=True)
    title: Mapped[str | None] = mapped_column(String(300))

    progress: Mapped[float] = mapped_column(Float, default=0.0)
    stage: Mapped[str | None] = mapped_column(String(64))
    message: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, default=2)
    run_after: Mapped[datetime | None] = mapped_column(DateTime)
    locked_by: Mapped[str | None] = mapped_column(String(100))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(100), primary_key=True)
    value: Mapped[Any] = mapped_column(JSONType)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class ApiUsage(Base):
    """Cost/quota ledger: YouTube quota units, LLM tokens and transcription minutes."""

    __tablename__ = "api_usage"
    __table_args__ = (Index("ix_api_usage_day_provider", "day", "provider"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    day: Mapped[str] = mapped_column(String(10))  # YYYY-MM-DD (UTC; YouTube quota resets at PT midnight)
    provider: Mapped[str] = mapped_column(String(32))
    operation: Mapped[str] = mapped_column(String(64))
    units: Mapped[float] = mapped_column(Float, default=0.0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    video_id: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ScoringModel(Base):
    """A personal model learned from feedback/performance, used to adjust future viral scores."""

    __tablename__ = "scoring_models"
    __table_args__ = (UniqueConstraint("version", name="uq_scoring_models_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(Integer)
    target: Mapped[str] = mapped_column(String(32))  # feedback | performance | blended
    n_samples: Mapped[int] = mapped_column(Integer)
    feature_names: Mapped[list[str]] = mapped_column(JSONType, default=list)
    coefficients: Mapped[list[float]] = mapped_column(JSONType, default=list)
    intercept: Mapped[float] = mapped_column(Float, default=0.0)
    feature_means: Mapped[list[float]] = mapped_column(JSONType, default=list)
    feature_stds: Mapped[list[float]] = mapped_column(JSONType, default=list)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    insights: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class FootageSource:
    PEXELS = "pexels"
    PIXABAY = "pixabay"
    WIKIMEDIA = "wikimedia"
    ALL = (PEXELS, PIXABAY, WIKIMEDIA)


class SourcedFootage(Base):
    """Provenance ledger for auto-sourced b-roll (app.services.footage): one row per distinct asset ever
    returned by a search, kept even after the cached file is deleted. ``used_count``/``last_used_at`` let
    scene footage-selection (app.ai.scene_planner) prefer clips that have not already been used elsewhere in
    the same generation, and the (source, source_id) uniqueness means a repeat search never re-downloads or
    re-licenses an asset we already have on file."""

    __tablename__ = "sourced_footage"
    __table_args__ = (UniqueConstraint("source", "source_id", name="uq_sourced_footage_source_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    source: Mapped[str] = mapped_column(String(16), index=True)  # FootageSource.*
    source_id: Mapped[str] = mapped_column(String(200))  # the provider's own id (Commons: the File: title)
    query: Mapped[str] = mapped_column(String(300), default="")  # search query that most recently found it
    page_url: Mapped[str] = mapped_column(String(600), default="")  # link back to the source - required for credit
    download_url: Mapped[str] = mapped_column(String(1000), default="")
    preview_url: Mapped[str | None] = mapped_column(String(1000))
    license: Mapped[str] = mapped_column(String(160), default="")
    credit: Mapped[str | None] = mapped_column(String(300))  # "Jane Doe" / "Jane Doe (Pexels)" / Commons author
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    duration: Mapped[float | None] = mapped_column(Float)

    storage_key: Mapped[str | None] = mapped_column(String(500))  # set once the file is cached locally
    bytes: Mapped[int | None] = mapped_column(Integer)
    used_count: Mapped[int] = mapped_column(Integer, default=0)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime)

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class ReferenceStyle(Base):
    """A reference video's extracted editing style (app.video.style_analysis): the measured
    ``StyleProfile`` plus the numeric render parameters derived from it, stored once so later generations
    can reuse the same style without re-analyzing the reference. ``source_video_id`` links back to the
    uploaded reference when there is one (null if the reference was analyzed in place without being kept
    as a ``Video`` row)."""

    __tablename__ = "reference_styles"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), default="")  # user-given label, e.g. "Odd Dude style"
    source_video_id: Mapped[int | None] = mapped_column(ForeignKey("videos.id", ondelete="SET NULL"), index=True)
    source_filename: Mapped[str] = mapped_column(String(300), default="")
    profile: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)  # StyleProfile.to_dict()
    render_params: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)  # style_analysis.to_render_params()
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class Edit(Base):
    """An Auto Edit: a short edit made locally (ffmpeg) from a prompt and the user's own footage."""

    __tablename__ = "edits"

    id: Mapped[int] = mapped_column(primary_key=True)
    prompt: Mapped[str] = mapped_column(Text, default="")
    subject: Mapped[str] = mapped_column(String(200), default="")
    style: Mapped[str] = mapped_column(String(24), default="hype")
    style_auto: Mapped[bool] = mapped_column(Boolean, default=True)
    duration: Mapped[float] = mapped_column(Float, default=15.0)
    music: Mapped[bool] = mapped_column(Boolean, default=True)
    show_title: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true())  # the name, at the end
    seed: Mapped[int] = mapped_column(Integer, default=1)
    version: Mapped[int] = mapped_column(Integer, default=1)  # +1 on every (re)generate / plan change
    source_video_ids: Mapped[list[int]] = mapped_column(JSONType, default=list)
    plan: Mapped[dict[str, Any] | None] = mapped_column(JSONType)
    status: Mapped[str] = mapped_column(String(16), default=EditStatus.QUEUED, index=True)
    error: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[int | None] = mapped_column(Integer)
    render_key: Mapped[str | None] = mapped_column(String(500))
    thumbnail_key: Mapped[str | None] = mapped_column(String(500))
    render_meta: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)


class Generation(Base):
    """A full "generate from topic/script + reference style" run - the end-to-end pipeline that ties
    together ``app.ai.script_writer`` (topic -> script, optional), ``app.ai.scene_planner`` (script ->
    scenes with a licensed stock-footage clip each) and ``app.video.scene_render`` (scenes -> one styled,
    rendered 9:16 video). Unlike ``Edit``, which cuts the user's own uploaded footage, a Generation's
    footage is auto-sourced per scene; unlike a one-shot script call, a Generation is a durable, resumable
    job (same status machine and queue as ``Edit``) because scene footage-selection and rendering both take
    real wall-clock time and can fail independently of each other."""

    __tablename__ = "generations"

    id: Mapped[int] = mapped_column(primary_key=True)
    topic: Mapped[str] = mapped_column(String(300), default="")  # set when the script itself was AI-written
    script: Mapped[str] = mapped_column(Text, default="")  # always set once planning succeeds (given or generated)
    reference_style_id: Mapped[int | None] = mapped_column(ForeignKey("reference_styles.id", ondelete="SET NULL"), index=True)
    orientation: Mapped[str] = mapped_column(String(16), default="portrait")
    target_seconds: Mapped[float | None] = mapped_column(Float)  # None = use the reference style's shot_seconds, or 3.0
    music: Mapped[bool] = mapped_column(Boolean, default=True)
    seed: Mapped[int] = mapped_column(Integer, default=1)
    version: Mapped[int] = mapped_column(Integer, default=1)  # +1 on every (re)generate
    scenes: Mapped[list[dict[str, Any]]] = mapped_column(JSONType, default=list)  # [ScriptScene.to_dict(), ...]
    status: Mapped[str] = mapped_column(String(16), default=GenerationStatus.QUEUED, index=True)
    error: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[int | None] = mapped_column(Integer)
    render_key: Mapped[str | None] = mapped_column(String(500))
    thumbnail_key: Mapped[str | None] = mapped_column(String(500))
    render_meta: Mapped[dict[str, Any]] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)
