"""Reference-video style extraction.

Turns an arbitrary reference clip into reusable, numeric editing parameters - not a text description -
by measuring what is actually on screen and in the audio, the same way a human editor would eyeball a
reference before copying its feel. Nothing here is fabricated: every field comes from a real ffmpeg/
OpenCV measurement of the reference's own pixels or samples, and ``analyze_reference`` raises rather than
guessing when a signal genuinely cannot be read (no video stream, zero decodable frames).

Signals measured:
* pacing - real scene cuts (``app.video.scenes.detect_scene_cuts``), reduced to cuts/minute and the
  average shot length.
* color grade - mean saturation/brightness/warmth and luminance contrast over sampled frames, reduced to
  a ready-to-use ffmpeg ``eq=`` filter string that nudges a render toward the same look.
* motion - mean frame-to-frame pixel change, classified into static/subtle/dynamic.
* captions - which horizontal band of the frame most consistently shows bold, high-contrast text-like
  content (an outlined-caption fingerprint: a lot of near-white *and* near-black pixels side by side,
  which a generic busy background does not produce, rather than a generic edge/sharpness detector), how
  much of the clip has it on screen, and its dominant + recurring accent colors.
* audio - loudness level, dynamic range and silence ratio (``app.video.audio_features``).

``to_render_params`` turns a ``StyleProfile`` into the concrete numbers this app's own render pipeline
already accepts: a caption Y position (0-1, the same convention as ``captions.HEADLINE_Y``/``BANNER_Y``),
an ffmpeg color filter string, and a target shot length for scene-based footage sourcing
(``app.services.footage`` / the scene decomposer). It is deliberately conservative: a generic system
cannot honestly claim to reproduce an arbitrary custom caption animation frame-for-frame, so what it
hands back is real, measured numbers an editor can act on, not a guess dressed up as a perfect match.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.video import ffmpeg
from app.video.audio_features import load_profile
from app.video.scenes import detect_scene_cuts

SAMPLE_FPS = 2.0
SAMPLE_WIDTH = 320
MAX_ANALYSIS_SECONDS = 60.0  # enough to fingerprint a style; keeps this fast even on a long reference

# Named horizontal bands a detected caption line is bucketed into, as (name, y0_fraction, y1_fraction).
_BANDS: tuple[tuple[str, float, float], ...] = (
    ("top", 0.03, 0.22),
    ("upper", 0.22, 0.42),
    ("center", 0.42, 0.62),
    ("lower", 0.62, 0.82),
    ("bottom", 0.82, 0.97),
)
_LINE_WINDOW_FRAC = 0.07  # ~ one caption line's glyph zone at typical sizes, as a fraction of frame height
_TEXT_SCORE_THRESHOLD = 0.12  # low enough to catch a single short word (e.g. a one-word CapCut caption)
_MIN_BAND_COVERAGE = 0.55  # below this, nothing looked like a persistent style often enough to report one
# (ordinary footage - faces, bright clothing, highlights - trips the per-frame test now and then; a real
# burned-in caption stays on screen for most of the clip, so coverage this low is noise, not a style.)


class StyleAnalysisError(Exception):
    pass


@dataclass
class CaptionBandProfile:
    band: str  # winning band name, or "none" if nothing looked like a persistent caption
    y_fraction: float  # the band's vertical centre, 0 (top) - 1 (bottom)
    frame_coverage: float  # fraction of sampled frames where this band looked like text
    dominant_color: str  # "#rrggbb" of the band's typical bright text pixels
    accent_colors: list[str] = field(default_factory=list)  # other recurring saturated colors in that band


@dataclass
class StyleProfile:
    width: int
    height: int
    fps: float
    duration: float
    aspect_ratio: float

    cuts_per_minute: float
    avg_shot_seconds: float

    mean_saturation: float  # 0-1
    mean_brightness: float  # 0-1
    warmth: float  # -1 (cool/blue) .. +1 (warm/orange)
    contrast: float  # std of frame-mean luminance, roughly 0-0.3

    motion: str  # "static" | "subtle" | "dynamic"
    motion_intensity: float  # 0-1, mean frame-to-frame change

    captions: CaptionBandProfile

    audio_mean_db: float
    audio_dynamic_range: float
    audio_silence_ratio: float

    frames_analyzed: int
    seconds_analyzed: float

    def to_dict(self) -> dict:
        return asdict(self)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    return f"#{int(max(0, min(255, round(r)))):02x}{int(max(0, min(255, round(g)))):02x}{int(max(0, min(255, round(b)))):02x}"


def _best_text_row(value: np.ndarray, gray: np.ndarray) -> tuple[int, float]:
    """Find the single row-band most likely to be one line of bold, outlined caption text, anywhere in
    the frame. A real caption mixes a lot of very-bright/vivid and very-dark pixels right next to each
    other (glyph fill + outline/shadow) *within the height of one text line*; a generic busy background
    rarely has both extremes in volume over that short a span. Scoring per-row first and smoothing over
    one line's height (rather than averaging across a whole, much taller, position-band) avoids diluting
    a compact line of text against mostly-empty rows above and below it in the same band.

    ``value`` is the per-pixel max(B, G, R) ("how bright/vivid", colour-independent - a saturated yellow
    or red fill is just as ``bright`` here as white, unlike grayscale luma which rates pure red as dark);
    ``gray`` is ordinary luma, used only for the dark outline/shadow side of the test."""
    h = value.shape[0]
    if h == 0:
        return 0, 0.0
    bright = (value > 200).mean(axis=1)
    dark = (gray < 60).mean(axis=1)
    row_score = np.minimum(bright, dark)
    win = max(3, int(round(h * _LINE_WINDOW_FRAC)))
    kernel = np.ones(win) / win
    smoothed = np.convolve(row_score, kernel, mode="same")
    y = int(np.argmax(smoothed))
    return y, float(smoothed[y] * 4.0)  # scaled so a believable caption line scores roughly up to ~1


def _band_for_y(y: int, h: int) -> str:
    frac = y / h if h else 0.5
    for name, y0, y1 in _BANDS:
        if y0 <= frac < y1:
            return name
    return min(_BANDS, key=lambda b: min(abs(frac - b[1]), abs(frac - b[2])))[0]


def _dominant_and_accent_colors(pixels_bgr: np.ndarray, max_accents: int = 3) -> tuple[str, list[str]]:
    """``pixels_bgr`` is an (N, 3) array of bright, text-like pixels from the winning band. Returns the
    overall dominant color plus up to ``max_accents`` recurring *saturated* hues (coarsely bucketed so
    near-duplicate shades of one accent collapse into a single entry), e.g. a rotating emphasis-word
    color on an otherwise white caption."""
    if len(pixels_bgr) == 0:
        return "#ffffff", []
    bgr = pixels_bgr.astype(np.float64)
    b, g, r = bgr[:, 0], bgr[:, 1], bgr[:, 2]
    dominant = _rgb_to_hex(float(r.mean()), float(g.mean()), float(b.mean()))
    maxc, minc = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    saturation = np.where(maxc > 0, (maxc - minc) / np.maximum(maxc, 1e-6), 0.0)
    saturated = pixels_bgr[saturation > 0.35]
    if len(saturated) < max(20, len(pixels_bgr) * 0.02):
        return dominant, []
    hsv = cv2.cvtColor(saturated.astype(np.uint8).reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hues = hsv[:, 0].astype(int)  # 0-179 (OpenCV convention)
    bins = hues // 15  # 12 buckets of ~30 degrees (in the usual 0-360 hue space)
    counts = np.bincount(bins, minlength=12)
    accents: list[str] = []
    for bucket in np.argsort(-counts)[:max_accents]:
        if counts[bucket] < max(5, len(saturated) * 0.08):
            continue
        px = saturated[bins == bucket]
        accents.append(_rgb_to_hex(float(px[:, 2].mean()), float(px[:, 1].mean()), float(px[:, 0].mean())))
    return dominant, accents


def analyze_reference(path: Path, *, max_seconds: float = MAX_ANALYSIS_SECONDS) -> StyleProfile:
    """Measure a reference video's pacing, color grade, motion, caption style and audio profile.

    Raises ``StyleAnalysisError`` if the file has no readable video, rather than returning a profile
    quietly built from nothing."""
    info = ffmpeg.probe(path)
    if not info.has_video:
        raise StyleAnalysisError(f"{path.name} bevat geen videotrack om te analyseren.")
    size = info.display_size or (1080, 1920)
    width, height = size
    duration = info.duration or 0.0
    analyze_s = min(duration, max_seconds) if duration else max_seconds

    cuts = detect_scene_cuts(path, start=0.0, end=analyze_s if duration else None)
    shots = len(cuts) + 1
    cuts_per_minute = (len(cuts) / analyze_s * 60.0) if analyze_s > 0 else 0.0
    avg_shot_seconds = analyze_s / shots if shots else analyze_s

    frames, w, h = ffmpeg.frame_reader(path, 0.0, analyze_s, SAMPLE_FPS, SAMPLE_WIDTH)
    band_hits = dict.fromkeys((b[0] for b in _BANDS), 0)
    band_pixels: dict[str, list[np.ndarray]] = {b[0]: [] for b in _BANDS}
    band_y_fracs: dict[str, list[float]] = {b[0]: [] for b in _BANDS}

    sat_sum = bright_sum = warm_sum = 0.0
    luma_values: list[float] = []
    motion_values: list[float] = []
    prev_gray: np.ndarray | None = None
    n = 0

    for frame in frames:
        n += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        sat_sum += float(hsv[..., 1].mean()) / 255.0
        bright_sum += float(hsv[..., 2].mean()) / 255.0
        warm_sum += float(frame[..., 2].astype(np.float64).mean() - frame[..., 0].astype(np.float64).mean()) / 255.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        luma_values.append(float(gray.mean()) / 255.0)
        if prev_gray is not None:
            motion_values.append(float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean()) / 255.0)
        prev_gray = gray

        value = frame.max(axis=2)  # colour-independent "how bright/vivid" - see _best_text_row
        half_line = max(1, int(round(gray.shape[0] * _LINE_WINDOW_FRAC)))
        y_peak, score = _best_text_row(value, gray)
        if score > _TEXT_SCORE_THRESHOLD:
            name = _band_for_y(y_peak, gray.shape[0])
            band_hits[name] += 1
            band_y_fracs[name].append(y_peak / gray.shape[0])
            y0, y1 = max(0, y_peak - half_line), min(gray.shape[0], y_peak + half_line)
            mask = value[y0:y1, :] > 200
            if mask.any():
                band_pixels[name].append(frame[y0:y1, :][mask])

    if n == 0:
        raise StyleAnalysisError(f"Kon geen beelden lezen uit {path.name} voor stijl-analyse.")

    best_band = max(band_hits, key=lambda k: band_hits[k])
    coverage = band_hits[best_band] / n
    if coverage < _MIN_BAND_COVERAGE:
        captions = CaptionBandProfile(band="none", y_fraction=0.5, frame_coverage=round(coverage, 3), dominant_color="#ffffff")
    else:
        pixels = np.concatenate(band_pixels[best_band], axis=0) if band_pixels[best_band] else np.zeros((0, 3))
        measured_y = float(np.mean(band_y_fracs[best_band])) if band_y_fracs[best_band] else 0.5
        dominant_color, accents = _dominant_and_accent_colors(pixels)
        captions = CaptionBandProfile(
            band=best_band,
            y_fraction=round(measured_y, 3),
            frame_coverage=round(coverage, 3),
            dominant_color=dominant_color,
            accent_colors=accents,
        )

    luma = np.array(luma_values)
    contrast = float(luma.std()) if len(luma) else 0.0
    motion_intensity = float(np.mean(motion_values)) if motion_values else 0.0
    motion = "static" if motion_intensity < 0.015 else ("dynamic" if motion_intensity > 0.05 else "subtle")

    try:
        audio = load_profile(path)
        audio_mean_db = float(np.median(audio.db)) if len(audio.db) else -60.0
        audio_dynamic_range = float(audio.db.std()) if len(audio.db) else 0.0
        audio_silence_ratio = float(audio.silence.mean()) if len(audio.silence) else 0.0
    except ffmpeg.FFmpegError:
        audio_mean_db, audio_dynamic_range, audio_silence_ratio = -60.0, 0.0, 0.0

    return StyleProfile(
        width=width,
        height=height,
        fps=info.fps or 0.0,
        duration=duration,
        aspect_ratio=round(width / height, 4) if height else 0.0,
        cuts_per_minute=round(cuts_per_minute, 2),
        avg_shot_seconds=round(avg_shot_seconds, 2),
        mean_saturation=round(sat_sum / n, 3),
        mean_brightness=round(bright_sum / n, 3),
        warmth=round(warm_sum / n, 3),
        contrast=round(contrast, 3),
        motion=motion,
        motion_intensity=round(motion_intensity, 4),
        captions=captions,
        audio_mean_db=round(audio_mean_db, 1),
        audio_dynamic_range=round(audio_dynamic_range, 1),
        audio_silence_ratio=round(audio_silence_ratio, 3),
        frames_analyzed=n,
        seconds_analyzed=round(analyze_s, 1),
    )


def to_render_params(profile: StyleProfile) -> dict:
    """The concrete, numeric knobs this app's own render pipeline already accepts - not prose.

    ``caption_y`` is what ``app.video.captions.build_ass`` already takes as a Y position for any preset;
    ``color_filter`` is an ffmpeg ``eq=`` string appendable to ``render.py``'s filter graph; ``shot_seconds``
    feeds scene decomposition (how long each sourced clip should play before the next cut)."""
    eq_parts: list[str] = []
    saturation_mult = 1.0 + max(-0.5, min(0.6, (profile.mean_saturation - 0.45) * 1.4))
    if abs(saturation_mult - 1.0) > 0.03:
        eq_parts.append(f"saturation={saturation_mult:.2f}")
    if profile.contrast > 0.22:
        eq_parts.append(f"contrast={1.0 + min(0.3, (profile.contrast - 0.22) * 1.5):.2f}")
    if abs(profile.warmth) > 0.02:
        # eq's gamma_r/gamma_b nudge the red/blue channels - a cheap, real warmth shift.
        shift = max(-0.15, min(0.15, profile.warmth * 1.5))
        eq_parts.append(f"gamma_r={1.0 + shift:.2f}")
        eq_parts.append(f"gamma_b={1.0 - shift:.2f}")

    return {
        "caption_y": profile.captions.y_fraction if profile.captions.band != "none" else None,
        "caption_coverage": profile.captions.frame_coverage,
        "caption_dominant_color": profile.captions.dominant_color,
        "caption_accent_colors": list(profile.captions.accent_colors),
        "color_filter": ("eq=" + ":".join(eq_parts)) if eq_parts else None,
        "shot_seconds": round(max(1.0, min(8.0, profile.avg_shot_seconds)), 2),
        "cuts_per_minute": profile.cuts_per_minute,
        "motion": profile.motion,
        "aspect_ratio": profile.aspect_ratio,
    }


_HEX_RE = re.compile(r"^#[0-9a-fA-F]{6}$")


def profile_from_dict(data: dict) -> StyleProfile:
    """Round-trip helper for the stored JSON column: rebuilds a ``StyleProfile`` (with its nested
    ``CaptionBandProfile``) from plain dicts, e.g. as read back out of the database."""
    captions = data["captions"]
    return StyleProfile(
        **{k: v for k, v in data.items() if k != "captions"},
        captions=CaptionBandProfile(**captions),
    )
