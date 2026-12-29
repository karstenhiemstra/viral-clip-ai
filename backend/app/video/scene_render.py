"""Renders a scene plan (``app.ai.scene_planner.ScriptScene`` list) into one styled, vertical (1080x1920)
MP4: each scene's sourced footage is cover-cropped to fill the frame, optionally colour-graded and
captioned with the scene's own text, per the reference style's measured parameters
(``app.video.style_analysis.to_render_params``) - then concatenated with a loudness-normalized audio bed:
the footage's own ambient sound, ducked under an optional background-music track.

What this does NOT do (yet): synthesize a spoken voiceover of the script. No text-to-speech engine or
provider is wired into this app, so a render's "audio" is the footage's own ambient sound plus optional
background music - never a fabricated/simulated voice track. Narration is a clearly separate follow-up
(the service layer that calls this says so in its result rather than hiding the gap).

Each scene is rendered to its own short segment file first (same shape as ``app.edit.render``), then joined
with an exact concat - simpler than one shared filter graph, and lets a single bad clip be skipped (logged,
counted in the result) without failing the whole render.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from app.config import get_settings
from app.video import ffmpeg

log = logging.getLogger(__name__)

OUT_W, OUT_H, FPS = 1080, 1920, 30
CAPTION_FONT = "Poppins ExtraBold"
CAPTION_FONT_METRICS = "Poppins-ExtraBold.metrics.json"  # advance-width table for CAPTION_FONT, see app.video.captions
CAPTION_SIZE = 86  # smaller than the word-synced CapCut captions (whole phrases run longer)
CAPTION_MARGIN_X = 60  # keep in sync with the ASS style's MarginL/MarginR below
CAPTION_MAX_LINES = 3  # a whole-phrase caption wraps rather than overflowing the frame; beyond this it shrinks instead
CAPTION_MIN_SIZE = 48  # never shrink a caption past this, even if a single word alone would still overflow
DEFAULT_CAPTION_Y = 0.78
DEFAULT_CAPTION_COLOR = "#FFFFFF"


class SceneRenderError(ValueError):
    pass


class _ScenelikeProtocol(Protocol):  # what this module needs from app.ai.scene_planner.ScriptScene
    index: int
    text: str
    estimated_seconds: float


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ").strip()


class _CaptionFont:
    """Just enough of ``app.video.captions``'s own ``_Font`` (advance-width lookup from a precomputed
    metrics table) to measure this module's caption text - built directly rather than via that module's
    ``_font(style: CaptionStyle)``, which needs a dozen unrelated styling fields this caller has no use for."""

    def __init__(self, fontsize: float):
        # the one thing actually worth reusing from app.video.captions: its precomputed metrics table
        from app.video.captions import _font_metrics

        m = _font_metrics(CAPTION_FONT_METRICS)
        upm = m["units_per_em"]
        self._advances = m["advances"]
        self._default = m["default_advance"]
        self._upm = upm
        self.em = fontsize * upm / (m["win_ascent"] + m["win_descent"])

    def width(self, text: str) -> float:
        return sum(self._advances.get(c, self._default) for c in text) / self._upm * self.em


def _fits_in_lines(widths: list[float], space: float, max_width: float, max_lines: int) -> bool:
    """Whether these word widths, kept in order, can be greedily packed onto at most ``max_lines`` lines
    none wider than ``max_width``. Greedy packing (fill a line until the next word would overflow it,
    then start a new one) is optimal for this yes/no question, which is what makes the binary search in
    ``_fit_caption_lines`` below valid: feasibility is monotonic in ``max_width``."""
    lines, cur = 1, 0.0
    for w in widths:
        nxt = w if cur == 0.0 else cur + space + w
        if nxt > max_width:
            lines += 1
            if lines > max_lines:
                return False
            cur = w
            if cur > max_width:
                return False  # this single word alone is already too wide - no line count helps
        else:
            cur = nxt
    return True


def _pack_lines(words: list[str], widths: list[float], space: float, max_width: float) -> list[list[str]]:
    """Greedily packs words onto lines no wider than ``max_width`` (assumes the caller already knows this
    is achievable, e.g. via ``_fits_in_lines`` above)."""
    lines: list[list[str]] = [[]]
    cur = 0.0
    for word, w in zip(words, widths, strict=True):
        nxt = w if cur == 0.0 else cur + space + w
        if nxt > max_width and lines[-1]:
            lines.append([])
            cur = w
        else:
            cur = nxt
        lines[-1].append(word)
    return lines


def _fit_caption_lines(
    words: list[str], font: _CaptionFont, max_width: float, max_lines: int
) -> tuple[list[list[str]], float]:
    """Wraps ``words`` onto as few lines as possible (at most ``max_lines``) so no line exceeds
    ``max_width`` at the font's current size - trying 1 line first, so an ordinary short caption is
    rendered exactly as before. For each line count, binary-searches the minimum achievable max-line-width
    (feasibility is monotonic in the width cap, so this finds the optimal packing, not just *a* greedy one).
    If even ``max_lines`` lines can't fit the words at this size - a long sentence, or one very long word -
    returns that ``max_lines``-line packing together with a <1.0 scale the caller should shrink the font
    size by so its widest line fits; the word groupings stay the same at the smaller size (shrinking only
    scales every width by the same factor, so it never changes which words belong on which line)."""
    space = font.width(" ")
    widths = [font.width(w) for w in words]
    natural = sum(widths) + space * max(0, len(words) - 1)
    best: tuple[int, float] | None = None
    for n in range(1, max_lines + 1):
        lo, hi = max(widths, default=0.0), natural
        if _fits_in_lines(widths, space, lo, n):
            hi = lo  # the widest single word is already the best any arrangement can do at this line count
        else:
            while hi - lo > 1.0:
                mid = (lo + hi) / 2
                if _fits_in_lines(widths, space, mid, n):
                    hi = mid
                else:
                    lo = mid
        if hi <= max_width:
            return _pack_lines(words, widths, space, hi), 1.0
        best = (n, hi)
    n, widest_at_n = best  # type: ignore[misc]  # max_lines >= 1 so the loop always runs at least once
    lines = _pack_lines(words, widths, space, widest_at_n)
    widest = max((sum(font.width(w) for w in ln) + space * max(0, len(ln) - 1) for ln in lines), default=0.0)
    return lines, (max_width / widest if widest > 0 else 1.0)


def scene_caption_ass(
    text: str, *, y_fraction: float, dominant_color: str, accent_colors: list[str], accent_index: int, duration: float
) -> str:
    """One whole-phrase caption, visible for the scene's whole duration: a simple, static look (there is
    no transcript to time word-by-word against at script stage). The last word is drawn in an accent
    colour when the reference style measured any, cycling by ``accent_index`` so consecutive scenes don't
    repeat the same accent - the same convention the "rolling_headline" preset already uses.

    Wraps onto up to ``CAPTION_MAX_LINES`` lines (each at most ``OUT_W - 2*CAPTION_MARGIN_X`` wide, mirroring
    the frame margin the single-line version always had) rather than running a long sentence off either
    edge of the frame, and shrinks the font, down to ``CAPTION_MIN_SIZE``, for the rare sentence that still
    would not fit even at ``CAPTION_MAX_LINES``.

    Drawn on a solid, semi-opaque backing plate (ASS ``BorderStyle=3``) rather than outline-only text:
    legible over any footage, not just a plain background - and, being an actual filled block rather than
    thin letter-strokes, reliably well above ``style_analysis``'s own caption-detection threshold too, so a
    rendered scene's captions are round-trip measurable by the same tool that reads a reference video's."""
    from app.video.captions import ass_color  # reuse the one existing hex -> ASS colour conversion

    words = _escape_ass_text(text).upper().split()
    if not words:
        words = ["..."]
    main = ass_color(dominant_color or DEFAULT_CAPTION_COLOR)

    max_width = OUT_W - 2 * CAPTION_MARGIN_X
    lines, scale = _fit_caption_lines(words, _CaptionFont(CAPTION_SIZE), max_width, CAPTION_MAX_LINES)
    fontsize = max(CAPTION_MIN_SIZE, round(CAPTION_SIZE * scale))

    if len(words) > 1 and accent_colors:
        accent = ass_color(accent_colors[accent_index % len(accent_colors)])
        lines = [*lines[:-1], [*lines[-1][:-1], f"{{\\c{accent}}}{lines[-1][-1]}"]]
    body = "\\N".join(" ".join(line) for line in lines)

    # \an5\pos centres the whole (possibly multi-line) block on (x, y): keep that centre far enough from
    # the top/bottom edges that a taller, multi-line block still stays fully on-frame.
    line_height = fontsize * 1.25
    half_block = line_height * len(lines) / 2
    y = int(round(max(0.06, min(0.94, y_fraction)) * OUT_H))
    y = int(max(half_block + 20, min(OUT_H - half_block - 20, y)))

    def ts(t: float) -> str:
        return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"

    return (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 2\nScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
        "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding\n"
        # BorderStyle 3 = opaque box: Outline becomes the box's padding, Shadow its drop-shadow distance,
        # BackColour its fill - a solid, clearly-dark plate behind the whole line (not per-word boxes), so
        # it reads clearly against any footage behind it. Padding is kept tight (not a thick outline's
        # worth) so the box hugs the text rather than wasting most of its area on empty margin.
        f"Style: S,{CAPTION_FONT},{fontsize},{main},{main},&H00000000,&H18000000,-1,0,0,0,100,100,0,0,3,"
        f"8,2,5,{CAPTION_MARGIN_X},{CAPTION_MARGIN_X},0,1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,{ts(0.0)},{ts(max(0.1, duration))},S,,0,0,0,,{{\\an5\\pos({OUT_W // 2},{y})}}{body}\n"
    )


def _scene_segment(
    scene: _ScenelikeProtocol,
    media: Path,
    info: ffmpeg.MediaInfo,
    out_seg: Path,
    workdir: Path,
    *,
    index: int,
    color_filter: str | None,
    caption_y: float | None,
    caption_color: str,
    accent_colors: list[str],
    duck_ambient: bool,
) -> float:
    """Renders one scene's footage to its own short clip: cover-crop to 1080x1920, optional colour grade,
    optional caption burn-in. Returns the segment's duration (seconds)."""
    duration = max(0.3, float(scene.estimated_seconds))
    src_dur = info.duration or duration
    start = max(0.0, (src_dur - duration) / 2) if src_dur > duration else 0.0  # centre-trim: avoids clip intros/outros

    vf = [f"scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase", f"crop={OUT_W}:{OUT_H}", "setsar=1", f"fps={FPS}"]
    if color_filter:
        vf.append(color_filter)
    if caption_y is not None and scene.text.strip():
        ass_path = workdir / f"scene{index:03d}.ass"
        ass_path.write_text(
            scene_caption_ass(
                scene.text, y_fraction=caption_y, dominant_color=caption_color, accent_colors=accent_colors,
                accent_index=index, duration=duration,
            ),
            encoding="utf-8",
        )
        fonts_dir = get_settings().fonts_dir
        fonts_opt = f":fontsdir={ffmpeg.escape_filter_path(fonts_dir)}" if fonts_dir.exists() and any(fonts_dir.iterdir()) else ""
        vf.append(f"ass=filename={ffmpeg.escape_filter_path(ass_path)}{fonts_opt}")
    vf.append("format=yuv420p")

    has_audio = info.has_audio
    cmd = [ffmpeg.ffmpeg_bin(), "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{duration + 0.2:.3f}", "-i", str(media)]
    if not has_audio:
        cmd += ["-f", "lavfi", "-t", f"{duration:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    graph = f"[0:v]{','.join(vf)}[v]"
    if has_audio:
        vol = "0.35" if duck_ambient else "0.9"  # ducked well under an eventual music bed, else the main sound
        graph += (
            f";[0:a]volume={vol},aresample=48000,aformat=channel_layouts=stereo,afade=t=in:d=0.05,"
            f"atrim=0:{duration:.3f},afade=t=out:st={max(0.0, duration - 0.05):.3f}:d=0.05[a]"
        )
    else:
        graph += ";[1:a]anull[a]"
    cmd += [
        "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-t", f"{duration:.3f}", "-r", str(FPS),
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", str(out_seg),
    ]
    ffmpeg.run(cmd, timeout=600)
    return duration


def render_scenes(
    scenes: list[_ScenelikeProtocol],
    media_paths: dict[int, Path],
    out_video: Path,
    out_thumb: Path,
    workdir: Path,
    *,
    render_params: dict[str, Any] | None = None,
    captions: bool = True,
    music_path: Path | None = None,
    progress: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    """Renders a full scene plan to one 1080x1920 MP4. ``media_paths`` maps each scene's ``index`` to its
    already-downloaded footage file; a scene missing from it (no footage found/picked) is skipped and
    counted in the result rather than failing the whole render. ``render_params``:
    ``app.video.style_analysis.to_render_params()`` output, or ``None``/partial for sane defaults -
    captions default ON at a CapCut-like position so a generated video always shows its own script as
    on-screen text, even with no reference style (or one whose captions were not detected)."""
    render_params = render_params or {}
    usable_scenes = [s for s in scenes if s.index in media_paths]
    skipped_no_footage = len(scenes) - len(usable_scenes)
    if not usable_scenes:
        raise SceneRenderError("Geen enkele scène heeft bruikbaar beeldmateriaal; er kan niets gerenderd worden.")

    color_filter = render_params.get("color_filter")
    caption_y = render_params.get("caption_y") if captions else None
    if captions and caption_y is None:
        caption_y = DEFAULT_CAPTION_Y
    caption_color = render_params.get("caption_dominant_color") or DEFAULT_CAPTION_COLOR
    accent_colors = [c for c in (render_params.get("caption_accent_colors") or []) if c]

    workdir.mkdir(parents=True, exist_ok=True)
    with_music = music_path is not None and music_path.exists()
    seg_files: list[Path] = []
    seg_seconds: list[float] = []
    skipped_unreadable = 0
    for i, scene in enumerate(usable_scenes):
        media = media_paths[scene.index]
        try:
            info = ffmpeg.probe(media)
        except ffmpeg.FFmpegError as e:
            log.warning("Scene %s footage unreadable, skipped: %s", scene.index, e)
            skipped_unreadable += 1
            continue
        if not info.has_video:
            log.warning("Scene %s footage has no video stream, skipped", scene.index)
            skipped_unreadable += 1
            continue
        seg = workdir / f"scene{i:03d}.mp4"
        seconds = _scene_segment(
            scene, media, info, seg, workdir, index=i, color_filter=color_filter, caption_y=caption_y,
            caption_color=caption_color, accent_colors=accent_colors, duck_ambient=with_music,
        )
        seg_files.append(seg)
        seg_seconds.append(seconds)
        if progress:
            progress(0.1 + 0.7 * (i + 1) / len(usable_scenes))

    if not seg_files:
        raise SceneRenderError("Het beeldmateriaal van alle scènes kon niet worden gelezen; er kan niets gerenderd worden.")

    duration = round(sum(seg_seconds), 3)
    inputs: list[str] = []
    for f in seg_files:
        inputs += ["-i", str(f)]
    n = len(seg_files)
    graph = "".join(f"[{i}:v][{i}:a]" for i in range(n)) + f"concat=n={n}:v=1:a=1[vc][ac]"
    graph += f";[vc]fade=t=in:st=0:d=0.2,fade=t=out:st={max(0.0, duration - 0.4):.3f}:d=0.4[v]"
    fade_out = f"afade=t=out:st={max(0.0, duration - 0.8):.3f}:d=0.8"
    if with_music:
        inputs += ["-stream_loop", "-1", "-t", f"{duration + 0.1:.3f}", "-i", str(music_path)]
        graph += (
            f";[{n}:a]aresample=48000,aformat=channel_layouts=stereo,volume=0.6,afade=t=in:d=0.2,{fade_out}[music]"
            ";[ac][music]amix=inputs=2:duration=first:dropout_transition=0,loudnorm=I=-14:TP=-1.5:LRA=11[a]"
        )
    else:
        graph += f";[ac]{fade_out},loudnorm=I=-14:TP=-1.5:LRA=11[a]"
    out_video.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg.ffmpeg_bin(), "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
        "-t", f"{duration:.3f}", "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", str(out_video),
    ]
    ffmpeg.run(cmd, timeout=1800)
    ffmpeg.extract_frame(out_video, min(1.0, duration / 2), out_thumb, width=540)
    if progress:
        progress(1.0)
    for f in seg_files:
        f.unlink(missing_ok=True)
    return {
        "duration": duration,
        "scenes_rendered": len(seg_files),
        "scenes_skipped_no_footage": skipped_no_footage,
        "scenes_skipped_unreadable": skipped_unreadable,
        "music": music_path.name if with_music else None,
        "color_filter": color_filter,
        "captioned": caption_y is not None,
        "voiceover": False,  # no TTS engine is wired in yet - see the module docstring
        "width": OUT_W, "height": OUT_H, "fps": FPS,
    }
