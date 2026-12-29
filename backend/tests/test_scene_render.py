"""Unit tests for app.video.scene_render: real ffmpeg clips in, a real rendered 1080x1920 MP4 out -
cross-checked with app.video.style_analysis (the same tool used to build the reference-style feature)
rather than trusting the render's own reported metadata."""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.ai.scene_planner import ScriptScene
from app.video import ffmpeg
from app.video.scene_render import DEFAULT_CAPTION_Y, SceneRenderError, render_scenes
from app.video.style_analysis import analyze_reference

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _caption_near(video_path: Path, t: float, y_fraction: float, tmp_path: Path, tol: float = 0.08) -> bool:
    """Direct, self-contained check that a caption is burned in near ``y_fraction`` at time ``t``: find the
    row with the most combined bright-text-and-dark-box signal in a real extracted frame, at full render
    resolution (no downscale, no cross-row smoothing), and check it both scores highly and sits near the
    expected position. Deliberately independent of style_analysis's own caption detector, which samples a
    heavily downscaled frame and smooths scores over a fixed line-height window - tuned to pick out a
    short, per-word-highlighted caption "in the wild" against an arbitrary busy background, a different
    shape from this renderer's own whole-phrase boxed caption, and liable to dilute a tightly-boxed line's
    peak with the window's surrounding padding. This check asks the only question that actually matters
    here: did render_scenes visibly burn a caption in, roughly where asked - avoid sampling ``t`` inside
    the final fade-out, where every frame's brightness (caption included) is deliberately dimmed to black."""
    png = tmp_path / f"cap_{video_path.stem}_{t}.png"
    ffmpeg.extract_frame(video_path, t, png)
    frame = cv2.imread(str(png))
    assert frame is not None
    h = frame.shape[0]
    gray = frame.mean(axis=2)
    value = frame.max(axis=2)
    bright = (value > 200).mean(axis=1)
    dark = (gray < 60).mean(axis=1)
    row_score = np.minimum(bright, dark)
    y = int(row_score.argmax())
    return bool(row_score[y] > 0.05 and abs(y / h - y_fraction) < tol)


@pytest.fixture(scope="module")
def clip_a(tmp_path_factory) -> Path:
    """A plain, solidly-coloured landscape clip with tone audio (to be cover-cropped to portrait). A
    SOLID background, not a busy pattern like testsrc2, so a burned caption is unambiguous to detect -
    tests/test_style_analysis.py's own caption tests use the same approach, for the same reason, and its
    saturation test uses this same colour (0x4060A0) rather than grey, which has zero saturation to grade."""
    out = tmp_path_factory.mktemp("scene_render") / "a.mp4"
    ffmpeg.run([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=0x4060A0:s=960x540:r=25:d=3",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=3",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(out),
    ], timeout=120)
    return out


@pytest.fixture(scope="module")
def clip_b(tmp_path_factory) -> Path:
    """A second, differently-coloured, silent (no audio stream) clip - scenes must not require source
    audio, and a generation must be able to mix footage from more than one distinct source."""
    out = tmp_path_factory.mktemp("scene_render") / "b.mp4"
    ffmpeg.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=0x202030:s=960x540:r=25:d=2.5",
        "-c:v", "libx264", "-preset", "ultrafast", "-an", str(out),
    ], timeout=120)
    return out


@pytest.fixture(scope="module")
def music_file(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("scene_render") / "music.mp3"
    ffmpeg.run([
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
        "-c:a", "libmp3lame", str(out),
    ], timeout=60)
    return out


def _scenes(n: int, seconds: float = 1.5, text: str = "HELLO WORLD") -> list[ScriptScene]:
    return [ScriptScene(index=i, text=text, estimated_seconds=seconds) for i in range(n)]


def test_render_scenes_produces_a_real_1080x1920_video_with_default_captions(tmp_path, clip_a, clip_b):
    scenes = _scenes(2, seconds=1.5)
    media = {0: clip_a, 1: clip_b}
    meta = render_scenes(scenes, media, tmp_path / "out.mp4", tmp_path / "thumb.jpg", tmp_path / "work")

    assert (tmp_path / "out.mp4").exists() and (tmp_path / "thumb.jpg").exists()
    info = ffmpeg.probe(tmp_path / "out.mp4")
    assert info.display_size == (1080, 1920)
    assert info.has_video and info.has_audio
    assert abs(info.duration - 3.0) < 0.3  # 2 scenes x 1.5s
    assert meta["scenes_rendered"] == 2
    assert meta["scenes_skipped_no_footage"] == 0
    assert meta["voiceover"] is False
    assert meta["captioned"] is True  # default-on, see scene_render.DEFAULT_CAPTION_Y

    # A caption is burned in near the default position in BOTH scenes (clip_a's and clip_b's segments) -
    # sampled well clear of the final 0.4s fade-out (scene 1 runs 1.5s-3.0s, fade starts at 2.6s).
    out = tmp_path / "out.mp4"
    assert _caption_near(out, 0.5, DEFAULT_CAPTION_Y, tmp_path)  # scene 0, clip_a
    assert _caption_near(out, 2.0, DEFAULT_CAPTION_Y, tmp_path)  # scene 1, clip_b


def test_render_scenes_without_captions_burns_in_no_text(tmp_path, clip_a):
    scenes = _scenes(1, seconds=1.2)
    meta = render_scenes(scenes, {0: clip_a}, tmp_path / "out.mp4", tmp_path / "thumb.jpg", tmp_path / "work", captions=False)
    assert meta["captioned"] is False
    profile = analyze_reference(tmp_path / "out.mp4")
    assert profile.captions.band == "none"


def test_render_scenes_applies_the_style_colour_filter(tmp_path, clip_a):
    scenes = _scenes(1, seconds=1.5)
    plain = tmp_path / "plain.mp4"
    graded = tmp_path / "graded.mp4"
    render_scenes(scenes, {0: clip_a}, plain, tmp_path / "thumb1.jpg", tmp_path / "work1", captions=False)
    render_scenes(
        scenes, {0: clip_a}, graded, tmp_path / "thumb2.jpg", tmp_path / "work2",
        render_params={"color_filter": "eq=saturation=2.2"}, captions=False,
    )
    sat_plain = analyze_reference(plain).mean_saturation
    sat_graded = analyze_reference(graded).mean_saturation
    assert sat_graded > sat_plain  # the extracted style's colour grade measurably changed the output


def test_render_scenes_uses_the_given_caption_position_and_colour(tmp_path, clip_a):
    scenes = _scenes(1, seconds=1.5, text="short caption text")
    out = tmp_path / "out.mp4"
    render_scenes(
        scenes, {0: clip_a}, out, tmp_path / "thumb.jpg", tmp_path / "work",
        render_params={"caption_y": 0.15, "caption_dominant_color": "#FFD400"},
    )
    profile = analyze_reference(out)
    assert profile.captions.band in ("top", "upper")
    assert abs(profile.captions.y_fraction - 0.15) < 0.12


def test_render_scenes_skips_a_scene_with_no_footage_and_still_renders_the_rest(tmp_path, clip_a):
    scenes = _scenes(2, seconds=1.2)  # scene 1 gets no footage entry
    meta = render_scenes(scenes, {0: clip_a}, tmp_path / "out.mp4", tmp_path / "thumb.jpg", tmp_path / "work")
    assert meta["scenes_rendered"] == 1
    assert meta["scenes_skipped_no_footage"] == 1
    info = ffmpeg.probe(tmp_path / "out.mp4")
    assert abs(info.duration - 1.2) < 0.3


def test_render_scenes_raises_when_nothing_is_renderable(tmp_path, clip_a):
    scenes = _scenes(1)
    with pytest.raises(SceneRenderError):
        render_scenes(scenes, {}, tmp_path / "out.mp4", tmp_path / "thumb.jpg", tmp_path / "work")


def test_render_scenes_wraps_a_long_caption_without_overflowing_the_frame(tmp_path, clip_a):
    # The exact sentence that overflowed the 1080px frame (clipped at both edges) before this wrap/shrink
    # fix - a plain scene_planner sentence, nothing contrived.
    long_text = "De oceaan is nog grotendeels onontdekt."
    scenes = _scenes(1, seconds=2.0, text=long_text)
    out = tmp_path / "out.mp4"
    render_scenes(scenes, {0: clip_a}, out, tmp_path / "thumb.jpg", tmp_path / "work")

    png = tmp_path / "long_caption_frame.png"
    ffmpeg.extract_frame(out, 1.0, png)
    frame = cv2.imread(str(png))
    assert frame is not None
    h, w = frame.shape[:2]
    gray = frame.mean(axis=2)
    value = frame.max(axis=2)

    # A caption box is genuinely present (clip_a is a solid, far-from-black 0x4060A0 fill, so any clearly
    # dark pixels can only be the caption's backing box).
    assert (gray < 60).mean() > 0.03
    # ...and some caption text is burned in along with it (same bright/dark-row heuristic as _caption_near).
    bright = (value > 200).mean(axis=1)
    dark = (gray < 60).mean(axis=1)
    assert np.minimum(bright, dark).max() > 0.05

    # The whole point of wrapping/shrinking rather than letting the line run off-frame: the box must stay
    # within the margin on both sides, at every row, not just touch down somewhere in the middle - so
    # neither the very first nor the very last column should show the box's near-black fill anywhere.
    assert not (gray[:, 0] < 60).any(), "caption box reaches the left frame edge"
    assert not (gray[:, w - 1] < 60).any(), "caption box reaches the right frame edge"


def test_render_scenes_mixes_in_background_music(tmp_path, clip_a, music_file):
    scenes = _scenes(1, seconds=2.0)
    meta = render_scenes(
        scenes, {0: clip_a}, tmp_path / "out.mp4", tmp_path / "thumb.jpg", tmp_path / "work", music_path=music_file,
    )
    assert meta["music"] == music_file.name
    info = ffmpeg.probe(tmp_path / "out.mp4")
    assert info.has_audio
