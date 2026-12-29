"""Reference-video style extraction: every test below builds a real, ffmpeg-encoded clip with a KNOWN
property (a caption burned at a known position/color, a known saturation, a known motion level, a known
cut cadence) and asserts ``analyze_reference`` actually measures it - no mocking, no fixtures of
pre-computed numbers."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.video.style_analysis import (
    CaptionBandProfile,
    StyleAnalysisError,
    StyleProfile,
    _dominant_and_accent_colors,
    analyze_reference,
    profile_from_dict,
    to_render_params,
)

FONT = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "Poppins-Bold.ttf"


def _drawtext_clip(tmp_path, name, *, text, y_frac, fontcolor, bg="0x4060A0", w=360, h=640, dur=5.0, fps=8):
    out = tmp_path / name
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={bg}:s={w}x{h}:d={dur}:r={fps}",
        "-vf", f"drawtext=fontfile={FONT}:text='{text}':fontsize=40:fontcolor={fontcolor}:bordercolor=black:"
        f"borderw=6:x=(w-text_w)/2:y=h*{y_frac}",
        "-pix_fmt", "yuv420p", str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def _plain_clip(tmp_path, name, *, bg="0x606060", saturation=None, w=360, h=640, dur=5.0, fps=8):
    out = tmp_path / name
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c={bg}:s={w}x{h}:d={dur}:r={fps}"]
    if saturation is not None:
        cmd += ["-vf", f"eq=saturation={saturation}"]
    cmd += ["-pix_fmt", "yuv420p", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


def _raw_frames_clip(tmp_path, name, frame_fn, *, w=360, h=640, fps=8, dur=5.0):
    """Pipe hand-built numpy BGR frames straight into ffmpeg - the same technique
    ``tests/test_video.py::_talking_pair`` uses - so motion/cut ground truth is exact, with none of
    drawtext/zoompan/testsrc's own built-in animation quirks to account for."""
    out = tmp_path / name
    n = int(dur * fps)
    cmd = [
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-", "-pix_fmt", "yuv420p", str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        proc.stdin.write(frame_fn(i, n, w, h).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    return out


# --------------------------------------------------------------------------------------------------
# Captions: position + color


def test_detects_a_persistent_caption_band_and_its_color(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    clip = _drawtext_clip(tmp_path, "lower_white.mp4", text="HELLO WORLD", y_frac=0.70, fontcolor="white")
    profile = analyze_reference(clip)
    assert profile.captions.band == "lower"
    assert 0.6 < profile.captions.y_fraction < 0.85
    assert profile.captions.frame_coverage > 0.8
    # near-white: all three channels high and close together
    rgb = [int(profile.captions.dominant_color[i:i + 2], 16) for i in (1, 3, 5)]
    assert all(v > 200 for v in rgb)


def test_a_saturated_colored_caption_is_still_detected_and_its_hue_recovered(tmp_path, ffmpeg_available):
    """Grayscale luma rates pure yellow as barely "bright" (Y ~= 0.3R + 0.59G + 0.11B), which would miss
    a colored caption fill entirely if brightness were judged on luma - this is why detection uses the
    per-pixel max(B, G, R) instead; this test is the regression guard for that."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    clip = _drawtext_clip(tmp_path, "top_yellow.mp4", text="TOP CAPTION", y_frac=0.10, fontcolor="0xFFD400",
                           bg="0x202020")
    profile = analyze_reference(clip)
    assert profile.captions.band == "top"
    assert profile.captions.y_fraction < 0.25
    assert profile.captions.frame_coverage > 0.8
    r, g, b = (int(profile.captions.dominant_color[i:i + 2], 16) for i in (1, 3, 5))
    assert r > 200 and g > 150 and b < 100  # recognizably yellow/gold, not white or black


def test_plain_footage_with_no_caption_reports_none(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    clip = _plain_clip(tmp_path, "plain.mp4")
    profile = analyze_reference(clip)
    assert profile.captions.band == "none"
    assert profile.captions.frame_coverage == 0.0


def test_dominant_and_accent_colors_separates_fill_from_rotating_emphasis():
    """Direct unit test of the color-bucketing helper: a mostly-white caption with a chunk of saturated
    red pixels (a rotating emphasis word, as in the rolling_headline preset) should report white as
    dominant and red as the lone accent, not average them into pink."""
    white = np.tile(np.array([250, 250, 250], dtype=np.uint8), (400, 1)).reshape(400, 3)
    red = np.tile(np.array([20, 20, 230], dtype=np.uint8), (80, 1)).reshape(80, 3)  # BGR: strong red
    pixels = np.concatenate([white, red], axis=0)
    dominant, accents = _dominant_and_accent_colors(pixels)
    dr, dg, db = (int(dominant[i:i + 2], 16) for i in (1, 3, 5))
    assert dr > 200 and dg > 200 and db > 200  # dominant stays whitish, not pulled pink by the accent
    assert len(accents) == 1
    ar, ag, ab = (int(accents[0][i:i + 2], 16) for i in (1, 3, 5))
    assert ar > 180 and ag < 80 and ab < 80  # the recovered accent reads as red


def test_dominant_and_accent_colors_handles_no_pixels():
    assert _dominant_and_accent_colors(np.zeros((0, 3))) == ("#ffffff", [])


# --------------------------------------------------------------------------------------------------
# Color grade


def test_color_grade_saturation_ordering_matches_the_known_eq_filter(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    # a neutral gray background has zero saturation regardless of any eq= multiplier, so this needs an
    # actually colorful base to make the comparison meaningful.
    colorful = "0x4060A0"
    low = analyze_reference(_plain_clip(tmp_path, "sat_low.mp4", bg=colorful, saturation=0.2))
    base = analyze_reference(_plain_clip(tmp_path, "sat_base.mp4", bg=colorful))
    high = analyze_reference(_plain_clip(tmp_path, "sat_high.mp4", bg=colorful, saturation=1.8))
    assert low.mean_saturation < base.mean_saturation < high.mean_saturation
    # to_render_params should recommend nudging a render in the opposite direction of a washed-out
    # reference and leave a reference that is already near-neutral alone.
    assert "saturation=" in (to_render_params(high)["color_filter"] or "")


# --------------------------------------------------------------------------------------------------
# Motion


def test_motion_distinguishes_static_from_dynamic_footage(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")

    def still(i, n, w, h):
        return np.zeros((h, w, 3), np.uint8)

    def sweeping_bar(i, n, w, h):
        frame = np.zeros((h, w, 3), np.uint8)
        x = int((i / max(1, n - 1)) * (w - 160))
        frame[:, x:x + 160] = 255
        return frame

    static_clip = _raw_frames_clip(tmp_path, "static.mp4", still)
    dynamic_clip = _raw_frames_clip(tmp_path, "dynamic.mp4", sweeping_bar)

    static_profile = analyze_reference(static_clip)
    dynamic_profile = analyze_reference(dynamic_clip)

    assert static_profile.motion == "static"
    assert static_profile.motion_intensity == 0.0
    assert dynamic_profile.motion_intensity > static_profile.motion_intensity
    assert dynamic_profile.motion == "dynamic"


# --------------------------------------------------------------------------------------------------
# Pacing (scene cuts)


def test_pacing_matches_a_known_cut_cadence(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    colors = [(0, 0, 0), (255, 255, 255), (0, 0, 0)]  # 3 segments -> exactly 2 hard cuts over 6s

    def frame_fn(i, n, w, h):
        seg = n // 3
        c = colors[min(2, i // seg)]
        return np.full((h, w, 3), c, np.uint8)

    clip = _raw_frames_clip(tmp_path, "cuts.mp4", frame_fn, dur=6.0)
    profile = analyze_reference(clip)
    assert profile.cuts_per_minute == pytest.approx(20.0, abs=2.0)  # 2 cuts / 6s * 60
    assert profile.avg_shot_seconds == pytest.approx(2.0, abs=0.3)


# --------------------------------------------------------------------------------------------------
# Whole-profile plumbing


def test_analyze_reference_raises_on_a_video_with_no_video_stream(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    audio_only = tmp_path / "audio_only.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", str(audio_only)],
        check=True, capture_output=True,
    )
    with pytest.raises(StyleAnalysisError):
        analyze_reference(audio_only)


def test_to_render_params_exposes_the_numbers_render_py_and_footage_consume(tmp_path, ffmpeg_available):
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    clip = _drawtext_clip(tmp_path, "params.mp4", text="HI", y_frac=0.46, fontcolor="white")
    params = to_render_params(analyze_reference(clip))
    assert params["caption_y"] is not None and 0.3 < params["caption_y"] < 0.6
    assert 1.0 <= params["shot_seconds"] <= 8.0
    assert params["motion"] in ("static", "subtle", "dynamic")
    assert params["aspect_ratio"] == pytest.approx(0.5625, abs=0.01)


def test_profile_round_trips_through_plain_dicts(tmp_path, ffmpeg_available):
    """The API/DB layer stores StyleProfile as JSON; this is the exact round trip they rely on."""
    if not ffmpeg_available:
        pytest.skip("ffmpeg not installed")
    clip = _plain_clip(tmp_path, "roundtrip.mp4")
    profile = analyze_reference(clip)
    rebuilt = profile_from_dict(profile.to_dict())
    assert rebuilt == profile
    assert isinstance(rebuilt, StyleProfile)
    assert isinstance(rebuilt.captions, CaptionBandProfile)


# NOTE on the false-positive guard: `_MIN_BAND_COVERAGE` (0.55) was tuned against a real, unscripted
# interview clip with no burned-in captions (skin tones and bright clothing trip the per-frame text test
# now and then, around 0.47 coverage, but nowhere near as consistently as an actual caption). That video
# isn't something this repo can ship as a committed fixture, so it isn't re-asserted here as an automated
# test - a hand-built synthetic stand-in (a pasted static photo) turned out to be *more* consistent than
# real footage, not less, and would only have encoded a false guarantee.
