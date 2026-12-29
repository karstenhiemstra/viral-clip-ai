"""Caption engine: word-timed ASS subtitles burned in by ffmpeg/libass.

The look is the CapCut template the user chose (the reference screenshot is the source of truth):
* Poppins ExtraBold, UPPERCASE, white with a black outline and a soft drop shadow;
* one line of up to ~4 words, centred horizontally at 76% of the frame height (two lines if a line would
  get too wide);
* the word that is being spoken sits on a solid sky-blue box (slightly rounded corners) that jumps from
  word to word in sync with the speech; the text on it stays white with its black outline;
* no other colours, no pop/scale animation.

The "keyword_banner" preset keeps those word-synced captions and adds a second, separate overlay: a short
quotable phrase from the clip (chosen by the AI, see ``app.ai.evaluator``/``Clip.banner_phrases``), shown
big and centred mid-frame for a moment, after the viral "podcast clip" reference style (e.g. a clip of
Forrest Galante on orcas): bold white UPPERCASE, black outline, with its last word underlined by a short,
rounded, coloured highlighter bar - the "payoff word" of the phrase. It never overlaps the running
captions in time or on-screen, and never stacks two banners at once (``banner_events``).

The "rolling_headline" preset is a different, complete caption look (no per-word CapCut boxes at all),
after a second viral "podcast clip" template (an interview supercut, e.g. channel "Odd Dude"): a short
(2-3 word) phrase of whatever is being said right now sits big, bold, centred and UPPERCASE, and is simply
replaced by the next phrase as the speech moves on - it never highlights one word at a time, it rolls over
phrase by phrase. One word per phrase - whichever is one of the clip's own ``emphasis_words`` - is drawn in
a solid accent colour instead of white, cycling through a small palette so two highlighted phrases in a row
are never the same colour. Underneath it, a second, smaller line stays on screen completely unchanged for
the whole clip (e.g. the channel's own tag/branding) - never derived from the speech - with its own last
word always in the accent colour (``rolling_headline_events``).

libass cannot draw a box behind one word of a line, so every word is its own event, placed with the
font's advance widths (``assets/fonts/Poppins-ExtraBold.metrics.json``), and the box is a vector drawing
at exactly that place - text and box always line up.

The "Blurred achtergrond" layout (sharp video in the middle, blurred copy above and below) has its own look,
after the user's reference: the caption is a label in the upper blurred band - black Poppins Bold in normal
case on a white box with rounded corners, one box per line, no word highlight (``LABEL``, chosen with
``caption_preset_for``).

Captions are a transcription in the spoken language (see ``app.ai.language``); this module only formats
and times them. The user can edit the captions of a clip: the automatic grouping is offered as a list of
cues ({start, end, text} in clip time, see ``auto_cues``), edited cues are stored on the clip and turned
back into word groups for the same style and highlight (``cues_to_groups``).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache

from app.config import get_settings

PLAY_W, PLAY_H = 1080, 1920


def ass_color(hex_rgb: str, alpha: int = 0) -> str:
    """'#RRGGBB' -> '&HAABBGGRR' (ASS uses BGR + inverted alpha)."""
    h = hex_rgb.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


@dataclass(frozen=True)
class CaptionStyle:
    name: str
    font: str
    metrics: str  # advance-width table of the font in assets/fonts
    size: int  # ASS font size (libass: = winAscent + winDescent of the font, in script pixels)
    color: str
    outline_color: str
    outline: float
    shadow: float
    shadow_color: str
    shadow_alpha: int
    box_color: str  # box behind the spoken word
    box_pad_x: float  # horizontal padding of the box, in em
    box_height: float  # box height as a multiple of the cap height
    box_radius: float  # px
    uppercase: bool
    max_words: int
    max_chars: int
    max_line_width: float  # fraction of the frame width
    word_gap: float  # extra space between words (advance), in em
    line_gap: float  # px between two lines
    y: float  # vertical centre of the captions, fraction of the frame height
    label: bool = False  # a white box behind each whole line (no word highlight), see LABEL
    bold: bool = False  # ASS bold flag (selects the Bold face of a font family)


CAPCUT = CaptionStyle(
    name="capcut", font="Poppins ExtraBold", metrics="Poppins-ExtraBold.metrics.json", size=130,
    color="#FFFFFF", outline_color="#000000", outline=5, shadow=3, shadow_color="#000000", shadow_alpha=0x70,
    box_color="#28A7F0", box_pad_x=0.14, box_height=1.46, box_radius=7, uppercase=True,
    max_words=4, max_chars=22, max_line_width=0.88, word_gap=0.30, line_gap=14, y=0.76,
)
# Captions of the "Blurred achtergrond" layout: a label in the upper blurred band.
LABEL = CaptionStyle(
    name="label", font="Poppins", metrics="Poppins-Bold.metrics.json", size=104, color="#000000",
    outline_color="#FFFFFF", outline=0, shadow=0, shadow_color="#000000", shadow_alpha=0xFF, box_color="#FFFFFF",
    box_pad_x=0.42, box_height=2.05, box_radius=16, uppercase=False, max_words=8, max_chars=38,
    max_line_width=0.84, word_gap=0.0, line_gap=0, y=0.2, label=True, bold=True,
)
PRESETS: dict[str, CaptionStyle] = {"capcut": CAPCUT, "label": LABEL}
# Clips and settings from before the CapCut style: they now get the CapCut style too.
LEGACY_PRESETS = ("dynamic", "bold_white", "minimal")
# "keyword_banner" is not a distinct caption style: it renders the normal CapCut captions (see get_style's
# fallback below) plus the banner overlay built by ``banner_events``.
KEYWORD_BANNER = "keyword_banner"

# Banner overlay (keyword_banner preset): bigger than the running captions, mid-frame, with a coloured
# highlighter bar under its last ("payoff") word.
BANNER_FONT = CAPCUT.font
BANNER_METRICS = CAPCUT.metrics
BANNER_SIZE = 150
BANNER_COLOR = "#FF3B30"  # highlighter-bar accent colour
BANNER_Y = 0.46  # vertical centre, fraction of frame height - above the running captions (0.76)
BANNER_MAX_LINE_WIDTH = 0.86
BANNER_HOLD_SECONDS = 1.1  # minimum time a banner stays on screen, even for a very short phrase
BANNER_GAP_SECONDS = 0.15  # never two banners back-to-back with no breathing room

# "rolling_headline" preset: the clip's ONLY captions (replaces the CapCut word boxes, not an overlay on
# top of them). Two always-on lines, "Headline" (the rolling phrase) and "Tag" (the static line).
ROLLING_HEADLINE = "rolling_headline"
HEADLINE_FONT = CAPCUT.font
HEADLINE_METRICS = CAPCUT.metrics
HEADLINE_SIZE = 140  # a little bigger than the running CapCut captions (130)
HEADLINE_Y = 0.46  # vertical centre of the two-line block, fraction of frame height
HEADLINE_MAX_LINE_WIDTH = 0.88
HEADLINE_MAX_WORDS = 3  # a phrase is at most this many words before it rolls over to the next one
HEADLINE_MAX_CHARS = 20
HEADLINE_MIN_SECONDS = 0.9  # a phrase is shown at least this long, even if it is spoken faster
HEADLINE_GAP = 0.038  # vertical gap headline -> tag line, fraction of frame height
TAGLINE_SIZE = 86  # smaller than the headline, like the reference's static sub-line
TAGLINE_COLOR = "#FF3B30"  # the tag line's own last word is always this colour
# One word per phrase (an "emphasis" word, see ``app.ai.evaluator``) is drawn in one of these instead of
# white, cycling in this order so consecutive highlighted phrases are never the same colour.
HEADLINE_ACCENTS = ("#FFD400", "#F2901E", "#A078F0", "#2E9BFF", "#FF3B30")


def get_style(preset: str | None) -> CaptionStyle | None:
    """The caption style for a clip's preset; None = no captions."""
    if preset == "none":
        return None
    return PRESETS.get(preset or "capcut", CAPCUT)


def caption_preset_for(preset: str | None, layout: str | None) -> str:
    """The caption style that is rendered: the user's preset, except that the "Blurred achtergrond" layout
    (fit_blur) has its own label look. "none" always means no captions."""
    if preset == "none":
        return "none"
    return "label" if layout == "fit_blur" else (preset or "capcut")


def blurred_positions(fg_height: int) -> tuple[int, int]:
    """(caption centre y, title centre y) for the Blurred layout: in the upper blurred band above the
    sharp video (``fg_height`` px high, centred). A source that fills the frame has no band: near the top."""
    top = (PLAY_H - fg_height) / 2
    if top < 300:
        return int(PLAY_H * LABEL.y), int(PLAY_H * 0.07)
    return int(top * 0.62), int(top * 0.26)


_FINAL_PUNCT = re.compile(r"[.!?…]$")


@dataclass
class CaptionWord:
    start: float
    end: float
    text: str


def _escape(text: str) -> str:
    return text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")


def _ts(t: float) -> str:
    t = max(0.0, t)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def group_words(words: list[CaptionWord], style: CaptionStyle) -> list[list[CaptionWord]]:
    groups: list[list[CaptionWord]] = []
    cur: list[CaptionWord] = []
    for w in words:
        if cur:
            chars = sum(len(x.text) + 1 for x in cur) + len(w.text)
            gap = w.start - cur[-1].end
            if len(cur) >= style.max_words or chars > style.max_chars or gap > 0.45 or _FINAL_PUNCT.search(cur[-1].text):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def _group_end(groups: list[list[CaptionWord]], gi: int) -> float:
    """When a caption group disappears: hold briefly after the last word, never overlap the next group."""
    group = groups[gi]
    g_start, g_end = group[0].start, group[-1].end
    nxt = groups[gi + 1][0].start if gi + 1 < len(groups) else g_end + 0.6
    g_end = max(g_end, min(nxt, g_end + 0.35))
    return max(g_end, g_start + 0.25)


def caption_y(face_bottom_ratio: float | None, face_top_ratio: float | None, layout: str) -> int:
    """Vertical centre of the captions in the 1080x1920 frame: where the reference template has them (76%),
    or between the two halves of a split screen."""
    if layout == "split":
        return int(PLAY_H * 0.5)
    return int(PLAY_H * CAPCUT.y)


def _display_text(w: CaptionWord, style: CaptionStyle) -> str:
    t = w.text.strip().strip(".,;:…")  # the template shows words without trailing punctuation (keeps ? and !)
    return t.upper() if style.uppercase else t


@lru_cache(maxsize=4)
def _font_metrics(name: str) -> dict:
    return json.loads((get_settings().fonts_dir / name).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class _Font:
    em: float  # px per em at the style's ASS size
    cap: float  # cap height in px
    cap_shift: float  # caps centre relative to an \an5 position (px, positive = higher)
    advances: dict
    default: float
    upm: int

    def width(self, text: str) -> float:
        return sum(self.advances.get(c, self.default) for c in text) / self.upm * self.em


def _font(style: CaptionStyle) -> _Font:
    m = _font_metrics(style.metrics)
    upm = m["units_per_em"]
    em = style.size * upm / (m["win_ascent"] + m["win_descent"])
    shift = (m["cap_height"] / 2 - (m["win_ascent"] - m["win_descent"]) / 2) / upm * em
    return _Font(em, m["cap_height"] / upm * em, shift, m["advances"], m["default_advance"], upm)


def _box(x: float, y: float, w: float, h: float, r: float, color: str | None = None) -> str:
    """Rounded rectangle as an ASS vector drawing at top-left (x, y). ``color`` overrides the Style's own
    fill colour for this one event (e.g. the banner's highlighter bar, drawn with the "Box" style)."""
    w, h, r = round(w), round(h), round(min(r, w / 2, h / 2))
    path = (f"m {r} 0 l {w - r} 0 b {w} 0 {w} 0 {w} {r} l {w} {h - r} b {w} {h} {w} {h} {w - r} {h} "
            f"l {r} {h} b 0 {h} 0 {h} 0 {h - r} l 0 {r} b 0 0 0 0 {r} 0")
    override = f"\\1c{_ass_fill(color)}" if color else ""
    return f"{{\\an7\\pos({round(x)},{round(y)}){override}\\bord0\\shad0\\p1}}{path}{{\\p0}}"


def _ass_fill(hex_rgb: str) -> str:
    """'#RRGGBB' -> '&HBBGGRR&', for a \\1c (primary/fill colour) override tag."""
    h = hex_rgb.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{b}{g}{r}&".upper()


_WORD_RE = re.compile(r"[^\w]+", re.UNICODE)


def _norm_token(text: str) -> str:
    return _WORD_RE.sub("", text).lower()


def _find_phrase(words: list[CaptionWord], phrase: str) -> list[CaptionWord] | None:
    """The first contiguous span of ``words`` whose text matches ``phrase`` word-for-word (punctuation and
    case ignored); None if the AI's phrase is not an exact quote from the clip (it is then skipped, never
    guessed or force-fit - a banner with invented words is worse than no banner)."""
    tokens = [t for t in (_norm_token(w) for w in phrase.split()) if t]
    if not tokens:
        return None
    hay = [_norm_token(w.text) for w in words]
    n = len(tokens)
    for i in range(len(words) - n + 1):
        if hay[i : i + n] == tokens:
            return words[i : i + n]
    return None


def banner_events(words: list[CaptionWord], phrases: list[str], y: int) -> list[str]:
    """ASS events for the keyword-banner overlay: each phrase in ``phrases`` that can be matched verbatim
    against ``words`` (clip-time captions words) is shown, big and centred, for a moment around when it is
    actually spoken, with its last word underlined by a coloured highlighter bar. Phrases are shown in the
    order they occur in the clip and never overlap each other."""
    style = CaptionStyle(
        name="banner", font=BANNER_FONT, metrics=BANNER_METRICS, size=BANNER_SIZE, color=CAPCUT.color,
        outline_color=CAPCUT.outline_color, outline=CAPCUT.outline + 1, shadow=CAPCUT.shadow,
        shadow_color=CAPCUT.shadow_color, shadow_alpha=CAPCUT.shadow_alpha, box_color=BANNER_COLOR,
        box_pad_x=0, box_height=1, box_radius=0, uppercase=True, max_words=6, max_chars=40,
        max_line_width=BANNER_MAX_LINE_WIDTH, word_gap=CAPCUT.word_gap, line_gap=22, y=y / PLAY_H,
    )
    font = _font(style)
    matches: list[tuple[list[CaptionWord], str]] = []
    for phrase in phrases:
        span = _find_phrase(words, phrase)
        if span:
            matches.append((span, phrase))
    matches.sort(key=lambda m: m[0][0].start)

    events: list[str] = []
    busy_until = -1.0
    for span, _phrase in matches:
        start = max(span[0].start, busy_until + BANNER_GAP_SECONDS)
        natural_end = max(span[-1].end, span[0].start + BANNER_HOLD_SECONDS)
        if start >= natural_end:
            continue
        end = start + max(natural_end - span[0].start, BANNER_HOLD_SECONDS)
        busy_until = end
        texts = [_display_text(w, style) for w in span]
        places = _layout(texts, style, font, y)
        for i, (txt, (cx, cy, width, scale)) in enumerate(zip(texts, places, strict=True)):
            if not txt:
                continue
            fs = f"\\fscx{round(scale * 100)}\\fscy{round(scale * 100)}" if scale < 1 else ""
            pos_y = cy + font.cap_shift * scale
            events.append(f"Dialogue: 3,{_ts(start)},{_ts(end)},Banner,,0,0,0,,{{\\an5\\pos({cx:.1f},{pos_y:.1f}){fs}}}{_escape(txt)}")
            if i == len(span) - 1:  # the payoff word: a short highlighter stroke under it, like the reference
                bar_h = max(8, font.cap * 0.13 * scale)
                bar_y = cy + font.cap * (0.58 * scale) + style.outline
                bar_w = width + 0.12 * font.em * scale
                events.append(
                    f"Dialogue: 2,{_ts(start)},{_ts(end)},Box,,0,0,0,,"
                    f"{_box(cx - bar_w / 2, bar_y, bar_w, bar_h, bar_h / 2, color=BANNER_COLOR)}"
                )
    return events


def _headline_chunks(words: list[CaptionWord], max_words: int, max_chars: int) -> list[list[CaptionWord]]:
    """Words -> short speech-timed phrases for the rolling headline (same breaking rules as the running
    captions, ``group_words``, just shorter): a new phrase starts at ``max_words`` words, ``max_chars``
    characters, a pause over 0.45s, or after sentence punctuation - never splitting a word."""
    groups: list[list[CaptionWord]] = []
    cur: list[CaptionWord] = []
    for w in words:
        if cur:
            chars = sum(len(x.text) + 1 for x in cur) + len(w.text)
            gap = w.start - cur[-1].end
            if len(cur) >= max_words or chars > max_chars or gap > 0.45 or _FINAL_PUNCT.search(cur[-1].text):
                groups.append(cur)
                cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def rolling_headline_events(
    words: list[CaptionWord], emphasis: list[str], tagline: str | None, y: int, duration: float,
) -> list[str]:
    """ASS events for the ``rolling_headline`` preset: the clip's only captions. A short phrase of the
    current speech (``_headline_chunks``) sits big and centred, one phrase at a time; the first word in it
    that is also one of the clip's own ``emphasis`` words (already verified against the clip's text, see
    ``app.ai.evaluator.emphasis_from_text``) is drawn in a solid accent colour, cycling through
    ``HEADLINE_ACCENTS`` - never guessed, never on a word that was not actually flagged. ``tagline``: a
    short, completely static line shown under it for the whole clip, its last word always in
    ``TAGLINE_COLOR``; skipped entirely when there is none configured."""
    emph = {_norm_token(w) for w in emphasis}
    style = CaptionStyle(
        name="headline", font=HEADLINE_FONT, metrics=HEADLINE_METRICS, size=HEADLINE_SIZE, color=CAPCUT.color,
        outline_color=CAPCUT.outline_color, outline=CAPCUT.outline + 1, shadow=CAPCUT.shadow,
        shadow_color=CAPCUT.shadow_color, shadow_alpha=CAPCUT.shadow_alpha, box_color="#000000", box_pad_x=0,
        box_height=1, box_radius=0, uppercase=True, max_words=HEADLINE_MAX_WORDS, max_chars=HEADLINE_MAX_CHARS,
        max_line_width=HEADLINE_MAX_LINE_WIDTH, word_gap=CAPCUT.word_gap, line_gap=16, y=y / PLAY_H,
    )
    font = _font(style)
    chunks = _headline_chunks(words, HEADLINE_MAX_WORDS, HEADLINE_MAX_CHARS)
    events: list[str] = []
    accent_i = 0
    for ci, chunk in enumerate(chunks):
        start = chunk[0].start
        nxt = chunks[ci + 1][0].start if ci + 1 < len(chunks) else chunk[-1].end + HEADLINE_MIN_SECONDS
        end = max(start + HEADLINE_MIN_SECONDS, min(chunk[-1].end + 0.2, nxt))
        texts = [_display_text(w, style) for w in chunk]
        places = _layout(texts, style, font, y)
        accent_idx = next((i for i, w in enumerate(chunk) if _norm_token(w.text) in emph), None)
        color = HEADLINE_ACCENTS[accent_i % len(HEADLINE_ACCENTS)] if accent_idx is not None else None
        if color:
            accent_i += 1
        for i, (txt, (cx, cy, _width, scale)) in enumerate(zip(texts, places, strict=True)):
            if not txt:
                continue
            fs = f"\\fscx{round(scale * 100)}\\fscy{round(scale * 100)}" if scale < 1 else ""
            tag = f"\\1c{_ass_fill(color)}" if i == accent_idx and color else ""
            pos_y = cy + font.cap_shift * scale
            events.append(f"Dialogue: 1,{_ts(start)},{_ts(end)},Headline,,0,0,0,,{{\\an5\\pos({cx:.1f},{pos_y:.1f}){fs}{tag}}}{_escape(txt)}")

    tag_words = [t for t in (tagline or "").upper().split() if t]
    if tag_words:
        tag_style = CaptionStyle(
            name="tag", font=HEADLINE_FONT, metrics=HEADLINE_METRICS, size=TAGLINE_SIZE, color=CAPCUT.color,
            outline_color=CAPCUT.outline_color, outline=CAPCUT.outline, shadow=CAPCUT.shadow,
            shadow_color=CAPCUT.shadow_color, shadow_alpha=CAPCUT.shadow_alpha, box_color="#000000", box_pad_x=0,
            box_height=1, box_radius=0, uppercase=True, max_words=len(tag_words), max_chars=999,
            max_line_width=HEADLINE_MAX_LINE_WIDTH, word_gap=CAPCUT.word_gap, line_gap=0,
            y=(y + HEADLINE_GAP * PLAY_H) / PLAY_H,
        )
        tfont = _font(tag_style)
        ty = y + int(HEADLINE_GAP * PLAY_H)
        places = _layout(tag_words, tag_style, tfont, ty)
        for i, (txt, (cx, cy, _width, scale)) in enumerate(zip(tag_words, places, strict=True)):
            fs = f"\\fscx{round(scale * 100)}\\fscy{round(scale * 100)}" if scale < 1 else ""
            tag = f"\\1c{_ass_fill(TAGLINE_COLOR)}" if i == len(tag_words) - 1 else ""
            pos_y = cy + tfont.cap_shift * scale
            events.append(f"Dialogue: 1,{_ts(0)},{_ts(duration)},Tag,,0,0,0,,{{\\an5\\pos({cx:.1f},{pos_y:.1f}){fs}{tag}}}{_escape(txt)}")
    return events


def _layout(texts: list[str], style: CaptionStyle, font: _Font, y: int) -> list[tuple[float, float, float, float]]:
    """(centre x, caps centre y, width, scale) per word: lines of at most ``max_line_width``, centred."""
    max_w = style.max_line_width * PLAY_W
    gap = style.word_gap * font.em
    widths = [font.width(t) for t in texts]
    lines: list[list[int]] = [[]]
    for i, w in enumerate(widths):
        cur = lines[-1]
        line_w = sum(widths[j] for j in cur) + gap * len(cur)
        if cur and line_w + w > max_w:
            lines.append([i])
        else:
            cur.append(i)
    line_h = font.cap * style.box_height + style.line_gap
    out: list[tuple[float, float, float, float]] = [(0.0, 0.0, 0.0, 1.0)] * len(texts)
    for li, line in enumerate(lines):
        total = sum(widths[j] for j in line) + gap * (len(line) - 1)
        scale = min(1.0, max_w / total) if total else 1.0  # one very long word: shrink that line to fit
        cy = y + (li - (len(lines) - 1) / 2) * line_h
        x = PLAY_W / 2 - total * scale / 2
        for j in line:
            out[j] = (x + widths[j] * scale / 2, cy, widths[j] * scale, scale)
            x += (widths[j] + gap) * scale
    return out


def _label_lines(texts: list[str], style: CaptionStyle, font: _Font) -> list[str]:
    """Words -> lines of at most ``max_line_width`` (as the font measures them)."""
    max_w = style.max_line_width * PLAY_W
    lines: list[str] = []
    for t in texts:
        if lines and font.width(lines[-1] + " " + t) <= max_w:
            lines[-1] += " " + t
        else:
            lines.append(t)
    return lines


def _label_events(lines: list[str], start: float, end: float, style: CaptionStyle, font: _Font, y: int) -> list[str]:
    """One white rounded box + one black text per line, the lines centred around ``y``."""
    events: list[str] = []
    bh = font.cap * style.box_height
    line_h = bh + style.line_gap
    for li, line in enumerate(lines):
        width = font.width(line)
        scale = min(1.0, style.max_line_width * PLAY_W / width) if width else 1.0  # one very long word
        cy = y + (li - (len(lines) - 1) / 2) * line_h
        bw = (width + 2 * style.box_pad_x * font.em) * scale
        fs = f"\\fscx{round(scale * 100)}\\fscy{round(scale * 100)}" if scale < 1 else ""
        events.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Box,,0,0,0,,{_box(PLAY_W / 2 - bw / 2, cy - bh / 2, bw, bh, style.box_radius)}")
        events.append(f"Dialogue: 1,{_ts(start)},{_ts(end)},Cap,,0,0,0,,{{\\an5\\pos({PLAY_W / 2:.1f},{cy + font.cap_shift * scale:.1f}){fs}}}{_escape(line)}")
    return events


def build_ass(
    words: list[CaptionWord],
    preset: str,
    *,
    y: int,
    emphasis: list[str] | None = None,
    title: str | None = None,
    title_duration: float = 2.8,
    groups: list[list[CaptionWord]] | None = None,
    title_y: int | None = None,
    banner_phrases: list[str] | None = None,
    duration: float | None = None,
    headline_tagline: str | None = None,
) -> str:
    """ASS subtitles in the CapCut style. ``groups`` (from ``cues_to_groups``): captions edited by the user,
    shown exactly at their own times; otherwise ``words`` are grouped automatically. ``emphasis``: the
    clip's own emphasis words - a no-op here except for ``preset == "rolling_headline"`` (every other preset
    draws no extra word colours). ``banner_phrases``: with ``preset == "keyword_banner"``, short verbatim
    quotes from the clip to also show as a big mid-frame banner (see ``banner_events``). ``duration``: the
    clip's total length, needed only to time ``headline_tagline``'s static line for ``"rolling_headline"``
    (falls back to the last word's end time when not given). Both are ignored for every other preset; for
    ``"rolling_headline"`` itself the normal per-word CapCut boxes are skipped entirely - see module
    docstring."""
    style = get_style(preset) or CAPCUT
    font = _font(style)
    shadow = ass_color(style.shadow_color, style.shadow_alpha)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {PLAY_W}
PlayResY: {PLAY_H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{style.font},{style.size},{ass_color(style.color)},{ass_color(style.color)},{ass_color(style.outline_color)},{shadow},{-1 if style.bold else 0},0,0,0,100,100,0,0,1,{style.outline},{style.shadow},5,0,0,0,1
Style: Box,{style.font},{style.size},{ass_color(style.box_color)},{ass_color(style.box_color)},{ass_color(style.box_color)},{ass_color(style.box_color)},0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Title,{style.font},64,{ass_color('#111111')},{ass_color('#111111')},{ass_color('#FFFFFF')},{ass_color('#FFFFFF', 0)},{-1 if style.bold else 0},0,0,0,100,100,0,0,3,18,0,5,80,80,0,1
Style: Banner,{BANNER_FONT},{BANNER_SIZE},{ass_color(CAPCUT.color)},{ass_color(CAPCUT.color)},{ass_color(CAPCUT.outline_color)},{ass_color(CAPCUT.shadow_color, CAPCUT.shadow_alpha)},0,0,0,0,100,100,0,0,1,{CAPCUT.outline + 1},{CAPCUT.shadow},5,0,0,0,1
Style: Headline,{HEADLINE_FONT},{HEADLINE_SIZE},{ass_color(CAPCUT.color)},{ass_color(CAPCUT.color)},{ass_color(CAPCUT.outline_color)},{ass_color(CAPCUT.shadow_color, CAPCUT.shadow_alpha)},0,0,0,0,100,100,0,0,1,{CAPCUT.outline + 1},{CAPCUT.shadow},5,0,0,0,1
Style: Tag,{HEADLINE_FONT},{TAGLINE_SIZE},{ass_color(CAPCUT.color)},{ass_color(CAPCUT.color)},{ass_color(CAPCUT.outline_color)},{ass_color(CAPCUT.shadow_color, CAPCUT.shadow_alpha)},0,0,0,0,100,100,0,0,1,{CAPCUT.outline},{CAPCUT.shadow},5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    if preset != ROLLING_HEADLINE:
        exact = groups is not None
        if groups is None:
            groups = group_words(words, style)
        for gi, group in enumerate(groups):
            g_start = group[0].start
            g_end = group[-1].end if exact else _group_end(groups, gi)
            texts = [_display_text(w, style) for w in group]
            if style.label:
                lines = _label_lines([t for t in texts if t], style, font)
                events += _label_events(lines, g_start, g_end, style, font, y) if lines else []
                continue
            places = _layout(texts, style, font, y)
            for i, (w, txt, (cx, cy, width, scale)) in enumerate(zip(group, texts, places, strict=True)):
                if not txt:
                    continue
                fs = f"\\fscx{round(scale * 100)}\\fscy{round(scale * 100)}" if scale < 1 else ""
                pos_y = cy + font.cap_shift * scale
                events.append(f"Dialogue: 1,{_ts(g_start)},{_ts(g_end)},Cap,,0,0,0,,{{\\an5\\pos({cx:.1f},{pos_y:.1f}){fs}}}{_escape(txt)}")
                # the spoken word sits on the box, from when it is said until the next word starts
                s = g_start if i == 0 else w.start
                e = group[i + 1].start if i + 1 < len(group) else g_end
                if e - s < 0.04:
                    continue
                bw = width + 2 * style.box_pad_x * font.em * scale
                bh = font.cap * style.box_height * scale
                events.append(f"Dialogue: 0,{_ts(s)},{_ts(e)},Box,,0,0,0,,{_box(cx - bw / 2, cy - bh / 2, bw, bh, style.box_radius)}")

    if title:
        ty = int(PLAY_H * 0.16) if title_y is None else title_y
        tpos = f"{{\\an5\\pos({PLAY_W // 2},{ty})\\fad(120,200)}}"
        events.append(f"Dialogue: 2,{_ts(0)},{_ts(title_duration)},Title,,0,0,0,,{tpos}{_escape(title[:70])}")
    if preset == KEYWORD_BANNER and banner_phrases and words:
        events += banner_events(words, banner_phrases, int(PLAY_H * BANNER_Y))
    if preset == ROLLING_HEADLINE and words:
        clip_duration = duration if duration is not None else words[-1].end
        events += rolling_headline_events(words, emphasis or [], headline_tagline, int(PLAY_H * HEADLINE_Y), clip_duration)
    return header + "\n".join(events) + "\n"


# --- manual editing -----------------------------------------------------------------------------------

MIN_CUE = 0.1  # seconds
MAX_CUES = 500
MAX_CUE_CHARS = 200


class CaptionError(ValueError):
    """Invalid edited captions (message is shown to the user)."""


def auto_cues(words: list[CaptionWord], preset: str, duration: float | None = None) -> list[dict]:
    """The automatic captions as editable cues [{start, end, text}] (clip time), timed like ``build_ass``
    and kept inside the clip, so saving them unchanged is always valid."""
    style = get_style(preset) or CAPCUT
    limit = duration if duration is not None else math.inf
    groups: list[list[CaptionWord]] = []
    for g in group_words(sorted((w for w in words if w.start < limit - MIN_CUE), key=lambda w: w.start), style):
        if groups and g[0].start - groups[-1][0].start < MIN_CUE:  # two people at once: one caption
            groups[-1] = groups[-1] + g
        else:
            groups.append(g)
    cues: list[dict] = []
    for gi, group in enumerate(groups):
        start = group[0].start
        end = _group_end(groups, gi)
        if gi + 1 < len(groups):
            end = min(end, groups[gi + 1][0].start)
        end = min(max(end, start + MIN_CUE), limit)
        cues.append({"start": round(start, 2), "end": round(end, 2), "text": " ".join(w.text for w in group)})
    return cues


def validate_cues(cues: list[dict], duration: float) -> list[dict]:
    """Clean and check edited cues: text present, 0 <= start < end <= clip duration, no overlaps."""
    if len(cues) > MAX_CUES:
        raise CaptionError(f"Maximaal {MAX_CUES} captions per clip")
    out = []
    for c in cues:
        text = " ".join(str(c.get("text") or "").split())
        try:
            start, end = float(c["start"]), float(c["end"])
        except (KeyError, TypeError, ValueError) as e:
            raise CaptionError("Elke caption heeft een starttijd en een eindtijd nodig") from e
        if not (math.isfinite(start) and math.isfinite(end)):
            raise CaptionError("Ongeldige tijd")
        out.append({"start": round(start, 3), "end": round(end, 3), "text": text})
    out.sort(key=lambda c: (c["start"], c["end"]))
    for i, c in enumerate(out, 1):
        if not c["text"]:
            raise CaptionError(f"Caption {i} is leeg: typ tekst of verwijder de caption")
        if len(c["text"]) > MAX_CUE_CHARS:
            raise CaptionError(f"Caption {i} is te lang (max. {MAX_CUE_CHARS} tekens): splits hem op")
        if c["start"] < 0:
            raise CaptionError(f"Caption {i} begint vóór het begin van de clip")
        if c["end"] > duration + 0.05:
            raise CaptionError(f"Caption {i} eindigt na het einde van de clip ({duration:.1f} s)")
        if c["end"] - c["start"] < MIN_CUE - 1e-6:
            raise CaptionError(f"Caption {i}: de eindtijd moet na de starttijd liggen")
    for i in range(1, len(out)):
        prev, cur = out[i - 1], out[i]
        if prev["end"] > cur["start"]:
            if prev["end"] - cur["start"] > 0.15 or cur["start"] - prev["start"] < MIN_CUE - 1e-6:
                raise CaptionError(f"Caption {i} en {i + 1} overlappen: laat {i} eindigen vóór {i + 1} begint")
            prev["end"] = cur["start"]  # a hair of overlap (rounding): trim silently
    return out


def cues_to_groups(cues: list[dict], words: list[CaptionWord]) -> list[list[CaptionWord]]:
    """Edited cues -> word groups for ``build_ass``. Each cue becomes one caption shown from its start to its
    end. Its words keep their spoken timing when the cue still has as many words as were spoken in it (e.g. a
    spelling fix), so the karaoke highlight stays in sync; otherwise the cue's time is shared by word length."""
    groups: list[list[CaptionWord]] = []
    for cue in cues:
        tokens = str(cue.get("text") or "").split()
        s, e = float(cue["start"]), float(cue["end"])
        if not tokens or e <= s:
            continue
        spoken = [w for w in words if s - 0.05 <= (w.start + w.end) / 2 <= e + 0.05]
        if len(spoken) == len(tokens):
            group = [CaptionWord(min(max(w.start, s), e), min(max(w.end, s), e), t) for w, t in zip(spoken, tokens, strict=True)]
        else:
            total = sum(len(t) + 1 for t in tokens)
            group, t0 = [], s
            for tok in tokens:
                d = (e - s) * (len(tok) + 1) / total
                group.append(CaptionWord(t0, t0 + d, tok))
                t0 += d
        group[0].start, group[-1].end = s, e
        groups.append(group)
    return groups
