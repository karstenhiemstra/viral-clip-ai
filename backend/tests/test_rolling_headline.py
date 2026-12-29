"""The "rolling_headline" preset: the clip's only captions - a short phrase of the current speech, rolling
over as it is said, with a completely static tag line underneath. See captions.py's module docstring."""

from app.video.captions import (
    HEADLINE_ACCENTS,
    TAGLINE_COLOR,
    CaptionWord,
    build_ass,
    rolling_headline_events,
)

SPOKEN = "Orcas can perform surgery it really doesn't really care about that".split()


def _words(start: float = 0.0, gap: float = 0.35) -> list[CaptionWord]:
    out, t = [], start
    for w in SPOKEN:
        out.append(CaptionWord(round(t, 2), round(t + gap - 0.05, 2), w))
        t += gap
    return out


def _headline_events(ass: str) -> list[str]:
    return [line for line in ass.splitlines() if line.startswith("Dialogue: 1,") and ",Headline," in line]


def _tag_events(ass: str) -> list[str]:
    return [line for line in ass.splitlines() if ",Tag," in line]


def _cap_box_events(ass: str) -> list[str]:
    return [line for line in ass.splitlines() if line.startswith("Dialogue: 0,") or (line.startswith("Dialogue: 1,") and ",Cap," in line)]


def test_rolling_headline_has_no_capcut_word_boxes_at_all():
    # This preset replaces the running captions, it is not an overlay on top of them (unlike keyword_banner).
    ass = build_ass(_words(), "rolling_headline", y=1459, emphasis=["surgery"])
    assert _cap_box_events(ass) == []


def test_other_presets_never_get_headline_or_tag_events():
    ass = build_ass(_words(), "capcut", y=1459, emphasis=["surgery"], headline_tagline="FAINT SIGNALS")
    assert _headline_events(ass) == []
    assert _tag_events(ass) == []


def test_headline_rolls_over_in_short_phrases_covering_the_whole_clip():
    words = _words()
    ass = build_ass(words, "rolling_headline", y=1459, duration=words[-1].end + 0.5)
    events = _headline_events(ass)
    assert len(events) >= 4  # 11 words, max 3 per phrase -> at least 4 phrases
    # first and last spoken words are each on screen somewhere
    assert any("ORCAS" in e for e in events)
    assert any("THAT" in e for e in events)


def test_headline_phrases_never_overlap_in_time():
    words = _words()
    ass = build_ass(words, "rolling_headline", y=1459, duration=words[-1].end + 0.5)
    times = []
    for e in _headline_events(ass):
        _, start, end = e.split(",", 3)[0:3]
        times.append((start, end))
    # group consecutive identical (start,end) pairs (several words share one phrase's timing)
    spans = sorted(set(times))
    for (_s1, e1), (s2, _e2) in zip(spans, spans[1:], strict=False):
        assert e1 <= s2 or e1 == s2  # never starts before the previous phrase has ended


def test_emphasis_word_gets_a_cycling_accent_colour_only_when_it_was_actually_flagged():
    words = _words()
    # "surgery" and "care" are both flagged as emphasis in this clip's text.
    events = rolling_headline_events(words, ["surgery", "care"], None, 1459, words[-1].end)
    coloured = [e for e in events if "\\1c" in e]
    assert len(coloured) == 2
    assert "SURGERY" in coloured[0]
    assert "CARE" in coloured[1]
    # the two colours used must be different (cycles through HEADLINE_ACCENTS) and from the real palette
    colours_used = {e.split("\\1c")[1].split("}")[0] for e in coloured}
    assert len(colours_used) == 2


def test_emphasis_word_not_present_in_the_clip_is_never_force_coloured():
    words = _words()
    events = rolling_headline_events(words, ["banana"], None, 1459, words[-1].end)
    assert all("\\1c" not in e for e in events)


def test_no_tagline_configured_means_no_tag_events_at_all():
    words = _words()
    events = rolling_headline_events(words, [], None, 1459, words[-1].end)
    assert [e for e in events if ",Tag," in e] == []
    events = rolling_headline_events(words, [], "", 1459, words[-1].end)
    assert [e for e in events if ",Tag," in e] == []


def test_tagline_is_completely_static_and_its_last_word_is_always_the_accent_colour():
    words = _words()
    duration = words[-1].end + 1.2
    ass = build_ass(words, "rolling_headline", y=1459, duration=duration, headline_tagline="Faint Signals")
    tag = _tag_events(ass)
    assert len(tag) == 2  # "FAINT" + "SIGNALS"
    # spans the whole clip, not just one phrase
    for e in tag:
        start, end = e.split(",")[1:3]
        assert start == "0:00:00.00"
    assert "SIGNALS" in tag[-1] and f"\\1c{__import__('app.video.captions', fromlist=['_ass_fill'])._ass_fill(TAGLINE_COLOR)}" in tag[-1]
    assert "\\1c" not in tag[0]  # "FAINT" itself stays plain white


def test_headline_accent_palette_matches_the_reference_style():
    # yellow / orange / purple / blue / red, after the real frames pulled from the reference clip.
    assert len(HEADLINE_ACCENTS) == 5
    assert TAGLINE_COLOR in HEADLINE_ACCENTS
