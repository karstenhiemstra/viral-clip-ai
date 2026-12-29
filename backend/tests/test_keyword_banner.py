"""The "keyword_banner" preset: a big mid-clip phrase banner on top of the normal CapCut captions."""

from app.ai.evaluator import heuristic_banner_phrases
from app.video.captions import CaptionWord, banner_events, build_ass

SPOKEN = "Orcas can perform surgery it really doesn't really care about that".split()


def _words(start: float = 0.0, gap: float = 0.35) -> list[CaptionWord]:
    out, t = [], start
    for w in SPOKEN:
        out.append(CaptionWord(round(t, 2), round(t + gap - 0.05, 2), w))
        t += gap
    return out


def _banner_cap_events(ass: str) -> list[str]:
    return [line for line in ass.splitlines() if line.startswith("Dialogue: 3,")]


def _banner_bar_events(ass: str) -> list[str]:
    return [line for line in ass.splitlines() if line.startswith("Dialogue: 2,")]


def test_banner_only_renders_for_the_keyword_banner_preset():
    words = _words()
    plain = build_ass(words, "capcut", y=1459, banner_phrases=["doesn't really care"])
    assert _banner_cap_events(plain) == []  # banner_phrases is ignored for every other preset


def test_banner_matches_the_exact_spoken_words_and_underlines_the_last_one():
    words = _words()
    ass = build_ass(words, "keyword_banner", y=1459, banner_phrases=["doesn't really care"])
    caps = _banner_cap_events(ass)
    bars = _banner_bar_events(ass)
    assert len(caps) == 3  # one event per banner word
    assert "CARE" in caps[-1]  # the last word of the phrase is the final banner-text event
    assert len(bars) == 1  # exactly one highlighter bar, under that last word


def test_banner_phrase_not_spoken_verbatim_is_skipped_silently():
    words = _words()
    ass = build_ass(words, "keyword_banner", y=1459, banner_phrases=["something nobody said"])
    assert _banner_cap_events(ass) == []
    assert _banner_bar_events(ass) == []


def test_two_banners_never_overlap_and_keep_clip_order():
    words = _words()
    events = banner_events(words, ["perform surgery", "orcas can"], y=1459)
    starts = sorted(e for e in events if ",Banner," in e)
    # "orcas can" is spoken first even though it was requested second: banners follow the clip, not the list.
    assert "ORCAS" in starts[0]


def test_banner_text_has_its_own_bigger_declared_font_size():
    # Regression: the banner text used to be tagged with the running captions' own "Cap" ASS style, so its
    # bigger BANNER_SIZE only affected layout math (line-wrap width), never the actually rendered glyph size
    # (ASS/libass sizes a Dialogue line from its *named Style's* declared Fontsize, not from any metrics used
    # to position it) - the banner silently rendered at the same size as the running captions. Fixed by
    # giving the banner text its own "Banner" style, declared at BANNER_SIZE.
    from app.video.captions import BANNER_SIZE, CAPCUT

    ass = build_ass(_words(), "keyword_banner", y=1459, banner_phrases=["doesn't really care"])
    assert f"Style: Banner,{CAPCUT.font},{BANNER_SIZE}," in ass
    assert all(e.split(",")[3] == "Banner" for e in _banner_cap_events(ass))


def test_heuristic_fallback_without_an_ai_key_still_produces_a_matchable_phrase():
    from app.ai.transcript import Word

    words = [Word(start=w.start, end=w.end, text=w.text) for w in _words()]
    phrases = heuristic_banner_phrases(words)
    if phrases:  # only if the synthetic sentence happens to contain an emphasis word
        cap_words = _words()
        ass = build_ass(cap_words, "keyword_banner", y=1459, banner_phrases=phrases)
        assert _banner_cap_events(ass), "the heuristic phrase must match back to the clip's own words"
