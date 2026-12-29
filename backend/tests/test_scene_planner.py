"""Script -> scene decomposition + automatic footage selection per scene (app.ai.scene_planner)."""

from __future__ import annotations

import httpx
import pytest
import respx

from app.ai.llm import UsageMeter
from app.ai.scene_planner import (
    ScriptScene,
    estimate_speech_seconds,
    heuristic_footage_query,
    plan_scenes_with_footage,
    split_script_into_scenes,
    suggest_footage_queries_llm,
)
from app.services.footage import COMMONS_API_URL, PEXELS_SEARCH_URL, PIXABAY_SEARCH_URL
from app.services.settings_store import set_secret
from tests.fakes import FakeLLM
from tests.test_footage import PEXELS_RESPONSE, PIXABAY_RESPONSE

# --------------------------------------------------------------------------------------------------
# Pure-text scene splitting (no AI, no network - always available)


def test_estimate_speech_seconds_scales_with_word_count():
    short = estimate_speech_seconds("one two three", words_per_minute=150.0)
    long = estimate_speech_seconds(" ".join(["word"] * 30), words_per_minute=150.0)
    assert short < long
    assert long == pytest.approx(30 / 150 * 60, abs=0.01)


def test_short_lines_are_merged_up_to_the_target_length():
    script = "\n".join(["Hi there.", "This is short.", "So is this.", "And this one too."])
    scenes = split_script_into_scenes(script, target_seconds=4.0, min_seconds=1.0)
    assert len(scenes) < 4  # several one-line sentences merged into fewer, fuller scenes
    assert all(s.estimated_seconds <= 4.0 + 1.5 for s in scenes)  # roughly on target, some slack allowed
    assert "".join(s.text for s in scenes).replace(" ", "") == "".join(script.splitlines()).replace(" ", "")


def test_a_very_long_sentence_is_split_on_internal_punctuation_not_merged_further():
    long_sentence = (
        "First we see the harbor at dawn, then the boats leave one by one, then the sun rises over the water, "
        "and finally the whole fleet is gone from view."
    )
    scenes = split_script_into_scenes(long_sentence, target_seconds=3.0, max_seconds=6.0)
    assert len(scenes) > 1  # too long for one shot at a 3s target - split rather than forced into one scene
    assert all(s.estimated_seconds <= 6.0 + 0.1 for s in scenes)


def test_split_script_into_scenes_assigns_sequential_indices():
    scenes = split_script_into_scenes("One.\nTwo.\nThree.", target_seconds=1.0, min_seconds=0.1)
    assert [s.index for s in scenes] == list(range(len(scenes)))


# --------------------------------------------------------------------------------------------------
# Heuristic (no API key) footage query


def test_heuristic_query_drops_stopwords_and_keeps_concrete_words():
    query = heuristic_footage_query("The orca population has declined near the coast this year")
    words = query.split()
    assert "the" not in words and "has" not in words and "this" not in words
    assert "orca" in words or "population" in words or "declined" in words


def test_heuristic_query_handles_dutch_text_too():
    query = heuristic_footage_query("De walvis zwemt elke dag door de haven")
    words = query.split()
    assert "de" not in words and "door" not in words
    assert "walvis" in words or "zwemt" in words or "haven" in words


def test_heuristic_query_never_crashes_on_degenerate_input():
    assert heuristic_footage_query("") != "" or heuristic_footage_query("") == ""  # just must not raise
    assert isinstance(heuristic_footage_query("de en het"), str)


# --------------------------------------------------------------------------------------------------
# LLM-assisted footage query (FakeLLM - same deterministic double the rest of the suite uses)


def test_llm_footage_queries_fill_every_scene_and_record_usage():
    scenes = [ScriptScene(index=0, text="Orcas hunt near the coast.", estimated_seconds=2.0),
              ScriptScene(index=1, text="Walvissen zwemmen in de oceaan.", estimated_seconds=2.0)]
    meter = UsageMeter()
    llm = FakeLLM()
    done = suggest_footage_queries_llm(scenes, llm, meter=meter)
    assert done == 2
    assert all(s.footage_query.startswith("stock footage") for s in scenes)
    assert meter.calls and meter.calls[0]["stage"] == "footage_query"
    assert "footage_queries" in llm.calls


# --------------------------------------------------------------------------------------------------
# Full orchestration: scenes + queries + an actual (mocked-network) footage pick per scene


@respx.mock
def test_plan_scenes_with_footage_assigns_distinct_clips_without_an_llm(db):
    set_secret(db, "pexels_api_key", "good-pexels-key")
    set_secret(db, "pixabay_api_key", "good-pixabay-key")
    respx.get(PEXELS_SEARCH_URL).mock(return_value=httpx.Response(200, json=PEXELS_RESPONSE))
    respx.get(PIXABAY_SEARCH_URL).mock(return_value=httpx.Response(200, json=PIXABAY_RESPONSE))
    respx.get(COMMONS_API_URL).mock(return_value=httpx.Response(200, json={"query": {"search": []}}))

    script = "Orcas hunt near the coast.\nThe boat follows them at a distance.\nThe sun sets over the water."
    scenes = plan_scenes_with_footage(script, db, target_seconds=3.0, per_scene_candidates=4)

    assert len(scenes) == 3
    assert all(s.footage is not None and s.footage_error is None for s in scenes)
    # exactly 3 distinct assets exist across the two mocked sources (Pexels 111 + 222, Pixabay 333) and
    # there are 3 scenes: every one of them should have been used, none repeated.
    picked = {(s.footage.source, s.footage.source_id) for s in scenes}
    assert len(picked) == 3


@respx.mock
def test_plan_scenes_with_footage_records_a_clean_error_when_nothing_is_found(db):
    # no keys configured at all and Commons returns nothing -> every source fails/empties out
    respx.get(COMMONS_API_URL).mock(return_value=httpx.Response(200, json={"query": {"search": []}}))
    scenes = plan_scenes_with_footage("Just one short scene.", db, target_seconds=3.0)
    assert len(scenes) == 1
    assert scenes[0].footage is None
    assert scenes[0].footage_error


def test_plan_scenes_with_footage_handles_an_empty_script(db):
    assert plan_scenes_with_footage("   \n\n  ", db) == []
