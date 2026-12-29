"""Unit tests for app.ai.script_writer: topic -> script, LLM-only (see the module docstring for why
there is no heuristic fallback here, unlike footage-query derivation)."""

from __future__ import annotations

import pytest

from app.ai.llm import UsageMeter
from app.ai.script_writer import DEFAULT_TARGET_SECONDS, ScriptGenerationError, generate_script_llm
from tests.fakes import FakeLLM


def test_generate_script_llm_writes_a_multi_line_script_about_the_topic():
    meter = UsageMeter()
    result = generate_script_llm("zelfvertrouwen opbouwen", FakeLLM(), meter=meter)
    lines = [ln for ln in result.script.splitlines() if ln.strip()]
    assert len(lines) >= 3  # one-beat-per-line, enough for scene decomposition to have real work to do
    assert any("zelfvertrouwen" in ln.lower() for ln in lines)
    assert result.topic == "zelfvertrouwen opbouwen"
    assert meter.calls and meter.calls[0]["stage"] == "script"


def test_generate_script_llm_without_an_llm_raises_a_clear_error():
    with pytest.raises(ScriptGenerationError, match="API key|script"):
        generate_script_llm("een onderwerp", None)


def test_generate_script_llm_rejects_an_empty_topic():
    with pytest.raises(ScriptGenerationError):
        generate_script_llm("   ", FakeLLM())


def test_generate_script_llm_clamps_target_seconds_into_a_sane_range():
    # way outside the clamped range should not raise or silently vanish - just get clamped
    result = generate_script_llm("test", FakeLLM(), target_seconds=10_000.0)
    assert result.script
    result2 = generate_script_llm("test", FakeLLM(), target_seconds=-5.0)
    assert result2.script


def test_default_target_seconds_is_a_short_form_length():
    assert 10.0 <= DEFAULT_TARGET_SECONDS <= 90.0
