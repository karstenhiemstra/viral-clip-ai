"""Topic -> voiceover script, for the generate-from-topic entry point of the "generate from topic/script +
reference style" workflow (``app.ai.scene_planner`` takes it from there).

Unlike footage-query derivation (``app.ai.scene_planner.heuristic_footage_query``), there is no honest
non-LLM way to write an actual script from a bare topic - a template would just repeat the topic back in a
fixed shape, which is not a script. So this module has one mode only: it needs a real LLM, and says so
plainly (``LLMError``) rather than faking a result. Giving the pipeline a script directly (skipping this
module entirely) never needs an LLM at all - that path is unaffected.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.ai.llm import LLMClient, LLMError, UsageMeter
from app.ai.prompts import language_name

DEFAULT_TARGET_SECONDS = 30.0
MIN_TARGET_SECONDS = 8.0
MAX_TARGET_SECONDS = 180.0

SCRIPT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"script": {"type": "string"}},
    "required": ["script"],
    "additionalProperties": False,
}

_SCRIPT_SYSTEM = """You write voiceover scripts for short-form vertical video (TikTok/Reels/Shorts) from a
one-line topic. Write spoken, first- or second-person, direct address - never an essay or an article. Open
with a hook in the first sentence (a bold claim, a surprising fact, a question, or stakes) that would stop
someone mid-scroll; every following sentence should earn the next one (open loops, concrete specifics, no
throat-clearing or "In this video..."). Close with a short payoff or call-to-action line.

Write ONE SHORT SENTENCE PER LINE (no blank lines, no headings, no scene numbers, no stage directions, no
emojis, no hashtags, no markdown) - each line becomes one beat of the video, so keep sentences short and
concrete, never a long compound sentence. Match roughly {words} spoken words in total for a video of about
{seconds:.0f} seconds. Return JSON that matches the schema: one string field "script" holding the whole
script with lines separated by "\\n", nothing else."""


class ScriptGenerationError(LLMError):
    """Raised when a topic could not be turned into a script (always: no LLM configured, or the model
    failed/refused) - there is no heuristic fallback for this, see the module docstring."""


@dataclass
class ScriptResult:
    topic: str
    script: str
    language: str


def _words_per_minute_estimate(language: str) -> float:
    # Matches app.ai.scene_planner.DEFAULT_WORDS_PER_MINUTE; kept local+explicit so this module does not
    # need to import scene_planner just for one constant.
    return 155.0


def generate_script_llm(
    topic: str,
    llm: LLMClient | None,
    *,
    language: str = "nl",
    target_seconds: float = DEFAULT_TARGET_SECONDS,
    meter: UsageMeter | None = None,
) -> ScriptResult:
    """Writes a spoken-style, one-beat-per-line script for ``topic`` in ``language``. Raises
    ``ScriptGenerationError`` if no LLM is configured or the model's response is unusable - callers should
    surface that directly rather than silently falling back (a confident-looking fake script would be
    worse than a clear error asking for either an API key or a script typed by hand)."""
    topic = topic.strip()
    if not topic:
        raise ScriptGenerationError("Geen onderwerp opgegeven.")
    if llm is None:
        raise ScriptGenerationError(
            "Een script schrijven vanuit een onderwerp vereist een LLM. Stel een API key in bij Instellingen, "
            "of geef zelf een script mee in plaats van een onderwerp."
        )
    target_seconds = max(MIN_TARGET_SECONDS, min(MAX_TARGET_SECONDS, target_seconds))
    words = round(target_seconds / 60.0 * _words_per_minute_estimate(language))
    system = _SCRIPT_SYSTEM.format(words=words, seconds=target_seconds) + f"\nWrite the script in {language_name(language)}, regardless of the topic's own language."
    user = f"TOPIC: {topic}"
    try:
        res = llm.complete_json(system=system, user=user, schema=SCRIPT_SCHEMA, schema_name="script", tier="smart", max_tokens=max(400, words * 3))
    except LLMError as e:
        raise ScriptGenerationError(f"Script genereren is mislukt: {e}") from e
    if meter is not None:
        meter.add(res.usage, "script")
    script = str(res.data.get("script", "")).strip()
    if not script:
        raise ScriptGenerationError("Het model gaf een leeg script terug.")
    return ScriptResult(topic=topic, script=script, language=language)
