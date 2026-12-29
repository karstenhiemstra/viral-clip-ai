"""Script -> scene decomposition and automatic footage selection per scene.

Part of the "generate from topic/script + reference style" workflow: splits a written script into scenes
sized to a target shot length - ideally the one measured from a reference video's own pacing
(``app.video.style_analysis``'s ``shot_seconds``), so a generated video's cutting rhythm matches the
reference's - gives each scene a stock-footage search query, and picks a specific, not-yet-used clip per
scene via ``app.services.footage`` (the same provenance-tracked, licensed sources as the rest of the app).

Two query-derivation modes, mirroring ``app.ai.evaluator``'s LLM/heuristic split so the rest of the
pipeline never has to care which one ran:
* LLM mode (``suggest_footage_queries_llm``): one batched, schema-constrained call that asks for a short
  ENGLISH stock-footage search phrase per scene - the visual subject to film, not the sentence itself,
  translated if the script is not in English (Pexels/Pixabay/Commons are English-indexed).
* Heuristic mode (``heuristic_footage_query``, always available, no API key needed): keeps the longest,
  least-generic words in the scene text. It cannot translate, so a non-English script gets a same-language
  query in this mode - a real limitation worth knowing, not hidden behind a confident-looking result.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.ai.llm import LLMClient, LLMError, LLMFatalError, UsageMeter
from app.services import footage

log = logging.getLogger(__name__)

DEFAULT_WORDS_PER_MINUTE = 155.0
DEFAULT_MIN_SECONDS = 1.2
DEFAULT_MAX_SECONDS = 8.0


@dataclass
class ScriptScene:
    index: int
    text: str
    estimated_seconds: float
    footage_query: str = ""
    footage: footage.FootageClip | None = None
    footage_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "text": self.text,
            "estimated_seconds": self.estimated_seconds,
            "footage_query": self.footage_query,
            "footage": {**asdict(self.footage), "orientation": self.footage.orientation} if self.footage else None,
            "footage_error": self.footage_error,
        }


# --------------------------------------------------------------------------------------------------
# Script -> scenes (pure text, no AI needed)

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CLAUSE_END = re.compile(r"(?<=[,;:])\s+")
_WORD_RE = re.compile(r"\S+")


def estimate_speech_seconds(text: str, words_per_minute: float = DEFAULT_WORDS_PER_MINUTE) -> float:
    """Rough spoken-duration estimate from word count alone (no TTS/audio yet at script stage)."""
    n = len(_WORD_RE.findall(text))
    return max(0.1, n / max(1.0, words_per_minute) * 60.0)


def _split_sentences(script: str) -> list[str]:
    """Each non-empty line is a hard boundary (short-form scripts are usually written one beat per
    line already); a long line is further split on sentence punctuation."""
    units: list[str] = []
    for line in script.splitlines():
        line = line.strip()
        if not line:
            continue
        for part in _SENTENCE_END.split(line):
            part = part.strip()
            if part:
                units.append(part)
    return units


def _split_long_sentence(sentence: str, max_seconds: float, words_per_minute: float) -> list[str]:
    """A single sentence that alone would overshoot ``max_seconds`` gets split on internal commas/
    semicolons/colons instead of being forced into one over-long shot."""
    parts = [p.strip() for p in _CLAUSE_END.split(sentence) if p.strip()]
    if len(parts) <= 1:
        return [sentence]
    out: list[str] = []
    buf = ""
    for part in parts:
        candidate = f"{buf} {part}".strip() if buf else part
        if buf and estimate_speech_seconds(candidate, words_per_minute) > max_seconds:
            out.append(buf)
            buf = part
        else:
            buf = candidate
    if buf:
        out.append(buf)
    return out or [sentence]


def split_script_into_scenes(
    script: str,
    *,
    target_seconds: float = 3.0,
    min_seconds: float = DEFAULT_MIN_SECONDS,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    words_per_minute: float = DEFAULT_WORDS_PER_MINUTE,
) -> list[ScriptScene]:
    """Greedily groups sentences into scenes aimed at ``target_seconds`` each: short sentences are
    merged up to the target, a sentence that alone would overshoot ``max_seconds`` is split on internal
    punctuation and/or kept as its own scene rather than merged further."""
    target_seconds = max(min_seconds, min(max_seconds, target_seconds))
    sentences = _split_sentences(script)
    scenes: list[ScriptScene] = []
    buf_text: list[str] = []
    buf_seconds = 0.0

    def flush() -> None:
        nonlocal buf_text, buf_seconds
        if buf_text:
            scenes.append(ScriptScene(index=len(scenes), text=" ".join(buf_text), estimated_seconds=round(buf_seconds, 2)))
        buf_text, buf_seconds = [], 0.0

    for sentence in sentences:
        dur = estimate_speech_seconds(sentence, words_per_minute)
        if dur > max_seconds and not buf_text:
            for sub in _split_long_sentence(sentence, max_seconds, words_per_minute):
                buf_text, buf_seconds = [sub], estimate_speech_seconds(sub, words_per_minute)
                flush()
            continue
        if buf_text and buf_seconds + dur > target_seconds and buf_seconds >= min_seconds:
            flush()
        buf_text.append(sentence)
        buf_seconds += dur
    flush()
    return scenes


# --------------------------------------------------------------------------------------------------
# Footage query: heuristic (always available) + LLM (better, optional)

# Small, practical stopword lists (English + Dutch, since this app's scripts are often Dutch) - just
# enough to push generic connective words out of a keyword-style search query, not a linguistic parser.
_STOPWORDS_EN = {
    "a", "an", "the", "and", "or", "but", "if", "so", "because", "as", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after", "to", "from", "in",
    "on", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those", "it",
    "its", "you", "your", "we", "our", "they", "their", "he", "she", "his", "her", "i", "my", "me",
    "not", "no", "yes", "do", "does", "did", "can", "could", "will", "would", "should", "have", "has",
    "had", "just", "very", "really", "more", "most", "than", "then", "there", "here", "what", "which",
    "who", "when", "where", "why", "how", "all", "every", "some", "one", "two", "like", "also", "even",
}
_STOPWORDS_NL = {
    "de", "het", "een", "en", "of", "maar", "als", "dus", "omdat", "van", "bij", "voor", "met",
    "over", "tussen", "naar", "door", "tijdens", "na", "tot", "uit", "in", "op", "is", "zijn",
    "was", "waren", "wordt", "worden", "dit", "dat", "deze", "die", "je", "jij", "jouw", "we",
    "wij", "ons", "onze", "ze", "zij", "hun", "hij", "ik", "mijn", "me", "niet", "geen", "ja",
    "doe", "doet", "deed", "kan", "kun", "kunnen", "zal", "zou", "zouden", "moet", "moeten", "heeft",
    "had", "gewoon", "heel", "echt", "meer", "meeste", "dan", "toen", "daar", "hier", "wat", "welke",
    "wie", "wanneer", "waar", "waarom", "hoe", "alle", "elke", "sommige", "twee", "zoals", "ook",
}
_PUNCT_RE = re.compile(r"[^\w\s-]", re.UNICODE)


def heuristic_footage_query(text: str, *, max_words: int = 6) -> str:
    """No-API-key fallback: keeps the longest, least-generic words, in their original order. Cannot
    translate, so a non-English scene keeps its own language here - see the module docstring."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    words = [w for w in cleaned.split() if w]
    kept = [w for w in words if w not in _STOPWORDS_EN and w not in _STOPWORDS_NL and len(w) > 2]
    if not kept:
        kept = [w for w in words if len(w) > 2] or words
    top = set(sorted(set(kept), key=len, reverse=True)[:max_words])
    seen: set[str] = set()
    ordered: list[str] = []
    for w in kept:
        if w in top and w not in seen:
            seen.add(w)
            ordered.append(w)
    return " ".join(ordered[:max_words]) or text.strip()[:60]


_FOOTAGE_QUERY_SYSTEM = """You write short, literal stock-footage search queries for a video editor. For
each numbered scene from a voiceover script, output a 3-6 word ENGLISH search query describing a concrete,
filmable subject that illustrates the scene - regardless of what language the scene text is written in
(stock-footage libraries are indexed in English). Describe what the camera should see (a visual noun
phrase, e.g. "ocean waves crashing rocks", "person typing laptop office", "orca whale swimming"), never an
abstract idea, a statistic, or a direct quote. Do not mention a brand, app or channel name if one appears
in the scene. Return JSON that matches the schema, one query per scene id, nothing else."""


def _footage_query_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "queries": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "query": {"type": "string"}},
                    "required": ["id", "query"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["queries"],
        "additionalProperties": False,
    }


FOOTAGE_QUERY_SCHEMA = _footage_query_schema()


def _footage_query_user_prompt(scenes: list[ScriptScene]) -> str:
    return "SCENES:\n" + "\n".join(f"[{s.index}] {s.text}" for s in scenes)


def suggest_footage_queries_llm(
    scenes: list[ScriptScene], llm: LLMClient, *, meter: UsageMeter | None = None, batch_size: int = 20
) -> int:
    """Fills ``scene.footage_query`` via the LLM, batched. Returns how many scenes got a query this way;
    the caller should still run ``heuristic_footage_query`` over any scene left empty (a batch can fail
    independently of the others)."""
    done = 0
    batches = [scenes[i : i + batch_size] for i in range(0, len(scenes), batch_size)]
    for bi, batch in enumerate(batches):
        try:
            res = llm.complete_json(
                system=_FOOTAGE_QUERY_SYSTEM, user=_footage_query_user_prompt(batch),
                schema=FOOTAGE_QUERY_SCHEMA, schema_name="footage_queries", tier="fast",
                max_tokens=80 * len(batch) + 200,
            )
        except LLMFatalError:
            raise
        except LLMError as e:
            log.warning("Footage-query batch %s failed: %s", bi, e)
            continue
        if meter is not None:
            meter.add(res.usage, "footage_query")
        by_id = {int(q.get("id", -1)): str(q.get("query", "")).strip() for q in res.data.get("queries", []) or []}
        for s in batch:
            q = by_id.get(s.index)
            if q:
                s.footage_query = q[:120]
                done += 1
    return done


# --------------------------------------------------------------------------------------------------
# Orchestration: scenes + queries + an actual, licensed, not-yet-used clip per scene


def plan_scenes_with_footage(
    script: str,
    db: Session,
    *,
    llm: LLMClient | None = None,
    meter: UsageMeter | None = None,
    target_seconds: float = 3.0,
    orientation: str = "portrait",
    sources: tuple[str, ...] | None = None,
    per_scene_candidates: int = 4,
) -> list[ScriptScene]:
    """Full scene plan: split the script, give every scene a footage query (LLM where available, the
    heuristic elsewhere), then search and assign a specific clip per scene - never the same clip twice in
    one plan while a different one is still available, via ``footage.pick_least_used``."""
    scenes = split_script_into_scenes(script, target_seconds=target_seconds)
    if not scenes:
        return scenes

    if llm is not None:
        try:
            suggest_footage_queries_llm(scenes, llm, meter=meter)
        except LLMFatalError as e:
            log.warning("Footage-query LLM pass unavailable, falling back to heuristic queries for every scene: %s", e)
    for s in scenes:
        if not s.footage_query:
            s.footage_query = heuristic_footage_query(s.text)

    already_picked: set[tuple[str, str]] = set()
    for s in scenes:
        result = footage.search_all(
            s.footage_query, db, per_source=per_scene_candidates, sources=sources, orientation=orientation
        )
        if not result["clips"]:
            s.footage_error = "; ".join(f"{k}: {v}" for k, v in result["errors"].items()) or "Geen footage gevonden voor deze scène."
            continue
        pick = footage.pick_least_used(result["clips"], db, already_picked=already_picked)
        s.footage = pick
        already_picked.add((pick.source, pick.source_id))
        footage.mark_used(db, pick)
    return scenes
