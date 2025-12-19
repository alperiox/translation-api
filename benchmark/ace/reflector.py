"""Reflector module for analyzing translation errors."""

import json
from dataclasses import dataclass

import litellm


@dataclass
class Reflection:
    """Analysis of a bad translation."""

    source: str
    hypothesis: str
    reference: str
    comet_score: float
    error_identification: str
    root_cause: str
    correct_approach: str
    key_insight: str
    # Fields for few-shot examples
    example_category: str  # e.g., "idioms", "technical", "sentence_structure", "word_choice"
    concise_explanation: str  # Brief explanation suitable for few-shot example


REFLECTION_PROMPT = """You are a translation quality analyst specializing in English to Turkish translation.

Analyze this translation that received a low quality score:

SOURCE (English): {source}

MACHINE TRANSLATION: {hypothesis}

REFERENCE TRANSLATION: {reference}

COMET SCORE: {comet_score:.4f} (scale 0-1, where 1 is perfect)

Analyze why this translation is poor and provide insights in the following JSON format:
{{
    "error_identification": "Describe the specific errors in the machine translation (grammar, word choice, meaning, style, etc.)",
    "root_cause": "Explain WHY these errors likely occurred (ambiguity, idioms, cultural context, etc.)",
    "correct_approach": "Describe how to correctly translate this type of content",
    "key_insight": "One concise, actionable rule/strategy for future translations (max 2 sentences)",
    "example_category": "One of: idioms, technical, sentence_structure, word_choice, cultural, formal_register, or general",
    "concise_explanation": "A brief (1 sentence) explanation of why the reference is better, suitable for a few-shot example"
}}

Respond ONLY with valid JSON, no other text."""


def reflect_on_translation(
    source: str,
    hypothesis: str,
    reference: str,
    comet_score: float,
    model: str = "openrouter/google/gemini-2.0-flash-001",
    api_key: str | None = None,
) -> Reflection:
    """Analyze a bad translation and extract insights.

    Args:
        source: Original English text
        hypothesis: Machine translation (bad)
        reference: Reference translation
        comet_score: COMET score for this translation
        model: LLM model to use for analysis
        api_key: API key for the model

    Returns:
        Reflection with analysis of the translation error
    """
    prompt = REFLECTION_PROMPT.format(
        source=source,
        hypothesis=hypothesis,
        reference=reference,
        comet_score=comet_score,
    )

    kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0}
    if api_key:
        kwargs["api_key"] = api_key

    response = litellm.completion(**kwargs)
    content = response.choices[0].message.content.strip()

    # Parse JSON response
    # Handle potential markdown code blocks
    if content.startswith("```"):
        lines = content.split("\n")
        content = "\n".join(lines[1:-1])

    analysis = json.loads(content)

    return Reflection(
        source=source,
        hypothesis=hypothesis,
        reference=reference,
        comet_score=comet_score,
        error_identification=analysis["error_identification"],
        root_cause=analysis["root_cause"],
        correct_approach=analysis["correct_approach"],
        key_insight=analysis["key_insight"],
        example_category=analysis.get("example_category", "general"),
        concise_explanation=analysis.get("concise_explanation", analysis["key_insight"]),
    )


def reflect_on_batch(
    translations: list[dict],
    model: str = "openrouter/google/gemini-2.0-flash-001",
    api_key: str | None = None,
) -> list[Reflection]:
    """Reflect on a batch of bad translations.

    Args:
        translations: List of dicts with keys: source, hypothesis, reference, comet_score
        model: LLM model to use for analysis
        api_key: API key for the model

    Returns:
        List of Reflections
    """
    reflections = []
    for t in translations:
        reflection = reflect_on_translation(
            source=t["source"],
            hypothesis=t["hypothesis"],
            reference=t["reference"],
            comet_score=t["comet_score"],
            model=model,
            api_key=api_key,
        )
        reflections.append(reflection)
    return reflections
