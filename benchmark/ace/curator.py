"""Curator module for updating playbook with insights from reflections."""

import json

import litellm

from .playbook import Playbook
from .reflector import Reflection


CURATION_PROMPT = """You are a translation expert creating actionable rules for English to Turkish translation.

Given the following reflection on a bad translation, extract a concise, actionable rule for the playbook.

REFLECTION:
- Error Identification: {error_identification}
- Root Cause: {root_cause}
- Correct Approach: {correct_approach}
- Key Insight: {key_insight}

Categorize this insight into one of these sections:
1. "translation_rules" - General translation rules and strategies
2. "common_mistakes" - Specific mistakes to avoid
3. "style_guidelines" - Style and tone guidance

Respond with JSON:
{{
    "section": "translation_rules" | "common_mistakes" | "style_guidelines",
    "bullet": "The concise, actionable rule (max 2 sentences)"
}}

Respond ONLY with valid JSON, no other text."""


def curate_reflection(
    reflection: Reflection,
    model: str = "openrouter/google/gemini-2.0-flash-001",
    api_key: str | None = None,
) -> tuple[str, str]:
    """Convert a reflection into a playbook bullet.

    Args:
        reflection: Reflection to curate
        model: LLM model to use
        api_key: API key for the model

    Returns:
        Tuple of (section, bullet_content)
    """
    prompt = CURATION_PROMPT.format(
        error_identification=reflection.error_identification,
        root_cause=reflection.root_cause,
        correct_approach=reflection.correct_approach,
        key_insight=reflection.key_insight,
    )

    kwargs = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.0}
    if api_key:
        kwargs["api_key"] = api_key

    response = litellm.completion(**kwargs)
    content = response.choices[0].message.content.strip()

    # Handle potential markdown code blocks
    if content.startswith("```"):
        lines = content.split("\n")
        content = "\n".join(lines[1:-1])

    result = json.loads(content)
    return result["section"], result["bullet"]


def curate_reflections_simple(
    playbook: Playbook,
    reflections: list[Reflection],
    add_examples: bool = True,
) -> Playbook:
    """Simple curation: directly add key_insight as bullets and examples.

    This doesn't use an LLM - it just extracts the key_insight
    from each reflection and adds it to the playbook.

    Args:
        playbook: Current playbook to update
        reflections: List of reflections to curate
        add_examples: Whether to also add few-shot examples

    Returns:
        Updated playbook
    """
    for reflection in reflections:
        # Add bullet
        playbook.add_bullet(
            content=reflection.key_insight,
            section="common_mistakes",
        )

        # Add example for few-shot learning
        if add_examples:
            playbook.add_example(
                source=reflection.source,
                bad_translation=reflection.hypothesis,
                good_translation=reflection.reference,
                explanation=reflection.concise_explanation,
                category=reflection.example_category,
            )

    return playbook


def curate_reflections(
    playbook: Playbook,
    reflections: list[Reflection],
    model: str = "openrouter/google/gemini-2.0-flash-001",
    api_key: str | None = None,
    use_llm: bool = True,
    add_examples: bool = True,
) -> Playbook:
    """Curate reflections into playbook bullets and examples.

    Args:
        playbook: Current playbook to update
        reflections: List of reflections to curate
        model: LLM model to use for categorization
        api_key: API key for the model
        use_llm: Whether to use LLM for categorization (False = simple extraction)
        add_examples: Whether to also add few-shot examples from reflections

    Returns:
        Updated playbook with new bullets and examples
    """
    if not use_llm:
        return curate_reflections_simple(playbook, reflections, add_examples=add_examples)

    for reflection in reflections:
        # Add bullet (with LLM categorization)
        section, bullet_content = curate_reflection(
            reflection=reflection,
            model=model,
            api_key=api_key,
        )
        playbook.add_bullet(content=bullet_content, section=section)

        # Add example for few-shot learning (no LLM needed, use reflection data directly)
        if add_examples:
            playbook.add_example(
                source=reflection.source,
                bad_translation=reflection.hypothesis,
                good_translation=reflection.reference,
                explanation=reflection.concise_explanation,
                category=reflection.example_category,
            )

    return playbook
