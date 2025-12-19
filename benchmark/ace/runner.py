"""ACE adaptation runner - orchestrates Generator→Reflector→Curator pipeline."""

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from ..agent import Agent
from ..dataset import load_flores
from ..metrics import (
    calculate_bleu,
    calculate_chrf,
    calculate_comet_per_sample,
    calculate_meteor,
    calculate_rouge,
)
from ..translator import translate_batch
from .curator import curate_reflections
from .playbook import Playbook
from .reflector import Reflection, reflect_on_translation


def identify_bad_translations(
    comet_scores: list[float],
    absolute_threshold: float = 0.7,
    bottom_percent: float = 0.1,
) -> list[int]:
    """Identify indices of bad translations.

    Uses two criteria (union):
    1. Absolute: COMET score below threshold
    2. Relative: Bottom N% by COMET score

    Args:
        comet_scores: Per-sample COMET scores
        absolute_threshold: COMET threshold for "bad" (default 0.7)
        bottom_percent: Percentage of worst translations to include (default 0.1 = 10%)

    Returns:
        List of indices for bad translations
    """
    bad_indices = set()

    # Absolute threshold
    for i, score in enumerate(comet_scores):
        if score < absolute_threshold:
            bad_indices.add(i)

    # Bottom N%
    n_bottom = max(1, int(len(comet_scores) * bottom_percent))
    sorted_indices = sorted(range(len(comet_scores)), key=lambda i: comet_scores[i])
    for i in sorted_indices[:n_bottom]:
        bad_indices.add(i)

    return sorted(bad_indices)


def run_ace_adaptation(
    agent: Agent,
    playbook: Playbook | None = None,
    samples: int = 20,
    absolute_threshold: float = 0.7,
    bottom_percent: float = 0.1,
    rate_limit_delay: float = 0.1,
    output_dir: str | Path = "results/ace",
    use_llm_curation: bool = True,
    add_examples: bool = True,
    api_key: str | None = None,
) -> tuple[Playbook, dict]:
    """Run ACE adaptation loop.

    Pipeline:
    1. Generator: Translate samples with agent (+ playbook if provided)
    2. Evaluate: Calculate per-sample COMET scores
    3. Identify: Find bad translations (below threshold OR bottom %)
    4. Reflector: Analyze each bad translation
    5. Curator: Convert reflections into playbook bullets and examples

    Args:
        agent: Translation agent to use
        playbook: Existing playbook to extend (None = start fresh)
        samples: Number of samples to translate
        absolute_threshold: COMET threshold for "bad" translations
        bottom_percent: Percentage of worst translations to reflect on
        rate_limit_delay: Delay between API calls
        output_dir: Directory to save results
        use_llm_curation: Use LLM for categorizing bullets (False = simple extraction)
        add_examples: Add few-shot examples from bad translations to playbook
        api_key: API key for LLM calls

    Returns:
        Tuple of (updated playbook, results dict)
    """
    print("=" * 60)
    print(f"ACE Adaptation: {agent.name}")
    print("=" * 60)

    if playbook is None:
        playbook = Playbook()
        print("Starting with empty playbook")
    else:
        print(f"Starting with playbook containing {len(playbook.bullets)} bullets and {len(playbook.examples)} examples")

    # Load dataset
    print(f"\nLoading FLORES dataset ({samples} samples)...")
    pairs = load_flores(split="dev", limit=samples)
    sources = [p.source for p in pairs]
    references = [p.reference for p in pairs]

    # Step 1: Generator - Translate
    print(f"\n[1/5] Generating translations...")
    translations = translate_batch(agent, pairs, rate_limit_delay=rate_limit_delay)

    # Step 2: Evaluate - Per-sample COMET
    print(f"\n[2/5] Calculating per-sample COMET scores...")
    comet_scores, system_comet = calculate_comet_per_sample(
        sources=sources,
        hypotheses=translations,
        references=references,
    )

    # Calculate other metrics for reporting
    print("Calculating additional metrics...")
    valid_indices = [i for i, t in enumerate(translations) if t]
    valid_hyps = [translations[i] for i in valid_indices]
    valid_refs = [references[i] for i in valid_indices]
    valid_sources = [sources[i] for i in valid_indices]

    bleu = calculate_bleu(valid_hyps, valid_refs)
    chrf, chrfpp = calculate_chrf(valid_hyps, valid_refs)
    rouge = calculate_rouge(valid_hyps, valid_refs)
    meteor = calculate_meteor(valid_hyps, valid_refs)

    metrics = {
        "bleu": bleu,
        "chrf": chrf,
        "chrfpp": chrfpp,
        "rouge1": rouge["rouge1"],
        "rouge2": rouge["rouge2"],
        "rougeL": rouge["rougeL"],
        "meteor": meteor,
        "comet": system_comet,
    }

    print(f"\nMetrics Summary:")
    print(f"  COMET (system): {system_comet:.4f}")
    print(f"  METEOR:         {meteor:.4f}")
    print(f"  BLEU:           {bleu:.2f}")

    # Step 3: Identify bad translations
    print(f"\n[3/5] Identifying bad translations...")
    bad_indices = identify_bad_translations(
        comet_scores=comet_scores,
        absolute_threshold=absolute_threshold,
        bottom_percent=bottom_percent,
    )
    print(f"Found {len(bad_indices)} translations to reflect on")
    print(f"  - Below {absolute_threshold} threshold: {sum(1 for i in bad_indices if comet_scores[i] < absolute_threshold)}")
    print(f"  - In bottom {int(bottom_percent * 100)}%: {max(1, int(len(comet_scores) * bottom_percent))}")

    # Step 4: Reflector - Analyze bad translations
    print(f"\n[4/5] Reflecting on bad translations...")
    reflections: list[Reflection] = []

    for idx in tqdm(bad_indices, desc="Reflecting"):
        if not translations[idx]:  # Skip failed translations
            continue

        reflection = reflect_on_translation(
            source=sources[idx],
            hypothesis=translations[idx],
            reference=references[idx],
            comet_score=comet_scores[idx],
            model=agent.model,
            api_key=api_key,
        )
        reflections.append(reflection)

    print(f"Generated {len(reflections)} reflections")

    # Step 5: Curator - Update playbook
    print(f"\n[5/5] Curating reflections into playbook...")
    initial_bullets = len(playbook.bullets)
    initial_examples = len(playbook.examples)
    playbook = curate_reflections(
        playbook=playbook,
        reflections=reflections,
        model=agent.model,
        api_key=api_key,
        use_llm=use_llm_curation,
        add_examples=add_examples,
    )
    new_bullets = len(playbook.bullets) - initial_bullets
    new_examples = len(playbook.examples) - initial_examples
    print(f"Added {new_bullets} new bullets and {new_examples} new examples to playbook")

    # Build results
    results = {
        "timestamp": datetime.now().isoformat(),
        "agent": {
            "name": agent.name,
            "model": agent.model,
            "prompt_template": agent.prompt_template,
            "system_prompt": agent.system_prompt,
            "temperature": agent.temperature,
        },
        "config": {
            "samples": samples,
            "absolute_threshold": absolute_threshold,
            "bottom_percent": bottom_percent,
            "use_llm_curation": use_llm_curation,
            "add_examples": add_examples,
        },
        "metrics": metrics,
        "bad_translation_count": len(bad_indices),
        "reflection_count": len(reflections),
        "new_bullets_added": new_bullets,
        "new_examples_added": new_examples,
        "translations": [
            {
                "source": src,
                "reference": ref,
                "hypothesis": hyp,
                "comet_score": score,
                "is_bad": i in bad_indices,
            }
            for i, (src, ref, hyp, score) in enumerate(
                zip(sources, references, translations, comet_scores)
            )
        ],
        "reflections": [
            {
                "source": r.source,
                "hypothesis": r.hypothesis,
                "reference": r.reference,
                "comet_score": r.comet_score,
                "error_identification": r.error_identification,
                "root_cause": r.root_cause,
                "correct_approach": r.correct_approach,
                "key_insight": r.key_insight,
                "example_category": r.example_category,
                "concise_explanation": r.concise_explanation,
            }
            for r in reflections
        ],
        "playbook": {
            "total_bullets": len(playbook.bullets),
            "total_examples": len(playbook.examples),
            "bullets": [asdict(b) for b in playbook.bullets],
            "examples": [asdict(e) for e in playbook.examples],
        },
    }

    # Print summary
    _print_ace_summary(results, metrics)

    # Save results
    output_path = _save_ace_results(results, agent.name, playbook, output_dir)
    print(f"\nResults saved to: {output_path}")

    return playbook, results


def _print_ace_summary(results: dict, metrics: dict) -> None:
    """Print ACE adaptation summary."""
    print()
    print("=" * 60)
    print("ACE ADAPTATION RESULTS")
    print("=" * 60)
    print(f"Agent: {results['agent']['name']}")
    print(f"Samples: {results['config']['samples']}")
    print()
    print("Metrics:")
    print(f"  COMET:     {metrics['comet']:.4f}")
    print(f"  METEOR:    {metrics['meteor']:.4f}")
    print(f"  BLEU:      {metrics['bleu']:.2f}")
    print(f"  chrF:      {metrics['chrf']:.2f}")
    print()
    print("Adaptation:")
    print(f"  Bad translations identified: {results['bad_translation_count']}")
    print(f"  Reflections generated:       {results['reflection_count']}")
    print(f"  New playbook bullets:        {results['new_bullets_added']}")
    print(f"  New playbook examples:       {results['new_examples_added']}")
    print(f"  Total playbook bullets:      {results['playbook']['total_bullets']}")
    print(f"  Total playbook examples:     {results['playbook']['total_examples']}")
    print("=" * 60)


def _save_ace_results(
    results: dict,
    agent_name: str,
    playbook: Playbook,
    output_dir: str | Path,
) -> Path:
    """Save ACE results and playbook to files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save full results
    results_filename = f"{agent_name}_ace_{timestamp}.json"
    results_path = output_dir / results_filename
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Save playbook separately for easy loading
    playbook_filename = f"{agent_name}_playbook_{timestamp}.json"
    playbook_path = output_dir / playbook_filename
    playbook.save(playbook_path)

    print(f"Playbook saved to: {playbook_path}")

    return results_path
