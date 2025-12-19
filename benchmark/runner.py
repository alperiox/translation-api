import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .agent import Agent
from .dataset import load_flores
from .metrics import MetricResults, evaluate_all
from .translator import translate_batch


def run_benchmark(
    agent: Agent,
    split: str = "dev",
    limit: int | None = None,
    include_comet: bool = True,
    rate_limit_delay: float = 0.1,
    output_dir: str | Path = "results",
) -> dict:
    """Run a translation benchmark with the given agent.

    Args:
        agent: Agent configuration to benchmark
        split: FLORES dataset split ("dev" or "devtest")
        limit: Maximum number of examples (None for all)
        include_comet: Whether to calculate COMET metric
        rate_limit_delay: Delay between API calls in seconds
        output_dir: Directory to save results

    Returns:
        Dictionary with benchmark results
    """
    print("=" * 60)
    print(f"Translation Benchmark: {agent.name}")
    print("=" * 60)
    print()

    # Load dataset
    pairs = load_flores(split=split, limit=limit)
    sources = [p.source for p in pairs]
    references = [p.reference for p in pairs]

    # Translate
    print()
    translations = translate_batch(agent, pairs, rate_limit_delay=rate_limit_delay)

    # Evaluate
    print()
    print("Evaluating translations...")
    metrics = evaluate_all(
        sources=sources,
        hypotheses=translations,
        references=references,
        include_comet=include_comet,
    )

    # Build results
    successful_count = sum(1 for t in translations if t)
    results = {
        "timestamp": datetime.now().isoformat(),
        "agent": {
            "name": agent.name,
            "model": agent.model,
            "prompt_template": agent.prompt_template,
            "system_prompt": agent.system_prompt,
            "temperature": agent.temperature,
        },
        "dataset": {
            "name": "flores",
            "language_pair": "eng_Latn-tur_Latn",
            "split": split,
            "total_examples": len(pairs),
            "successful_translations": successful_count,
        },
        "metrics": asdict(metrics),
        "translations": [
            {"source": src, "reference": ref, "hypothesis": hyp}
            for src, ref, hyp in zip(sources, references, translations)
        ],
    }

    # Print summary
    _print_summary(results, metrics)

    # Save results
    output_path = _save_results(results, agent.name, output_dir)
    print(f"\nResults saved to: {output_path}")

    return results


def _print_summary(results: dict, metrics: MetricResults) -> None:
    """Print benchmark results summary to console."""
    print()
    print("=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(f"Agent: {results['agent']['name']}")
    print(f"Model: {results['agent']['model']}")
    print(f"Dataset: FLORES {results['dataset']['split']} split")
    print(f"Examples: {results['dataset']['successful_translations']}/{results['dataset']['total_examples']}")
    print()
    print("Metrics:")
    print(f"  BLEU:      {metrics.bleu:.2f}")
    print(f"  chrF:      {metrics.chrf:.2f}")
    print(f"  chrF++:    {metrics.chrfpp:.2f}")
    print(f"  ROUGE-1:   {metrics.rouge1:.4f}")
    print(f"  ROUGE-2:   {metrics.rouge2:.4f}")
    print(f"  ROUGE-L:   {metrics.rougeL:.4f}")
    print(f"  METEOR:    {metrics.meteor:.4f}")
    if metrics.comet is not None:
        print(f"  COMET:     {metrics.comet:.4f}")
    print("=" * 60)


def _save_results(results: dict, agent_name: str, output_dir: str | Path) -> Path:
    """Save results to JSON file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{agent_name}_{timestamp}.json"
    output_path = output_dir / filename

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return output_path
