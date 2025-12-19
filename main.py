"""Example usage of the translation benchmarking toolkit."""

from benchmark import Agent, run_benchmark


def main():
    # Define an agent using OpenRouter with Gemini
    agent = Agent(
        name="gemini-2-flash-translator",
        model="openrouter/google/gemini-2.0-flash-001",
        prompt_template="Translate the following English text to Turkish. Only provide the translation, no explanations:\n\n{source_text}",
        temperature=0.0,
    )

    # Run benchmark on FLORES dev split
    # Set OPENROUTER_API_KEY environment variable before running
    results = run_benchmark(
        agent=agent,
        split="dev",
        limit=10,  # Use small limit for testing; remove for full benchmark
        include_comet=True,
        rate_limit_delay=0.5,
    )

    print(f"\nBenchmark complete! BLEU: {results['metrics']['bleu']:.2f}")


if __name__ == "__main__":
    main()
