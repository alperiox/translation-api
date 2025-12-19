# Translation Benchmarking Toolkit

A Python toolkit for benchmarking machine translation models with comprehensive metrics and self-improving capabilities via the ACE (Agentic Context Engineering) framework.

## Features

- **Multi-model support** via LiteLLM/OpenRouter - use any LLM as a translator
- **Comprehensive metrics**: BLEU, chrF/chrF++, ROUGE, METEOR, COMET
- **FLORES+ dataset** for English → Turkish translation evaluation
- **ACE Framework** for self-improving translation through iterative refinement
- **Playbook system** with evolving rules and few-shot examples

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd translation-api

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### Requirements

- Python 3.12+
- OpenRouter API key (or other LiteLLM-compatible provider)

## Quick Start

### Basic Benchmarking

```python
from benchmark import Agent, run_benchmark

# Create a translation agent
agent = Agent(
    name="gemini-translator",
    model="openrouter/google/gemini-2.0-flash-001",
    prompt_template="Translate to Turkish:\n\n{source_text}",
    system_prompt="You are a professional English to Turkish translator.",
    temperature=0.1,
)

# Run benchmark on FLORES dataset
results = run_benchmark(agent, limit=100)

print(f"COMET: {results['metrics']['comet']:.4f}")
print(f"BLEU:  {results['metrics']['bleu']:.2f}")
```

### ACE Self-Improvement

The ACE framework enables translation agents to learn from their mistakes:

```python
from benchmark import Agent
from benchmark.ace import run_ace_adaptation, Playbook

agent = Agent(
    name="gemini-translator",
    model="openrouter/google/gemini-2.0-flash-001",
    prompt_template="Translate to Turkish:\n\n{source_text}",
    system_prompt="You are a professional English to Turkish translator.",
    temperature=0.1,
)

# Run ACE adaptation - analyzes bad translations and builds a playbook
playbook, results = run_ace_adaptation(
    agent=agent,
    samples=100,
    absolute_threshold=0.7,  # COMET threshold for "bad" translations
    bottom_percent=0.1,      # Also reflect on bottom 10%
    add_examples=True,       # Include few-shot examples
    api_key="your-api-key",
)

# Save playbook for future use
playbook.save("my_playbook.json")
print(f"Generated {len(playbook.bullets)} rules and {len(playbook.examples)} examples")
```

### Using a Playbook

```python
from benchmark import Agent, run_benchmark
from benchmark.ace import Playbook

# Load existing playbook
playbook = Playbook.load("my_playbook.json")

# Create agent with playbook-enhanced prompt
agent = Agent(
    name="gemini-translator-v2",
    model="openrouter/google/gemini-2.0-flash-001",
    prompt_template=playbook.to_prompt() + "\n\nTranslate to Turkish:\n\n{source_text}",
    system_prompt="You are a professional English to Turkish translator.",
    temperature=0.1,
)

# Run benchmark with improved agent
results = run_benchmark(agent, limit=100)
```

## ACE Framework

ACE (Agentic Context Engineering) treats prompts as "evolving playbooks" that accumulate strategies through a Generator → Reflector → Curator pipeline:

```
┌─────────────┐    ┌───────────┐    ┌──────────┐
│  Generator  │───▶│ Reflector │───▶│ Curator  │
│ (translate) │    │ (analyze) │    │ (update) │
└─────────────┘    └───────────┘    └──────────┘
       ▲                                  │
       │         ┌──────────┐             │
       └─────────│ Playbook │◀────────────┘
                 └──────────┘
```

1. **Generator**: Translates text using the current playbook
2. **Reflector**: Analyzes bad translations (COMET < threshold or bottom N%)
3. **Curator**: Converts insights into structured rules and few-shot examples

### Playbook Structure

A playbook contains:

- **Bullets**: Actionable translation rules categorized into:
  - `translation_rules` - General strategies
  - `common_mistakes` - Errors to avoid
  - `style_guidelines` - Tone and style guidance

- **Examples**: Few-shot learning pairs showing:
  - Source text (English)
  - Incorrect translation (what the model produced)
  - Correct translation (reference)
  - Explanation of the correction

## Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| **COMET** | Neural metric using cross-lingual embeddings | 0-1 (higher = better) |
| **BLEU** | N-gram precision with brevity penalty | 0-100 |
| **chrF/chrF++** | Character n-gram F-score | 0-100 |
| **METEOR** | Alignment-based with synonyms/stemming | 0-1 |
| **ROUGE-1/2/L** | Recall-oriented overlap | 0-1 |

COMET is the primary metric as it best correlates with human judgment for translation quality.

## Project Structure

```
translation-api/
├── benchmark/
│   ├── __init__.py       # Package exports
│   ├── agent.py          # Agent dataclass
│   ├── dataset.py        # FLORES+ dataset loader
│   ├── metrics.py        # BLEU, COMET, METEOR, etc.
│   ├── translator.py     # Translation batch processing
│   ├── runner.py         # Benchmark orchestration
│   └── ace/
│       ├── __init__.py   # ACE exports
│       ├── playbook.py   # Playbook & Bullet dataclasses
│       ├── reflector.py  # Error analysis
│       ├── curator.py    # Playbook updates
│       └── runner.py     # ACE adaptation loop
├── results/              # Benchmark results (JSON)
│   └── ace/              # ACE run outputs + playbooks
├── pyproject.toml
└── README.md
```

## Example Results

From our benchmarking runs:

| Configuration | COMET | BLEU |
|--------------|-------|------|
| Baseline (no playbook) | 0.9083 | 29.98 |
| 10 bullets + 10 examples | **0.9115** | **30.72** |

The ACE framework with few-shot examples improved COMET by +0.35% and BLEU by +2.5%.

## Environment Variables

```bash
export OPENROUTER_API_KEY="your-api-key"
```

## License

MIT
