from dataclasses import dataclass, field


@dataclass
class Agent:
    """Definition of a translation agent for benchmarking."""

    name: str
    model: str  # litellm model string e.g. "openrouter/google/gemini-2.0-flash-001"
    prompt_template: str  # Template with {source_text} placeholder
    system_prompt: str | None = None
    temperature: float = 0.0
    max_tokens: int = 1024
    extra_params: dict = field(default_factory=dict)

    def format_prompt(self, source_text: str) -> str:
        """Format the prompt template with the source text."""
        return self.prompt_template.format(source_text=source_text)
