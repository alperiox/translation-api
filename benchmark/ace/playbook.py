"""Playbook and Bullet dataclasses for ACE framework."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Bullet:
    """A single strategy/rule in the playbook."""

    id: str
    content: str
    section: str  # "translation_rules", "common_mistakes", "style_guidelines"
    helpful_count: int = 0
    harmful_count: int = 0


@dataclass
class Example:
    """A few-shot example showing correct translation approach."""

    id: str
    source: str  # Original English text
    bad_translation: str  # What the model produced (incorrect)
    good_translation: str  # Reference or corrected translation
    explanation: str  # Why the correction is better
    category: str = "general"  # Category of the example (e.g., "idioms", "technical", "style")


@dataclass
class Playbook:
    """Collection of translation strategies that evolves over time."""

    bullets: list[Bullet] = field(default_factory=list)
    examples: list[Example] = field(default_factory=list)
    _next_id: int = field(default=1, repr=False)
    _next_example_id: int = field(default=1, repr=False)

    def add_bullet(self, content: str, section: str) -> Bullet:
        """Add a new bullet to the playbook."""
        bullet = Bullet(
            id=f"rule-{self._next_id:05d}",
            content=content,
            section=section,
        )
        self.bullets.append(bullet)
        self._next_id += 1
        return bullet

    def get_bullets_by_section(self, section: str) -> list[Bullet]:
        """Get all bullets in a specific section."""
        return [b for b in self.bullets if b.section == section]

    def mark_helpful(self, bullet_id: str) -> None:
        """Increment helpful count for a bullet."""
        for b in self.bullets:
            if b.id == bullet_id:
                b.helpful_count += 1
                return

    def mark_harmful(self, bullet_id: str) -> None:
        """Increment harmful count for a bullet."""
        for b in self.bullets:
            if b.id == bullet_id:
                b.harmful_count += 1
                return

    def add_example(
        self,
        source: str,
        bad_translation: str,
        good_translation: str,
        explanation: str,
        category: str = "general",
    ) -> Example:
        """Add a new few-shot example to the playbook."""
        example = Example(
            id=f"ex-{self._next_example_id:05d}",
            source=source,
            bad_translation=bad_translation,
            good_translation=good_translation,
            explanation=explanation,
            category=category,
        )
        self.examples.append(example)
        self._next_example_id += 1
        return example

    def get_examples_by_category(self, category: str) -> list[Example]:
        """Get all examples in a specific category."""
        return [e for e in self.examples if e.category == category]

    def to_prompt(self, max_examples: int = 3) -> str:
        """Convert playbook to a prompt string for the LLM.

        Args:
            max_examples: Maximum number of examples to include (to avoid prompt bloat)
        """
        if not self.bullets and not self.examples:
            return ""

        lines = ["=== TRANSLATION PLAYBOOK ===", ""]

        # Add rules section
        if self.bullets:
            sections = {}
            for bullet in self.bullets:
                if bullet.section not in sections:
                    sections[bullet.section] = []
                sections[bullet.section].append(bullet)

            section_titles = {
                "translation_rules": "TRANSLATION RULES",
                "common_mistakes": "COMMON MISTAKES TO AVOID",
                "style_guidelines": "STYLE GUIDELINES",
            }

            for section_key, title in section_titles.items():
                bullets = sections.get(section_key, [])
                if bullets:
                    lines.append(f"## {title}")
                    for b in bullets:
                        score = f"[+{b.helpful_count}/-{b.harmful_count}]"
                        lines.append(f"- {score} {b.content}")
                    lines.append("")

        # Add examples section (few-shot)
        if self.examples:
            lines.append("## TRANSLATION EXAMPLES")
            lines.append("Learn from these corrected translations:")
            lines.append("")

            # Take most recent examples up to max_examples
            examples_to_show = self.examples[-max_examples:]

            for ex in examples_to_show:
                lines.append(f"### Example ({ex.category})")
                lines.append(f"**English:** {ex.source}")
                lines.append(f"**Incorrect:** {ex.bad_translation}")
                lines.append(f"**Correct:** {ex.good_translation}")
                lines.append(f"**Why:** {ex.explanation}")
                lines.append("")

        lines.append("=== END PLAYBOOK ===")
        return "\n".join(lines)

    def save(self, path: str | Path) -> None:
        """Save playbook to JSON file."""
        path = Path(path)
        data = {
            "bullets": [asdict(b) for b in self.bullets],
            "examples": [asdict(e) for e in self.examples],
            "_next_id": self._next_id,
            "_next_example_id": self._next_example_id,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "Playbook":
        """Load playbook from JSON file."""
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        playbook = cls()
        playbook._next_id = data.get("_next_id", 1)
        playbook._next_example_id = data.get("_next_example_id", 1)
        playbook.bullets = [Bullet(**b) for b in data.get("bullets", [])]
        playbook.examples = [Example(**e) for e in data.get("examples", [])]
        return playbook

    def __len__(self) -> int:
        return len(self.bullets) + len(self.examples)
