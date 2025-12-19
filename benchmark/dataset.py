from dataclasses import dataclass

from datasets import load_dataset


@dataclass
class TranslationPair:
    """A single source-reference translation pair."""

    source: str
    reference: str


def load_flores(
    split: str = "dev",
    limit: int | None = None,
    source_lang: str = "eng_Latn",
    target_lang: str = "tur_Latn",
) -> list[TranslationPair]:
    """Load FLORES+ dataset from HuggingFace.

    Args:
        split: Dataset split to load ("dev" or "devtest")
        limit: Maximum number of examples to load (None for all)
        source_lang: Source language code (e.g., "eng_Latn")
        target_lang: Target language code (e.g., "tur_Latn")

    Returns:
        List of TranslationPair objects
    """
    print(f"Loading FLORES+ {source_lang}->{target_lang} dataset ({split} split)...")

    # Load source and target language datasets
    source_ds = load_dataset("openlanguagedata/flores_plus", source_lang, split=split)
    target_ds = load_dataset("openlanguagedata/flores_plus", target_lang, split=split)

    # Create lookup by ID for target language
    target_by_id = {ex["id"]: ex["text"] for ex in target_ds}

    pairs = []
    for i, example in enumerate(source_ds):
        if limit is not None and i >= limit:
            break

        source_text = example["text"]
        target_text = target_by_id.get(example["id"])

        if target_text:
            pairs.append(
                TranslationPair(
                    source=source_text,
                    reference=target_text,
                )
            )

    print(f"Loaded {len(pairs)} translation pairs")
    return pairs
