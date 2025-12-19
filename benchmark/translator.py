import time

import litellm
from tqdm import tqdm

from .agent import Agent
from .dataset import TranslationPair


def translate_text(
    agent: Agent,
    text: str,
    max_retries: int = 3,
) -> str:
    """Translate a single text using the agent's configuration.

    Args:
        agent: Agent configuration to use
        text: Source text to translate
        max_retries: Number of retry attempts on failure

    Returns:
        Translated text or empty string on failure
    """
    messages = []

    if agent.system_prompt:
        messages.append({"role": "system", "content": agent.system_prompt})

    messages.append({"role": "user", "content": agent.format_prompt(text)})

    for attempt in range(max_retries):
        try:
            response = litellm.completion(
                model=agent.model,
                messages=messages,
                temperature=agent.temperature,
                max_tokens=agent.max_tokens,
                **agent.extra_params,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt == max_retries - 1:
                print(f"Failed to translate after {max_retries} attempts: {e}")
                return ""
            wait_time = 2**attempt
            print(f"Retry {attempt + 1}/{max_retries} after {wait_time}s: {e}")
            time.sleep(wait_time)

    return ""


def translate_batch(
    agent: Agent,
    pairs: list[TranslationPair],
    rate_limit_delay: float = 0.1,
) -> list[str]:
    """Translate a batch of texts using the agent.

    Args:
        agent: Agent configuration to use
        pairs: List of translation pairs (only source is used)
        rate_limit_delay: Delay between requests in seconds

    Returns:
        List of translated texts
    """
    translations = []

    for pair in tqdm(pairs, desc=f"Translating with {agent.name}"):
        translation = translate_text(agent, pair.source)
        translations.append(translation)

        if rate_limit_delay > 0:
            time.sleep(rate_limit_delay)

    return translations
