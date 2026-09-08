from functools import lru_cache
from typing import Optional

import tiktoken


DEFAULT_MODEL = "gpt-5.4-mini"
FALLBACK_ENCODING = "o200k_base"


@lru_cache(maxsize=8)
def get_token_encoding(model: str = DEFAULT_MODEL):
    """
    Return the tokenizer encoding for the given model.

    Falls back to o200k_base if the installed tiktoken version
    does not recognize the deployment/model name.
    """
    try:
        return tiktoken.encoding_for_model(model)
    except KeyError:
        return tiktoken.get_encoding(FALLBACK_ENCODING)


def count_tokens(
    text: Optional[str],
    model: str = DEFAULT_MODEL,
) -> int:
    """Count tokens in text using the tokenizer for the target model."""
    if not text:
        return 0

    encoding = get_token_encoding(model)

    return len(
        encoding.encode(
            text,
            disallowed_special=(),
        )
    )