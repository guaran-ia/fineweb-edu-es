"""Funciones compartidas por los refinadores."""
import math
from datetime import datetime, timezone
from typing import Any, List
from token_utils import count_tokens


def normalize_text(value: Any) -> str:
    """Convert a value to safe text."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def _find_natural_cut(text: str, minimum_position: int) -> int:
    """
    Find a natural boundary near the chunk end.

    Priority:
    1. Paragraph break.
    2. Line break.
    3. Sentence ending.
    4. Word boundary.
    """
    separators = [
        "\n\n",
        "\n",
        ". ",
        "? ",
        "! ",
        " ",
    ]

    for separator in separators:
        cut = text.rfind(
            separator,
            minimum_position,
        )

        if cut == -1:
            continue

        if separator == "\n\n":
            return cut + 2

        if separator == "\n":
            return cut + 1

        if separator in {". ", "? ", "! "}:
            return cut + 1

        if separator == " ":
            return cut + 1

    return -1


def _largest_prefix_within_token_limit(
    text: str,
    max_tokens: int,
    model: str,
) -> int:
    """Return the largest character prefix whose token count fits."""
    low = 0
    high = len(text)

    while low < high:
        middle = (low + high + 1) // 2

        if count_tokens(text[:middle], model=model) <= max_tokens:
            low = middle
        else:
            high = middle - 1

    return low


def split_text_into_chunks(
    text: Any,
    max_tokens: int,
    model: str,
) -> List[str]:
    """
    Split a document into token-bounded chunks without discarding content.

    Cuts are moved backwards to a natural boundary when possible. If no
    suitable boundary exists, the exact token-bounded prefix is used.
    """
    clean_text = normalize_text(text).strip()

    if not clean_text:
        return []

    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero.")

    if count_tokens(clean_text, model=model) <= max_tokens:
        return [clean_text]

    chunks: List[str] = []
    remaining = clean_text

    while remaining:
        if count_tokens(remaining, model=model) <= max_tokens:
            chunks.append(remaining.strip())
            break

        prefix_length = _largest_prefix_within_token_limit(
            text=remaining,
            max_tokens=max_tokens,
            model=model,
        )

        if prefix_length <= 0:
            raise RuntimeError("Unable to create a chunk within the token limit.")

        candidate = remaining[:prefix_length]
        minimum_natural_position = int(len(candidate) * 0.70)

        natural_cut = _find_natural_cut(
            candidate,
            minimum_natural_position,
        )

        cut_position = natural_cut if natural_cut > 0 else prefix_length

        chunk = remaining[:cut_position].strip()

        if not chunk:
            chunk = remaining[:prefix_length].strip()
            cut_position = prefix_length

        chunks.append(chunk)
        remaining = remaining[cut_position:].lstrip()

    return chunks


def is_retryable_error(exc: Exception) -> bool:
    """Return True when an Azure/OpenAI error is likely transient."""
    status_code = getattr(exc, "status_code", None)

    if status_code in {408, 409, 429, 500, 502, 503, 504}:
        return True

    if status_code in {400, 401, 403, 404}:
        return False

    error_message = str(exc).lower()

    retryable_fragments = [
        "rate limit",
        "timeout",
        "timed out",
        "temporarily unavailable",
        "connection reset",
        "connection aborted",
        "service unavailable",
        "internal server error",
        "bad gateway",
        "gateway timeout",
    ]

    return any(fragment in error_message for fragment in retryable_fragments)


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def get_completion_token_budget(
    input_tokens: int,
    target_max_length_ratio: float,
    completion_token_margin: int,
    min_completion_tokens: int,
    max_completion_tokens: int,
) -> int:
    """Calculate the completion token budget."""
    requested = (
        math.ceil(input_tokens * target_max_length_ratio)
        + completion_token_margin
    )

    return max(
        min_completion_tokens,
        min(requested, max_completion_tokens),
    )


def empty_usage() -> dict[str, int]:
    """Return empty token usage counters."""
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }


def extract_usage(response: Any, api_format: str) -> dict[str, int]:
    """Extract token usage from the selected API format."""
    if api_format not in {"legacy", "responses"}:
        raise ValueError(f"Unsupported API format: {api_format}")

    usage = empty_usage()
    response_usage = getattr(response, "usage", None)

    if response_usage is None:
        return usage

    if api_format == "legacy":
        input_field = "prompt_tokens"
        output_field = "completion_tokens"
        details_field = "completion_tokens_details"
    else:
        input_field = "input_tokens"
        output_field = "output_tokens"
        details_field = "output_tokens_details"

    usage["prompt_tokens"] = int(
        getattr(response_usage, input_field, 0) or 0
    )
    usage["completion_tokens"] = int(
        getattr(response_usage, output_field, 0) or 0
    )
    usage["total_tokens"] = int(
        getattr(response_usage, "total_tokens", 0) or 0
    )

    details = getattr(response_usage, details_field, None)
    if details is not None:
        usage["reasoning_tokens"] = int(
            getattr(details, "reasoning_tokens", 0) or 0
        )

    return usage


def merge_usage(
    target: dict[str, int],
    source: dict[str, int],
) -> None:
    """Add source token usage into target."""
    for key in target:
        target[key] += int(source.get(key, 0) or 0)
