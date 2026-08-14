import argparse
import json
import os
import time
from typing import Any, Dict, Optional, Set, Tuple

from tqdm import tqdm

from .azure_client import (
    create_azure_client,
    get_deployment_name,
)
from .datasets import iter_records
from .prompts import build_refinement_prompt


LANGUAGE_NAME = "Spanish"
LANGUAGE_CODE = "spa"
MAX_COMPLETION_TOKENS = 8192

DEFAULT_MAX_RETRIES = 3
INITIAL_RETRY_DELAY_SECONDS = 2.0
RETRY_BACKOFF_FACTOR = 2.0


def normalize_text(value: Any) -> str:
    """
    Convert a value to safe text.

    Dataset fields are expected to be strings, but this protects the
    pipeline from None values or malformed records with non-string text.
    """

    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def truncate_text(
    text: Any,
    max_chars: Optional[int],
) -> Tuple[str, bool]:
    """
    Truncate text before sending it to Azure OpenAI.

    The function attempts to cut at the end of a paragraph or sentence
    instead of cutting in the middle of a sentence.

    Returns:
        A tuple containing:
        - the text that will be sent;
        - whether truncation occurred.
    """

    clean_text = normalize_text(text).strip()

    if (
        max_chars is None
        or max_chars <= 0
        or len(clean_text) <= max_chars
    ):
        return clean_text, False

    truncated = clean_text[:max_chars]

    possible_cut_positions = [
        truncated.rfind("\n"),
        truncated.rfind("."),
        truncated.rfind("?"),
        truncated.rfind("!"),
    ]

    cut_position = max(possible_cut_positions)
    minimum_safe_position = int(max_chars * 0.7)

    if cut_position >= minimum_safe_position:
        truncated = truncated[: cut_position + 1]

    return truncated.strip(), True


def is_retryable_error(exc: Exception) -> bool:
    """
    Return True when an Azure/OpenAI error is likely transient.

    Authentication and permission errors are not retried because retrying
    them with the same credentials will not fix the request.
    """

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

    return any(
        fragment in error_message
        for fragment in retryable_fragments
    )


def refine_text(
    client: Any,
    deployment: str,
    text: Any,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> Tuple[str, Optional[str]]:
    """
    Refine a document using Azure OpenAI.

    Returns:
        A tuple containing the refined text and the Azure finish reason.
    """

    clean_text = normalize_text(text).strip()

    if not clean_text:
        return "", None

    last_error: Optional[Exception] = None
    response = None

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=deployment,
                messages=[
                    {
                        "role": "system",
                        "content": build_refinement_prompt(
                            language_name=LANGUAGE_NAME,
                            language_code=LANGUAGE_CODE,
                        ),
                    },
                    {
                        "role": "user",
                        "content": clean_text,
                    },
                ],
                max_completion_tokens=MAX_COMPLETION_TOKENS,
            )
            break

        except Exception as exc:
            last_error = exc

            if (
                attempt >= max_retries
                or not is_retryable_error(exc)
            ):
                raise

            sleep_seconds = INITIAL_RETRY_DELAY_SECONDS * (
                RETRY_BACKOFF_FACTOR ** attempt
            )

            print(
                "Warning: transient Azure error. "
                f"Retrying in {sleep_seconds:.1f}s "
                f"({attempt + 1}/{max_retries}). Error: {exc}"
            )

            time.sleep(sleep_seconds)

    if response is None:
        if last_error is not None:
            raise last_error

        return "", None

    if not response.choices:
        return "", None

    choice = response.choices[0]
    refined_text = normalize_text(choice.message.content)

    return refined_text.strip(), choice.finish_reason


def get_record_id(record: Dict[str, Any]) -> Any:
    """Return a stable identifier for an input record."""

    record_id = record.get("id")

    if record_id is None:
        record_id = record.get("_index")

    return record_id


def get_record_url(record: Dict[str, Any]) -> str:
    """
    Extract the source URL from a dataset record.

    Some datasets store the URL at the top level, while others keep it
    inside metadata. Preserving the URL helps with deduplication,
    auditability, and later joins with the original corpus.
    """

    url = record.get("url")

    if isinstance(url, str) and url.strip():
        return url.strip()

    metadata = record.get("metadata")

    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return ""

    if isinstance(metadata, dict):
        metadata_url = metadata.get("url")

        if isinstance(metadata_url, str) and metadata_url.strip():
            return metadata_url.strip()

    return ""


def build_output_record(
    record: Dict[str, Any],
    input_text: Any,
    refined_text: Any,
    status: str,
    refinement_model: Optional[str],
    was_truncated: bool = False,
    finish_reason: Optional[str] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the JSON-serializable output record."""

    original_text = normalize_text(record.get("text"))
    input_text = normalize_text(input_text)
    refined_text = normalize_text(refined_text)

    return {
        "id": get_record_id(record),
        "source_dataset": record.get("_source_dataset"),
        "source_index": record.get("_index"),
        "language": LANGUAGE_CODE,
        "title": record.get("title"),
        "url": get_record_url(record),
        "text_original": original_text,
        "text_input": input_text,
        "text_refined": refined_text,
        "metadata": record.get("metadata"),
        "refinement_model": refinement_model,
        "original_length": len(original_text),
        "input_length": len(input_text),
        "refined_length": len(refined_text),
        "was_truncated": was_truncated,
        "finish_reason": finish_reason,
        "status": status,
        "error": error,
    }


def write_jsonl_record(
    output_file: Any,
    record: Dict[str, Any],
) -> None:
    """Write one record to a JSONL output file."""

    serialized_record = json.dumps(
        record,
        ensure_ascii=False,
        default=str,
    )

    output_file.write(serialized_record + "\n")
    output_file.flush()


def load_processed_indexes(output_path: str) -> Set[int]:
    """
    Read an existing JSONL output file and return the source indexes
    that were already processed.

    Empty or invalid JSON lines are ignored.
    """

    processed_indexes: Set[int] = set()

    if not os.path.isfile(output_path):
        return processed_indexes

    with open(output_path, "r", encoding="utf-8") as output_file:
        for line_number, line in enumerate(output_file, start=1):
            stripped_line = line.strip()

            if not stripped_line:
                continue

            try:
                record = json.loads(stripped_line)
            except json.JSONDecodeError:
                print(
                    f"Warning: invalid JSON at line {line_number} "
                    f"of {output_path}. This line will be ignored."
                )
                continue

            source_index = record.get("source_index")

            if isinstance(source_index, int):
                processed_indexes.add(source_index)

    return processed_indexes


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Refine Spanish FineWeb-Edu documents "
            "using Azure OpenAI."
        )
    )

    parser.add_argument(
        "--dataset",
        choices=["tokenhaven", "helsinki"],
        required=True,
        help="Dataset to process.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help=(
            "Maximum number of documents to process. "
            "The value must be greater than zero."
        ),
    )

    parser.add_argument(
        "--output",
        default=None,
        help="Output JSONL path.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Load documents and write output without "
            "calling Azure OpenAI."
        ),
    )

    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue writing to an existing output file and skip "
            "records that were already processed."
        ),
    )

    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Seconds to wait between Azure OpenAI calls.",
    )

    parser.add_argument(
        "--max-chars",
        type=int,
        default=12000,
        help=(
            "Maximum number of characters sent to Azure "
            "per document. Use 0 to disable truncation."
        ),
    )

    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    """Validate command-line argument values."""

    if args.limit <= 0:
        raise ValueError(
            "--limit must be greater than zero."
        )

    if args.sleep_seconds < 0:
        raise ValueError(
            "--sleep-seconds cannot be negative."
        )

    if args.max_chars < 0:
        raise ValueError(
            "--max-chars cannot be negative."
        )


def get_default_output_path(
    dataset_name: str,
    limit: int,
    dry_run: bool,
) -> str:
    """Build a descriptive default output path."""

    prefix = "dry_run" if dry_run else "refined"

    return f"outputs/{prefix}{dataset_name}{limit}.jsonl"


def main() -> None:
    """Execute the document-refinement pipeline."""

    args = parse_args()
    validate_args(args)

    output_path = (
        args.output
        or get_default_output_path(
            dataset_name=args.dataset,
            limit=args.limit,
            dry_run=args.dry_run,
        )
    )

    output_directory = os.path.dirname(output_path)

    if output_directory:
        os.makedirs(
            output_directory,
            exist_ok=True,
        )

    processed_indexes: Set[int] = set()

    if args.resume:
        processed_indexes = load_processed_indexes(output_path)

        print(
            f"Resume enabled: {len(processed_indexes)} "
            "records are already present."
        )

    client = None
    deployment = None

    if not args.dry_run:
        client = create_azure_client()
        deployment = get_deployment_name()

    records = iter_records(
        dataset_name=args.dataset,
        limit=args.limit,
        streaming=True,
    )

    output_mode = "a" if args.resume else "w"

    with open(
        output_path,
        output_mode,
        encoding="utf-8",
    ) as output_file:
        progress = tqdm(
            records,
            total=args.limit,
            desc=f"Refining {args.dataset}",
        )

        for record in progress:
            source_index = record.get("_index")

            if (
                args.resume
                and isinstance(source_index, int)
                and source_index in processed_indexes
            ):
                progress.set_postfix(
                    skipped=len(processed_indexes)
                )
                continue

            original_text = normalize_text(record.get("text"))

            input_text, was_truncated = truncate_text(
                text=original_text,
                max_chars=args.max_chars,
            )

            if not input_text:
                output_record = build_output_record(
                    record=record,
                    input_text="",
                    refined_text="",
                    status="skipped_empty",
                    refinement_model=deployment,
                    was_truncated=False,
                    error="Original text is empty.",
                )

                write_jsonl_record(
                    output_file,
                    output_record,
                )
                continue

            if args.dry_run:
                output_record = build_output_record(
                    record=record,
                    input_text=input_text,
                    refined_text="",
                    status="dry_run",
                    refinement_model=None,
                    was_truncated=was_truncated,
                    error="Azure OpenAI call skipped.",
                )

                write_jsonl_record(
                    output_file,
                    output_record,
                )
                continue

            try:
                refined_text, finish_reason = refine_text(
                    client=client,
                    deployment=deployment,
                    text=input_text,
                )

                if finish_reason == "length":
                    status = "incomplete"

                elif not refined_text:
                    status = "empty_response"

                else:
                    status = "refined"

                output_record = build_output_record(
                    record=record,
                    input_text=input_text,
                    refined_text=refined_text,
                    status=status,
                    refinement_model=deployment,
                    was_truncated=was_truncated,
                    finish_reason=finish_reason,
                )

            except Exception as exc:
                output_record = build_output_record(
                    record=record,
                    input_text=input_text,
                    refined_text="",
                    status="error",
                    refinement_model=deployment,
                    was_truncated=was_truncated,
                    error=str(exc),
                )

            write_jsonl_record(
                output_file,
                output_record,
            )

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

    print(f"Output saved to: {output_path}")

    # FIXME: Workaround for Helsinki-NLP/fineweb-edu-translated ("spa").
    # The output file is written correctly, but this dataset can trigger a
    # PyGILState_Release / segmentation fault during Python interpreter shutdown.
    # A minimal load_dataset(..., "spa", streaming=True) reproduction shows that
    # the issue happens even without Azure/refinement logic, so it is likely
    # related to datasets/pyarrow finalization.
    #
    # If this is fixed later by dependency updates or another dataset loading
    # strategy, remove this forced exit and let Python shut down normally.
    if args.dataset == "helsinki":
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()