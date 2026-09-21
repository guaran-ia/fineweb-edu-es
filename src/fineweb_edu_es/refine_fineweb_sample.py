import argparse
import json
import math
import os
import shutil
import sqlite3
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from .prompts_fineweb import build_fineweb_refinement_prompt
from .token_utils import count_tokens


DEFAULT_INPUT = "outputs/fineweb_random_100000.jsonl"
DEFAULT_OUTPUT_DIR = "outputs/fineweb_refined_terra"
DEFAULT_LIMIT = 50_000

TERRA_ENDPOINT = (
    "https://guarania-maas.services.ai.azure.com/openai/v1"
)
TERRA_DEPLOYMENT = "gpt-5.6-terra"

_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

DEFAULT_MAX_INPUT_TOKENS = 45_000
DEFAULT_MAX_RETRIES = 3
DEFAULT_SHARD_SIZE = 10_000
DEFAULT_WORKERS = 1

INITIAL_RETRY_DELAY_SECONDS = 2.0
RETRY_BACKOFF_FACTOR = 2.0

TARGET_MAX_LENGTH_RATIO = 1.4
MIN_COMPLETION_TOKENS = 512
MAX_COMPLETION_TOKENS = 64_000
COMPLETION_TOKEN_MARGIN = 512

STATE_DB_FILENAME = "state.sqlite3"
ERROR_LOG_FILENAME = "errors.jsonl"

TERMINAL_STATUSES = {
    "refined",
    "skipped_empty",
    "skipped_content_filter",
}


class ContentFilterError(RuntimeError):
    """Raised when Terra blocks a document with the content filter."""



def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def utc_now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def ensure_directory(path: str) -> None:
    os.makedirs(
        path,
        exist_ok=True,
    )


def create_terra_client() -> OpenAI:
    """Create the OpenAI-compatible client for GuaranIA MaaS."""
    if _ENV_PATH.exists():
        load_dotenv(
            dotenv_path=_ENV_PATH,
            override=False,
        )

    api_key = os.getenv(
        "AZURE_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "Missing AZURE_API_KEY. "
            "Configure it in the project .env "
            "or as an environment variable."
        )

    return OpenAI(
        base_url=TERRA_ENDPOINT,
        api_key=api_key,
    )


_WORKER_LOCAL = threading.local()


def get_worker_client() -> OpenAI:
    """
    Return one Terra client per worker thread.

    Keeping the client thread-local avoids sharing one HTTP client between
    workers while also avoiding the cost of recreating a client for every
    document.
    """
    client = getattr(
        _WORKER_LOCAL,
        "terra_client",
        None,
    )

    if client is None:
        client = create_terra_client()
        _WORKER_LOCAL.terra_client = client

    return client


def _find_natural_cut(
    text: str,
    minimum_position: int,
) -> int:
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

        if separator in {
            ". ",
            "? ",
            "! ",
        }:
            return cut + 1

        return cut + 1

    return -1


def _largest_prefix_within_token_limit(
    text: str,
    max_tokens: int,
    model: str,
) -> int:
    low = 0
    high = len(text)

    while low < high:
        middle = (
            low + high + 1
        ) // 2

        token_count = count_tokens(
            text[:middle],
            model=model,
        )

        if token_count <= max_tokens:
            low = middle
        else:
            high = middle - 1

    return low


def split_text_into_chunks(
    text: str,
    max_tokens: int,
    model: str,
) -> List[str]:
    clean_text = text.strip()

    if not clean_text:
        return []

    if (
        count_tokens(
            clean_text,
            model=model,
        )
        <= max_tokens
    ):
        return [clean_text]

    chunks: List[str] = []
    remaining = clean_text

    while remaining:
        if (
            count_tokens(
                remaining,
                model=model,
            )
            <= max_tokens
        ):
            chunks.append(
                remaining.strip()
            )
            break

        prefix_length = (
            _largest_prefix_within_token_limit(
                text=remaining,
                max_tokens=max_tokens,
                model=model,
            )
        )

        if prefix_length <= 0:
            raise RuntimeError(
                "Unable to create a chunk "
                "within the token limit."
            )

        candidate = remaining[
            :prefix_length
        ]

        minimum_position = int(
            len(candidate) * 0.70
        )

        natural_cut = _find_natural_cut(
            candidate,
            minimum_position,
        )

        cut_position = (
            natural_cut
            if natural_cut > 0
            else prefix_length
        )

        chunk = remaining[
            :cut_position
        ].strip()

        if not chunk:
            chunk = remaining[
                :prefix_length
            ].strip()

            cut_position = (
                prefix_length
            )

        chunks.append(chunk)

        remaining = remaining[
            cut_position:
        ].lstrip()

    return chunks


def is_retryable_error(
    exc: Exception,
) -> bool:
    status_code = getattr(
        exc,
        "status_code",
        None,
    )

    if status_code in {
        408,
        409,
        429,
        500,
        502,
        503,
        504,
    }:
        return True

    if status_code in {
        400,
        401,
        403,
        404,
    }:
        return False

    message = str(exc).lower()

    retryable_fragments = [
        "rate limit",
        "timeout",
        "timed out",
        "connection reset",
        "connection aborted",
        "temporarily unavailable",
        "service unavailable",
        "internal server error",
        "bad gateway",
        "gateway timeout",
    ]

    return any(
        fragment in message
        for fragment
        in retryable_fragments
    )


def empty_usage() -> Dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }


def extract_usage(
    response: Any,
) -> Dict[str, int]:
    """
    Extract token usage from a Responses API response.

    The output record keeps the historical prompt/completion naming
    so it stays easy to compare with the previous Helsinki pipeline.
    """
    usage = empty_usage()

    response_usage = getattr(
        response,
        "usage",
        None,
    )

    if response_usage is None:
        return usage

    usage["prompt_tokens"] = int(
        getattr(
            response_usage,
            "input_tokens",
            0,
        )
        or 0
    )

    usage["completion_tokens"] = int(
        getattr(
            response_usage,
            "output_tokens",
            0,
        )
        or 0
    )

    usage["total_tokens"] = int(
        getattr(
            response_usage,
            "total_tokens",
            0,
        )
        or 0
    )

    details = getattr(
        response_usage,
        "output_tokens_details",
        None,
    )

    if details is not None:
        usage["reasoning_tokens"] = int(
            getattr(
                details,
                "reasoning_tokens",
                0,
            )
            or 0
        )

    return usage


def merge_usage(
    target: Dict[str, int],
    source: Dict[str, int],
) -> None:
    for key in target:
        target[key] += int(
            source.get(
                key,
                0,
            )
            or 0
        )


def get_completion_token_budget(
    input_tokens: int,
) -> int:
    """
    Give the refinement enough room to preserve the full document.

    This is only a maximum output budget; it does not force the model
    to make the refined text 140% as long as the input.
    """
    requested = (
        math.ceil(
            input_tokens
            * TARGET_MAX_LENGTH_RATIO
        )
        + COMPLETION_TOKEN_MARGIN
    )

    return max(
        MIN_COMPLETION_TOKENS,
        min(
            requested,
            MAX_COMPLETION_TOKENS,
        ),
    )


def refine_chunk(
    client: Any,
    deployment: str,
    text: str,
    max_retries: int,
) -> Dict[str, Any]:
    input_tokens = count_tokens(
        text,
        model=deployment,
    )

    completion_budget = (
        get_completion_token_budget(
            input_tokens
        )
    )

    instructions = (
        build_fineweb_refinement_prompt()
    )

    last_error: Optional[
        Exception
    ] = None

    for attempt in range(
        max_retries + 1
    ):
        try:
            response = client.responses.create(
                model=deployment,
                instructions=instructions,
                input=text,
                max_output_tokens=(
                    completion_budget
                ),
            )

            refined_text = normalize_text(
                getattr(
                    response,
                    "output_text",
                    "",
                )
            ).strip()

            response_status = normalize_text(
                getattr(
                    response,
                    "status",
                    "",
                )
            ).strip()

            incomplete_details = getattr(
                response,
                "incomplete_details",
                None,
            )

            incomplete_reason = None

            if incomplete_details is not None:
                incomplete_reason = (
                    normalize_text(
                        getattr(
                            incomplete_details,
                            "reason",
                            "",
                        )
                    ).strip()
                    or None
                )

            finish_reason = (
                "stop"
                if response_status == "completed"
                else (
                    incomplete_reason
                    or response_status
                    or None
                )
            )

            return {
                "text": refined_text,
                "finish_reason": (
                    finish_reason
                ),
                "response_status": (
                    response_status
                ),
                "incomplete_reason": (
                    incomplete_reason
                ),
                "usage": extract_usage(
                    response
                ),
            }

        except Exception as exc:
            last_error = exc

            if (
                attempt >= max_retries
                or not is_retryable_error(
                    exc
                )
            ):
                raise

            sleep_seconds = (
                INITIAL_RETRY_DELAY_SECONDS
                * (
                    RETRY_BACKOFF_FACTOR
                    ** attempt
                )
            )

            print(
                "Warning: transient Terra "
                "error. Retrying in "
                f"{sleep_seconds:.1f}s. "
                f"Error: {exc}"
            )

            time.sleep(
                sleep_seconds
            )

    if last_error is not None:
        raise last_error

    raise RuntimeError(
        "Terra refinement failed "
        "without returning a response."
    )


def refine_document(
    client: Any,
    deployment: str,
    text: str,
    max_input_tokens: int,
    max_retries: int,
) -> Dict[str, Any]:
    chunks = split_text_into_chunks(
        text=text,
        max_tokens=max_input_tokens,
        model=deployment,
    )

    refined_chunks: List[str] = []
    chunk_metadata: List[
        Dict[str, Any]
    ] = []

    total_usage = empty_usage()
    finish_reasons: List[str] = []

    for index, chunk in enumerate(
        chunks
    ):
        result = refine_chunk(
            client=client,
            deployment=deployment,
            text=chunk,
            max_retries=max_retries,
        )

        response_status = result[
            "response_status"
        ]

        incomplete_reason = result[
            "incomplete_reason"
        ]

        if response_status != "completed":
            detail = (
                incomplete_reason
                or response_status
                or "unknown"
            )

            if detail == "content_filter":
                raise ContentFilterError(
                    "Terra response was blocked "
                    "by the content filter."
                )

            raise RuntimeError(
                "Terra response did not "
                "complete successfully. "
                f"Reason: {detail}."
            )

        refined_text = result[
            "text"
        ]

        if not refined_text:
            raise RuntimeError(
                "Terra returned an empty "
                "refinement."
            )

        refined_chunks.append(
            refined_text
        )

        finish_reason = result[
            "finish_reason"
        ]

        if finish_reason:
            finish_reasons.append(
                finish_reason
            )

        merge_usage(
            total_usage,
            result["usage"],
        )

        chunk_metadata.append(
            {
                "index": index,
                "input_tokens": (
                    count_tokens(
                        chunk,
                        model=deployment,
                    )
                ),
                "refined_tokens": (
                    count_tokens(
                        refined_text,
                        model=deployment,
                    )
                ),
                "response_status": (
                    response_status
                ),
                "incomplete_reason": (
                    incomplete_reason
                ),
                "finish_reason": (
                    finish_reason
                ),
            }
        )

    refined_document = "\n\n".join(
        refined_chunks
    ).strip()

    return {
        "text": refined_document,
        "chunks": chunk_metadata,
        "chunk_count": len(chunks),
        "usage": total_usage,
        "finish_reason": (
            "stop"
            if (
                finish_reasons
                and all(
                    reason == "stop"
                    for reason
                    in finish_reasons
                )
            )
            else (
                ",".join(
                    finish_reasons
                )
                if finish_reasons
                else None
            )
        ),
    }


def iter_input_records(
    input_path: str,
    limit: Optional[int],
) -> Iterator[
    tuple[int, Dict[str, Any]]
]:
    with open(
        input_path,
        "r",
        encoding="utf-8",
    ) as input_file:
        for source_index, line in enumerate(
            input_file
        ):
            if (
                limit is not None
                and source_index >= limit
            ):
                break

            stripped = line.strip()

            if not stripped:
                continue

            record = json.loads(
                stripped
            )

            yield (
                source_index,
                record,
            )


def initialize_state_db(
    output_directory: str,
) -> sqlite3.Connection:
    db_path = os.path.join(
        output_directory,
        STATE_DB_FILENAME,
    )

    connection = sqlite3.connect(
        db_path
    )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS
        document_state (
            source_index INTEGER PRIMARY KEY,
            status TEXT NOT NULL,
            shard_index INTEGER,
            error TEXT,
            updated_at TEXT NOT NULL
        )
        """
    )

    connection.commit()

    return connection


def get_document_status(
    connection: sqlite3.Connection,
    source_index: int,
) -> Optional[str]:
    row = connection.execute(
        """
        SELECT status
        FROM document_state
        WHERE source_index = ?
        """,
        (source_index,),
    ).fetchone()

    if row is None:
        return None

    return str(
        row[0]
    )


def mark_document_state(
    connection: sqlite3.Connection,
    source_index: int,
    status: str,
    shard_index: int,
    error: Optional[str] = None,
) -> None:
    connection.execute(
        """
        INSERT INTO document_state (
            source_index,
            status,
            shard_index,
            error,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(source_index)
        DO UPDATE SET
            status = excluded.status,
            shard_index = excluded.shard_index,
            error = excluded.error,
            updated_at = excluded.updated_at
        """,
        (
            source_index,
            status,
            shard_index,
            error,
            utc_now_iso(),
        ),
    )

    connection.commit()


def get_shard_path(
    output_directory: str,
    shard_index: int,
) -> str:
    return os.path.join(
        output_directory,
        (
            f"part-"
            f"{shard_index:06d}.jsonl"
        ),
    )


def load_shard_records(
    shard_path: str,
) -> Dict[int, str]:
    """
    Return source_index -> status for records
    already stored in a shard.
    """
    records: Dict[int, str] = {}

    if not os.path.isfile(shard_path):
        return records

    with open(
        shard_path,
        "r",
        encoding="utf-8",
    ) as shard_file:
        for line_number, line in enumerate(
            shard_file,
            start=1,
        ):
            stripped_line = line.strip()

            if not stripped_line:
                continue

            try:
                record = json.loads(
                    stripped_line
                )
            except json.JSONDecodeError:
                print(
                    "Warning: invalid JSON at "
                    f"line {line_number} of "
                    f"{shard_path}."
                )
                continue

            source_index = record.get(
                "source_index"
            )

            status = str(
                record.get("status")
                or "refined"
            )

            if isinstance(
                source_index,
                int,
            ):
                records[
                    source_index
                ] = status

    return records


def reconcile_shard_with_state(
    connection: sqlite3.Connection,
    shard_path: str,
    shard_index: int,
) -> set[int]:
    """
    Restore SQLite state from records that
    already exist in a shard.
    """
    shard_records = load_shard_records(
        shard_path
    )

    if not shard_records:
        return set()

    now = utc_now_iso()

    connection.executemany(
        """
        INSERT INTO document_state (
            source_index,
            status,
            shard_index,
            error,
            updated_at
        )
        VALUES (?, ?, ?, NULL, ?)
        ON CONFLICT(source_index)
        DO UPDATE SET
            status = excluded.status,
            shard_index = excluded.shard_index,
            error = NULL,
            updated_at = excluded.updated_at
        """,
        [
            (
                source_index,
                status,
                shard_index,
                now,
            )
            for (
                source_index,
                status,
            ) in shard_records.items()
        ],
    )

    connection.commit()

    return set(
        shard_records.keys()
    )



def reconcile_all_shards(
    connection: sqlite3.Connection,
    output_directory: str,
) -> None:
    """
    Reconcile all existing refinement shards with SQLite before resuming.

    This makes the refined-document count reliable even if a previous process
    stopped after writing JSONL but before updating the checkpoint database.
    """
    output_path = Path(
        output_directory
    )

    for shard_path in sorted(
        output_path.glob(
            "part-*.jsonl"
        )
    ):
        try:
            shard_index = int(
                shard_path.stem.split(
                    "-"
                )[-1]
            )
        except ValueError:
            continue

        reconcile_shard_with_state(
            connection=connection,
            shard_path=str(shard_path),
            shard_index=shard_index,
        )


def count_documents_with_status(
    connection: sqlite3.Connection,
    status: str,
) -> int:
    """Return the number of checkpoint rows with one status."""
    row = connection.execute(
        """
        SELECT COUNT(*)
        FROM document_state
        WHERE status = ?
        """,
        (status,),
    ).fetchone()

    return int(
        row[0]
        if row
        else 0
    )


def append_jsonl(
    path: str,
    record: Dict[str, Any],
) -> None:
    with open(
        path,
        "a",
        encoding="utf-8",
    ) as output_file:
        output_file.write(
            json.dumps(
                record,
                ensure_ascii=False,
                default=str,
            )
            + "\n"
        )

        output_file.flush()
        os.fsync(
            output_file.fileno()
        )


def build_output_record(
    record: Dict[str, Any],
    source_index: int,
    refined_text: str,
    deployment: str,
    result: Dict[str, Any],
) -> Dict[str, Any]:
    original_text = normalize_text(
        record.get("text")
    )

    return {
        "id": record.get("id"),
        "url": record.get("url"),
        "language": record.get(
            "language"
        ),
        "source_index": (
            source_index
        ),
        "selection": record.get(
            "_selection"
        ),
        "text_original": (
            original_text
        ),
        "text_refined": (
            refined_text
        ),
        "refinement_model": (
            deployment
        ),
        "chunk_count": result[
            "chunk_count"
        ],
        "chunks": result[
            "chunks"
        ],
        "prompt_tokens": result[
            "usage"
        ]["prompt_tokens"],
        "completion_tokens": result[
            "usage"
        ]["completion_tokens"],
        "total_tokens": result[
            "usage"
        ]["total_tokens"],
        "reasoning_tokens": result[
            "usage"
        ]["reasoning_tokens"],
        "finish_reason": result[
            "finish_reason"
        ],
        "status": "refined",
    }


def clear_output_directory(
    output_directory: str,
) -> None:
    if os.path.isdir(
        output_directory
    ):
        shutil.rmtree(
            output_directory
        )

    ensure_directory(
        output_directory
    )



def refine_record_task(
    source_index: int,
    record: Dict[str, Any],
    max_input_tokens: int,
    max_retries: int,
) -> Dict[str, Any]:
    """
    Refine one record inside a worker thread.

    Workers only call Terra and build the result. SQLite and JSONL writes stay
    in the main thread so checkpointing remains simple and thread-safe.
    """
    try:
        original_text = normalize_text(
            record.get("text")
        ).strip()

        client = get_worker_client()

        result = refine_document(
            client=client,
            deployment=TERRA_DEPLOYMENT,
            text=original_text,
            max_input_tokens=max_input_tokens,
            max_retries=max_retries,
        )

        output_record = build_output_record(
            record=record,
            source_index=source_index,
            refined_text=result["text"],
            deployment=TERRA_DEPLOYMENT,
            result=result,
        )

        return {
            "status": "refined",
            "output_record": output_record,
            "error": None,
        }

    except ContentFilterError as exc:
        return {
            "status": "skipped_content_filter",
            "output_record": None,
            "error": str(exc),
        }

    except Exception as exc:
        message = str(exc)
        normalized_message = message.lower()

        if (
            "content_filter" in normalized_message
            or "content filter" in normalized_message
        ):
            return {
                "status": "skipped_content_filter",
                "output_record": None,
                "error": message,
            }

        return {
            "status": "error",
            "output_record": None,
            "error": message,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Refine the selected FineWeb-Edu "
            "sample using GPT-5.6-Terra."
        )
    )

    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT,
    )


    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=(
            "Target number of successfully refined documents. "
            "Skipped or failed candidates do not count toward "
            "this target. Default: 50000."
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
    )

    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=(
            DEFAULT_MAX_INPUT_TOKENS
        ),
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=(
            DEFAULT_MAX_RETRIES
        ),
    )

    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--shard-size",
        type=int,
        default=DEFAULT_SHARD_SIZE,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=(
            "Number of concurrent Terra requests. "
            "Default: 1. Test with 5 before the full run."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def validate_args(
    args: argparse.Namespace,
) -> None:
    if not os.path.isfile(
        args.input
    ):
        raise FileNotFoundError(
            f"Input file not found: "
            f"{args.input}"
        )

    if (
        args.limit is not None
        and args.limit <= 0
    ):
        raise ValueError(
            "--limit must be greater "
            "than zero."
        )

    if args.max_input_tokens <= 0:
        raise ValueError(
            "--max-input-tokens must "
            "be greater than zero."
        )

    if args.max_retries < 0:
        raise ValueError(
            "--max-retries cannot "
            "be negative."
        )

    if args.sleep_seconds < 0:
        raise ValueError(
            "--sleep-seconds cannot "
            "be negative."
        )

    if args.shard_size <= 0:
        raise ValueError(
            "--shard-size must be "
            "greater than zero."
        )


    if args.workers <= 0:
        raise ValueError(
            "--workers must be greater "
            "than zero."
        )


def main() -> None:
    args = parse_args()
    validate_args(args)

    if args.overwrite:
        clear_output_directory(
            args.output_dir
        )
    else:
        ensure_directory(
            args.output_dir
        )

    connection = initialize_state_db(
        args.output_dir
    )

    error_log_path = os.path.join(
        args.output_dir,
        ERROR_LOG_FILENAME,
    )

    # Recover any successful rows that reached a shard before SQLite was
    # updated during a previous interrupted run.
    reconcile_all_shards(
        connection=connection,
        output_directory=args.output_dir,
    )

    existing_refined = (
        count_documents_with_status(
            connection,
            "refined",
        )
    )

    if existing_refined >= args.limit:
        print(
            "The requested refined-document "
            "target is already complete."
        )
        print(
            f"Refined documents: "
            f"{existing_refined:,}"
        )
        print(
            f"Target: "
            f"{args.limit:,}"
        )
        connection.close()
        return

    # Validate the API key before starting worker threads.
    create_terra_client()

    processed_this_run = 0
    refined_this_run = 0
    content_filter_this_run = 0
    skipped_empty_this_run = 0
    skipped_existing = 0
    errors_this_run = 0

    refined_total = (
        existing_refined
    )

    print(
        f"Model: {TERRA_DEPLOYMENT}"
    )
    print(
        f"Target refined documents: "
        f"{args.limit:,}"
    )
    print(
        f"Already refined: "
        f"{existing_refined:,}"
    )
    print(
        f"Workers: {args.workers}"
    )
    print(
        f"Input: {args.input}"
    )
    print(
        f"Output directory: "
        f"{args.output_dir}"
    )
    print()

    # Read the whole pre-selected 100k pool. We stop as soon as the requested
    # number of successful refinements is reached.
    records = iter_input_records(
        input_path=args.input,
        limit=None,
    )

    progress = tqdm(
        total=args.limit,
        initial=min(
            existing_refined,
            args.limit,
        ),
        desc="Refined FineWeb-Edu",
    )

    shard_indexes: Dict[
        int,
        set[int],
    ] = {}

    pending: deque[
        tuple[
            Future,
            int,
            int,
            str,
            Any,
        ]
    ] = deque()

    max_pending = max(
        args.workers * 2,
        args.workers,
    )

    def finalize_oldest() -> None:
        nonlocal refined_this_run
        nonlocal refined_total
        nonlocal content_filter_this_run
        nonlocal errors_this_run

        (
            future,
            source_index,
            shard_index,
            shard_path,
            record_id,
        ) = pending.popleft()

        try:
            worker_result = future.result()
        except Exception as exc:
            worker_result = {
                "status": "error",
                "output_record": None,
                "error": str(exc),
            }

        worker_status = worker_result[
            "status"
        ]

        if worker_status == "refined":
            output_record = worker_result[
                "output_record"
            ]

            append_jsonl(
                shard_path,
                output_record,
            )

            shard_indexes[
                shard_index
            ].add(
                source_index
            )

            mark_document_state(
                connection=connection,
                source_index=source_index,
                status="refined",
                shard_index=shard_index,
            )

            refined_this_run += 1
            refined_total += 1
            progress.update(1)
            return

        error_message = normalize_text(
            worker_result.get(
                "error"
            )
        )

        if (
            worker_status
            == "skipped_content_filter"
        ):
            # Persist the terminal state first so a process interruption does
            # not cause this paid request to be repeated on resume.
            mark_document_state(
                connection=connection,
                source_index=source_index,
                status=(
                    "skipped_content_filter"
                ),
                shard_index=shard_index,
                error=error_message,
            )

            skip_record = {
                "source_index": (
                    source_index
                ),
                "id": record_id,
                "status": (
                    "skipped_content_filter"
                ),
                "error": (
                    error_message
                ),
                "attempted_at": (
                    utc_now_iso()
                ),
            }

            append_jsonl(
                error_log_path,
                skip_record,
            )

            content_filter_this_run += 1
            return

        error_record = {
            "source_index": source_index,
            "id": record_id,
            "status": "error",
            "error": error_message,
            "attempted_at": utc_now_iso(),
        }

        append_jsonl(
            error_log_path,
            error_record,
        )

        mark_document_state(
            connection=connection,
            source_index=source_index,
            status="error",
            shard_index=shard_index,
            error=error_message,
        )

        errors_this_run += 1

    try:
        with ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            for (
                source_index,
                record,
            ) in records:
                if (
                    refined_total
                    >= args.limit
                ):
                    break

                shard_index = (
                    source_index
                    // args.shard_size
                )

                shard_path = get_shard_path(
                    args.output_dir,
                    shard_index,
                )

                if (
                    shard_index
                    not in shard_indexes
                ):
                    shard_indexes[
                        shard_index
                    ] = (
                        reconcile_shard_with_state(
                            connection=connection,
                            shard_path=shard_path,
                            shard_index=(
                                shard_index
                            ),
                        )
                    )

                if (
                    source_index
                    in shard_indexes[
                        shard_index
                    ]
                ):
                    skipped_existing += 1
                    continue

                current_status = (
                    get_document_status(
                        connection,
                        source_index,
                    )
                )

                if (
                    current_status
                    in TERMINAL_STATUSES
                ):
                    skipped_existing += 1
                    continue

                original_text = (
                    normalize_text(
                        record.get("text")
                    ).strip()
                )

                if not original_text:
                    mark_document_state(
                        connection=connection,
                        source_index=(
                            source_index
                        ),
                        status="skipped_empty",
                        shard_index=(
                            shard_index
                        ),
                        error=(
                            "Original text "
                            "is empty."
                        ),
                    )

                    skipped_empty_this_run += 1
                    continue

                # Never have enough in-flight requests to overshoot the exact
                # target if every pending request succeeds.
                while (
                    pending
                    and (
                        len(pending)
                        >= max_pending
                        or (
                            refined_total
                            + len(pending)
                            >= args.limit
                        )
                    )
                ):
                    finalize_oldest()

                    if (
                        refined_total
                        >= args.limit
                    ):
                        break

                if (
                    refined_total
                    >= args.limit
                ):
                    break

                future = executor.submit(
                    refine_record_task,
                    source_index,
                    record,
                    args.max_input_tokens,
                    args.max_retries,
                )

                pending.append(
                    (
                        future,
                        source_index,
                        shard_index,
                        shard_path,
                        record.get("id"),
                    )
                )

                processed_this_run += 1

                if (
                    args.sleep_seconds > 0
                ):
                    time.sleep(
                        args.sleep_seconds
                    )

            while pending:
                finalize_oldest()

    finally:
        progress.close()
        connection.close()

    print()
    print("Processing finished")
    print("-------------------")
    print(
        f"Refined target:       "
        f"{args.limit:,}"
    )
    print(
        f"Refined total:        "
        f"{refined_total:,}"
    )
    print(
        f"Processed this run:   "
        f"{processed_this_run:,}"
    )
    print(
        f"Refined this run:     "
        f"{refined_this_run:,}"
    )
    print(
        f"Content-filter skips: "
        f"{content_filter_this_run:,}"
    )
    print(
        f"Empty-text skips:     "
        f"{skipped_empty_this_run:,}"
    )
    print(
        f"Existing skipped:     "
        f"{skipped_existing:,}"
    )
    print(
        f"Errors this run:      "
        f"{errors_this_run:,}"
    )
    print(
        f"Output directory:     "
        f"{args.output_dir}"
    )

    if refined_total < args.limit:
        print()
        print(
            "WARNING: the input pool was "
            "exhausted before reaching the "
            "requested number of refined "
            "documents."
        )


if __name__ == "__main__":
    main()
