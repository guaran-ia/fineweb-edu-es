import argparse
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tqdm import tqdm

from .azure_client import (
    create_azure_client,
    get_deployment_name,
)
from .datasets import iter_records
from .prompts import build_refinement_prompt
from .token_utils import count_tokens

LANGUAGE_NAME = "Spanish"
LANGUAGE_CODE = "spa"

# A chunk is limited by tokens instead of characters. The default leaves
# substantial room for the system prompt and for an output of up to 140%.
DEFAULT_MAX_INPUT_TOKENS = 45_000
TARGET_MAX_LENGTH_RATIO = 1.4
LENGTH_RETRY_ATTEMPTS = 1

# Completion budget is calculated dynamically from the chunk size.
COMPLETION_TOKEN_MARGIN = 256
MIN_COMPLETION_TOKENS = 512
MAX_COMPLETION_TOKENS = 64_000

DEFAULT_MAX_RETRIES = 3
INITIAL_RETRY_DELAY_SECONDS = 2.0
RETRY_BACKOFF_FACTOR = 2.0

DEFAULT_SHARD_SIZE = 10_000
STATE_DB_FILENAME = "state.sqlite3"
ERROR_LOG_FILENAME = "errors.jsonl"
SHARD_FILENAME_TEMPLATE = "part-{shard_index:06d}.jsonl"

TERMINAL_STATUSES = {"refined", "skipped_empty"}
RETRYABLE_DOCUMENT_STATUSES = {
    "error",
    "invalid_length",
    "incomplete",
    "empty_response",
}


def normalize_text(value: Any) -> str:
    """Convert a value to safe text."""
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def build_refinement_messages(
    text: Any,
    extra_system_instruction: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build the exact messages sent to Azure OpenAI."""
    clean_text = normalize_text(text).strip()

    system_prompt = build_refinement_prompt(
        language_name=LANGUAGE_NAME,
        language_code=LANGUAGE_CODE,
    )

    if extra_system_instruction:
        system_prompt = system_prompt + "\n\n" + extra_system_instruction.strip()

    return [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": clean_text,
        },
    ]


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


def _empty_usage() -> Dict[str, int]:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "reasoning_tokens": 0,
    }


def _extract_usage(response: Any) -> Dict[str, int]:
    """Extract token usage from an Azure/OpenAI response."""
    usage = _empty_usage()
    response_usage = getattr(response, "usage", None)

    if response_usage is None:
        return usage

    usage["prompt_tokens"] = int(getattr(response_usage, "prompt_tokens", 0) or 0)
    usage["completion_tokens"] = int(
        getattr(response_usage, "completion_tokens", 0) or 0
    )
    usage["total_tokens"] = int(getattr(response_usage, "total_tokens", 0) or 0)

    details = getattr(
        response_usage,
        "completion_tokens_details",
        None,
    )

    if details is not None:
        usage["reasoning_tokens"] = int(getattr(details, "reasoning_tokens", 0) or 0)

    return usage


def _merge_usage(
    target: Dict[str, int],
    source: Dict[str, int],
) -> None:
    """Add source token usage into target."""
    for key in target:
        target[key] += int(source.get(key, 0) or 0)


def get_completion_token_budget(input_tokens: int) -> int:
    """Reserve enough output for the requested 100%-140% refinement."""
    requested = (
        math.ceil(input_tokens * TARGET_MAX_LENGTH_RATIO) + COMPLETION_TOKEN_MARGIN
    )

    return max(
        MIN_COMPLETION_TOKENS,
        min(requested, MAX_COMPLETION_TOKENS),
    )


def refine_text(
    client: Any,
    deployment: str,
    text: Any,
    max_retries: int = DEFAULT_MAX_RETRIES,
    extra_system_instruction: Optional[str] = None,
) -> Tuple[str, Optional[str], Dict[str, int]]:
    """Refine text and return text, finish reason, and token usage."""
    clean_text = normalize_text(text).strip()

    if not clean_text:
        return "", None, _empty_usage()

    last_error: Optional[Exception] = None
    response = None

    messages = build_refinement_messages(
        clean_text,
        extra_system_instruction=extra_system_instruction,
    )

    input_tokens = count_tokens(
        clean_text,
        model=deployment,
    )
    completion_budget = get_completion_token_budget(input_tokens)

    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=deployment,
                messages=messages,
                max_completion_tokens=completion_budget,
            )
            break

        except Exception as exc:
            last_error = exc

            if attempt >= max_retries or not is_retryable_error(exc):
                raise

            sleep_seconds = INITIAL_RETRY_DELAY_SECONDS * (
                RETRY_BACKOFF_FACTOR**attempt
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

        return "", None, _empty_usage()

    if not response.choices:
        return "", None, _extract_usage(response)

    choice = response.choices[0]
    refined_text = normalize_text(choice.message.content)

    return (
        refined_text.strip(),
        choice.finish_reason,
        _extract_usage(response),
    )


def calculate_length_ratio(
    input_text: str,
    refined_text: str,
) -> Optional[float]:
    """Return refined/input character ratio."""
    if not input_text:
        return None

    return len(refined_text) / len(input_text)


def refine_chunk(
    client: Any,
    deployment: str,
    chunk: str,
) -> Dict[str, Any]:
    """
    Refine one chunk and validate the 100%-140% length requirement.

    One extra request is allowed if the first result violates the length rule.
    """
    cumulative_usage = _empty_usage()
    attempts = 0
    refined_text = ""
    finish_reason: Optional[str] = None
    ratio: Optional[float] = None
    retry_instruction = None

    while attempts <= LENGTH_RETRY_ATTEMPTS:
        refined_text, finish_reason, usage = refine_text(
            client=client,
            deployment=deployment,
            text=chunk,
            extra_system_instruction=retry_instruction,
        )

        _merge_usage(cumulative_usage, usage)

        ratio = calculate_length_ratio(
            input_text=chunk,
            refined_text=refined_text,
        )

        valid_length = ratio is not None and 1.0 <= ratio <= TARGET_MAX_LENGTH_RATIO

        if refined_text and finish_reason != "length" and valid_length:
            return {
                "text": refined_text,
                "finish_reason": finish_reason,
                "status": "refined",
                "length_ratio": ratio,
                "retry_count": attempts,
                "usage": cumulative_usage,
            }

        attempts += 1

        if attempts > LENGTH_RETRY_ATTEMPTS:
            break

        retry_instruction = (
            "The previous rewrite did not satisfy the required length. "
            "Rewrite the same input again while preserving all original "
            "information. The refined output must be at least as long as "
            "the input and no more than 140% of its length. Return only "
            "the refined text."
        )

    if finish_reason == "length":
        status = "incomplete"
    elif not refined_text:
        status = "empty_response"
    else:
        status = "invalid_length"

    return {
        "text": refined_text,
        "finish_reason": finish_reason,
        "status": status,
        "length_ratio": ratio,
        "retry_count": max(0, attempts - 1),
        "usage": cumulative_usage,
    }


def refine_document(
    client: Any,
    deployment: str,
    text: Any,
    max_input_tokens: int,
) -> Dict[str, Any]:
    """Refine a complete document, using chunks only when needed."""
    clean_text = normalize_text(text).strip()

    chunks = split_text_into_chunks(
        text=clean_text,
        max_tokens=max_input_tokens,
        model=deployment,
    )

    refined_chunks: List[str] = []
    chunk_metadata: List[Dict[str, Any]] = []
    cumulative_usage = _empty_usage()
    document_status = "refined"
    finish_reasons: List[str] = []

    for index, chunk in enumerate(chunks):
        result = refine_chunk(
            client=client,
            deployment=deployment,
            chunk=chunk,
        )

        refined_chunks.append(result["text"])

        if result["finish_reason"]:
            finish_reasons.append(result["finish_reason"])

        if result["status"] != "refined":
            document_status = result["status"]

        _merge_usage(cumulative_usage, result["usage"])

        chunk_metadata.append(
            {
                "index": index,
                "input_length": len(chunk),
                "input_tokens": count_tokens(
                    chunk,
                    model=deployment,
                ),
                "refined_length": len(result["text"]),
                "refined_tokens": count_tokens(
                    result["text"],
                    model=deployment,
                ),
                "length_ratio": (
                    round(result["length_ratio"], 4)
                    if result["length_ratio"] is not None
                    else None
                ),
                "finish_reason": result["finish_reason"],
                "status": result["status"],
                "retry_count": result["retry_count"],
            }
        )

    refined_text = "\n\n".join(refined_chunks).strip()

    finish_reason = (
        "stop"
        if finish_reasons and all(reason == "stop" for reason in finish_reasons)
        else (",".join(finish_reasons) if finish_reasons else None)
    )

    return {
        "text": refined_text,
        "status": document_status,
        "finish_reason": finish_reason,
        "was_chunked": len(chunks) > 1,
        "chunk_count": len(chunks),
        "chunks": chunk_metadata,
        "usage": cumulative_usage,
    }


def get_record_id(record: Dict[str, Any]) -> Any:
    """Return a stable identifier for an input record."""
    record_id = record.get("id")

    if record_id is None:
        record_id = record.get("_index")

    return record_id


def get_record_url(record: Dict[str, Any]) -> str:
    """Extract the source URL from a dataset record."""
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
    refined_text: Any,
    status: str,
    refinement_model: Optional[str],
    finish_reason: Optional[str] = None,
    error: Optional[str] = None,
    chunk_count: int = 0,
    chunks: Optional[List[Dict[str, Any]]] = None,
    usage: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Build the JSON-serializable output record."""
    original_text = normalize_text(record.get("text"))
    refined_text = normalize_text(refined_text)

    model_for_counting = refinement_model or "gpt-5.4-mini"
    usage = usage or _empty_usage()

    return {
        "id": get_record_id(record),
        "source_dataset": record.get("_source_dataset"),
        "source_index": record.get("_index"),
        "language": LANGUAGE_CODE,
        "title": record.get("title"),
        "url": get_record_url(record),
        "text_original": original_text,
        "text_refined": refined_text,
        "metadata": record.get("metadata"),
        "refinement_model": refinement_model,
        "original_length": len(original_text),
        "refined_length": len(refined_text),
        "original_tokens": count_tokens(
            original_text,
            model=model_for_counting,
        ),
        "refined_tokens": count_tokens(
            refined_text,
            model=model_for_counting,
        ),
        "chunk_count": chunk_count,
        "chunks": chunks or [],
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "reasoning_tokens": usage.get("reasoning_tokens", 0),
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


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def get_default_output_directory(
    dataset_name: str,
    dry_run: bool,
) -> str:
    """
    Return a stable output directory.

    The --limit value intentionally does not participate in the path, so
    increasing the target later reuses the same shards instead of creating
    duplicate refinements.
    """
    if dry_run:
        return os.path.join(
            "outputs",
            "dry_run",
            dataset_name,
        )

    return os.path.join(
        "outputs",
        dataset_name,
    )


def get_shard_index(
    source_index: int,
    shard_size: int,
) -> int:
    """Return the shard number for a source index."""
    return source_index // shard_size


def get_shard_path(
    output_directory: str,
    shard_index: int,
) -> str:
    """Return the JSONL path for a shard."""
    filename = SHARD_FILENAME_TEMPLATE.format(
        shard_index=shard_index,
    )

    return os.path.join(
        output_directory,
        filename,
    )


def get_state_db_path(output_directory: str) -> str:
    """Return the SQLite checkpoint path."""
    return os.path.join(
        output_directory,
        STATE_DB_FILENAME,
    )


def get_error_log_path(output_directory: str) -> str:
    """Return the JSONL error-history path."""
    return os.path.join(
        output_directory,
        ERROR_LOG_FILENAME,
    )


def emit_records_to_stdout(
    dataset_name: str,
    limit: int,
    start_index: int,
) -> None:
    """
    Emit dataset records as JSONL.

    This mode is used by the parent process to isolate dataset loading in a
    subprocess. It is especially useful for Helsinki, whose streaming loader can
    trigger interpreter-shutdown issues in datasets/pyarrow.
    """
    records = iter_records(
        dataset_name=dataset_name,
        limit=limit,
        start_index=start_index,
        streaming=True,
    )

    for record in records:
        sys.stdout.write(
            json.dumps(
                record,
                ensure_ascii=False,
                default=str,
            )
            + "\n"
        )
        sys.stdout.flush()


def iter_records_from_subprocess(
    dataset_name: str,
    limit: int,
    start_index: int,
):
    """
    Yield dataset records produced by a subprocess.

    The parent process keeps Azure calls, sharding, and SQLite checkpointing.
    The child process only loads and streams dataset rows as JSONL. If the child
    exits abnormally after emitting all requested rows, the parent can still
    finish normally.
    """
    expected_records = max(
        0,
        limit - start_index,
    )

    command = [
        sys.executable,
        "-m",
        "fineweb_edu_es.refine",
        "--dataset",
        dataset_name,
        "--limit",
        str(limit),
        "--start-index",
        str(start_index),
        "--emit-records",
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        bufsize=1,
    )

    emitted_records = 0

    try:
        if process.stdout is None:
            raise RuntimeError("Dataset loader subprocess did not expose stdout.")

        for line in process.stdout:
            stripped_line = line.strip()

            if not stripped_line:
                continue

            try:
                record = json.loads(stripped_line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    "Dataset loader subprocess emitted invalid JSONL."
                ) from exc

            emitted_records += 1
            yield record

    finally:
        if process.stdout is not None:
            process.stdout.close()

        return_code = process.wait()

        if return_code != 0:
            if emitted_records < expected_records:
                raise RuntimeError(
                    "Dataset loader subprocess exited before emitting all "
                    f"requested records. Return code: {return_code}. "
                    f"Emitted: {emitted_records}/{expected_records}."
                )

            print(
                "Warning: dataset loader subprocess exited with non-zero "
                f"status {return_code} after emitting all requested records.",
                file=sys.stderr,
            )


def iter_input_records(
    dataset_name: str,
    limit: int,
    start_index: int,
    streaming: bool = True,
):
    """
    Yield input records for the main pipeline.

    Helsinki is loaded in a subprocess so the parent process can exit normally
    without forcing interpreter termination.
    """
    if dataset_name == "helsinki" and streaming:
        yield from iter_records_from_subprocess(
            dataset_name=dataset_name,
            limit=limit,
            start_index=start_index,
        )
        return

    yield from iter_records(
        dataset_name=dataset_name,
        limit=limit,
        start_index=start_index,
        streaming=streaming,
    )


def initialize_state_db(
    output_directory: str,
) -> sqlite3.Connection:
    """
    Create/open the persistent checkpoint database.

    SQLite keeps resume state compact even when the corpus contains
    millions of documents.
    """
    db_path = get_state_db_path(output_directory)

    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS document_state (
            source_index INTEGER PRIMARY KEY,
            status TEXT NOT NULL,
            shard_index INTEGER,
            attempts INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            updated_at TEXT NOT NULL
        )
        """)

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_document_state_status
        ON document_state(status)
        """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS pipeline_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        )
        """)

    connection.commit()

    return connection


def get_meta_value(
    connection: sqlite3.Connection,
    key: str,
) -> Optional[str]:
    """Return one persisted pipeline metadata value."""
    row = connection.execute(
        """
        SELECT value
        FROM pipeline_meta
        WHERE key = ?
        """,
        (key,),
    ).fetchone()

    if row is None:
        return None

    return str(row[0])


def set_meta_value(
    connection: sqlite3.Connection,
    key: str,
    value: str,
) -> None:
    """Persist one pipeline metadata value."""
    connection.execute(
        """
        INSERT INTO pipeline_meta(key, value)
        VALUES (?, ?)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value
        """,
        (
            key,
            value,
        ),
    )
    connection.commit()


def validate_or_store_pipeline_metadata(
    connection: sqlite3.Connection,
    dataset_name: str,
    shard_size: int,
    dry_run: bool,
) -> None:
    """
    Prevent incompatible shard layouts from being mixed accidentally.

    Changing shard_size for an existing output directory would map the same
    source index to a different part file, so it requires --overwrite.
    """
    expected = {
        "dataset": dataset_name,
        "shard_size": str(shard_size),
        "dry_run": "1" if dry_run else "0",
    }

    for key, expected_value in expected.items():
        current_value = get_meta_value(
            connection,
            key,
        )

        if current_value is None:
            set_meta_value(
                connection,
                key,
                expected_value,
            )
            continue

        if current_value != expected_value:
            raise RuntimeError(
                "Existing output metadata is incompatible: "
                f"{key}={current_value!r}, "
                f"requested={expected_value!r}. "
                "Use --overwrite to start a new output."
            )


def state_db_is_empty(
    connection: sqlite3.Connection,
) -> bool:
    """Return True when no document checkpoints exist yet."""
    row = connection.execute("""
        SELECT 1
        FROM document_state
        LIMIT 1
        """).fetchone()

    return row is None


def get_document_status(
    connection: sqlite3.Connection,
    source_index: int,
) -> Optional[str]:
    """Return the last known status for one source document."""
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

    return str(row[0])


def mark_document_state(
    connection: sqlite3.Connection,
    source_index: int,
    status: str,
    shard_index: int,
    error: Optional[str] = None,
    increment_attempt: bool = True,
) -> None:
    """
    Persist the latest state for one source document.

    Successful documents are written to their shard before this function is
    called. If the process dies in the tiny window between those two actions,
    the existing shard is reconciled on the next run.
    """
    increment_value = 1 if increment_attempt else 0

    connection.execute(
        """
        INSERT INTO document_state (
            source_index,
            status,
            shard_index,
            attempts,
            error,
            updated_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(source_index) DO UPDATE SET
            status = excluded.status,
            shard_index = excluded.shard_index,
            attempts = document_state.attempts + ?,
            error = excluded.error,
            updated_at = excluded.updated_at
        """,
        (
            source_index,
            status,
            shard_index,
            increment_value,
            error,
            utc_now_iso(),
            increment_value,
        ),
    )

    connection.commit()


def load_shard_records(
    shard_path: str,
) -> Dict[int, str]:
    """
    Return source_index -> status for records already present in one shard.

    At the default size this mapping contains at most about 10,000 entries,
    keeping resume memory bounded.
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
                record = json.loads(stripped_line)
            except json.JSONDecodeError:
                print(
                    "Warning: invalid JSON at line "
                    f"{line_number} of {shard_path}. "
                    "The line will be ignored."
                )
                continue

            source_index = record.get("source_index")
            status = str(record.get("status") or "refined")

            if isinstance(source_index, int):
                records[source_index] = status

    return records


def reconcile_shard_with_state(
    connection: sqlite3.Connection,
    shard_path: str,
    shard_index: int,
) -> Set[int]:
    """
    Reconcile one shard with SQLite state and return indexes already stored.

    If a JSONL row reached disk but Python died before updating SQLite, this
    restores the checkpoint without calling Azure again.
    """
    shard_records = load_shard_records(shard_path)

    if not shard_records:
        return set()

    now = utc_now_iso()

    connection.executemany(
        """
        INSERT INTO document_state (
            source_index,
            status,
            shard_index,
            attempts,
            error,
            updated_at
        )
        VALUES (?, ?, ?, 0, NULL, ?)
        ON CONFLICT(source_index) DO UPDATE SET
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
            for source_index, status in shard_records.items()
        ],
    )

    connection.commit()

    return set(shard_records.keys())


def rebuild_state_from_existing_shards(
    connection: sqlite3.Connection,
    output_directory: str,
) -> None:
    """
    Rebuild checkpoint information from existing part-*.jsonl files.

    This is mainly useful when upgrading from an output directory that
    already contains shards but does not yet have checkpoint rows.
    """
    pattern = os.path.join(
        output_directory,
        "part-*.jsonl",
    )

    for shard_path in sorted(glob(pattern)):
        stem = Path(shard_path).stem

        try:
            shard_index = int(stem.split("-")[-1])
        except ValueError:
            continue

        reconcile_shard_with_state(
            connection=connection,
            shard_path=shard_path,
            shard_index=shard_index,
        )


def get_resume_start_index(
    connection: sqlite3.Connection,
    target_limit: int,
) -> int:
    """
    Return the earliest index that may still need work.

    If a previous run contains failed documents, resume starts at the first
    failure. Otherwise it starts after the highest attempted source index.
    """
    pending_row = connection.execute(
        """
        SELECT MIN(source_index)
        FROM document_state
        WHERE source_index < ?
          AND status NOT IN ('refined', 'skipped_empty')
        """,
        (target_limit,),
    ).fetchone()

    if pending_row is not None and pending_row[0] is not None:
        return int(pending_row[0])

    max_row = connection.execute(
        """
        SELECT MAX(source_index)
        FROM document_state
        WHERE source_index < ?
        """,
        (target_limit,),
    ).fetchone()

    if max_row is None or max_row[0] is None:
        return 0

    return min(
        int(max_row[0]) + 1,
        target_limit,
    )


def count_terminal_documents(
    connection: sqlite3.Connection,
    target_limit: int,
) -> int:
    """Count completed documents below the requested target."""
    row = connection.execute(
        """
        SELECT COUNT(*)
        FROM document_state
        WHERE source_index < ?
          AND status IN ('refined', 'skipped_empty')
        """,
        (target_limit,),
    ).fetchone()

    return int(row[0] if row else 0)


def get_status_counts(
    connection: sqlite3.Connection,
    target_limit: int,
) -> Dict[str, int]:
    """Return checkpoint counts grouped by status."""
    rows = connection.execute(
        """
        SELECT status, COUNT(*)
        FROM document_state
        WHERE source_index < ?
        GROUP BY status
        """,
        (target_limit,),
    ).fetchall()

    return {str(status): int(count) for status, count in rows}


def append_error_record(
    error_log_path: str,
    record: Dict[str, Any],
) -> None:
    """Append a failed attempt to the persistent error-history JSONL."""
    with open(
        error_log_path,
        "a",
        encoding="utf-8",
    ) as error_file:
        write_jsonl_record(
            error_file,
            record,
        )


def append_shard_record(
    shard_path: str,
    record: Dict[str, Any],
) -> None:
    """
    Append one successful document to its shard and force it to disk.

    fsync is intentionally used here because avoiding duplicate Azure work
    after a machine/process failure is more important than maximizing raw
    local-file throughput.
    """
    with open(
        shard_path,
        "a",
        encoding="utf-8",
    ) as shard_file:
        write_jsonl_record(
            shard_file,
            record,
        )
        os.fsync(shard_file.fileno())


def clear_output_directory(
    output_directory: str,
) -> None:
    """Delete previous pipeline output only when --overwrite is explicit."""
    if os.path.isdir(output_directory):
        shutil.rmtree(output_directory)

    os.makedirs(
        output_directory,
        exist_ok=True,
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=("Refine Spanish FineWeb-Edu documents " "using Azure OpenAI.")
    )

    parser.add_argument(
        "--dataset",
        choices=[
            "tokenhaven",
            "helsinki",
        ],
        required=True,
        help="Dataset to process.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help=(
            "Target number of source documents, counted from index 0. "
            "Increasing this value in a later run reuses existing output."
        ),
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Directory where shard files and checkpoint state are stored. "
            "Default: outputs/<dataset>."
        ),
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Build chunk metadata without calling Azure OpenAI. "
            "Dry-run output is isolated under outputs/dry_run/."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Delete existing output for this dataset and start again. "
            "Without this flag, resume is automatic."
        ),
    )

    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Seconds to wait between attempted documents.",
    )

    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=DEFAULT_MAX_INPUT_TOKENS,
        help=(
            "Maximum document tokens per Azure request. Longer "
            "documents are split into natural chunks without "
            "discarding content."
        ),
    )

    parser.add_argument(
        "--shard-size",
        type=int,
        default=DEFAULT_SHARD_SIZE,
        help=(
            "Maximum number of source indexes represented by one "
            "output shard. Default: 10000."
        ),
    )

    parser.add_argument(
        "--emit-records",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help=argparse.SUPPRESS,
    )

    return parser.parse_args()


def validate_args(
    args: argparse.Namespace,
) -> None:
    """Validate command-line argument values."""
    if args.limit <= 0:
        raise ValueError("--limit must be greater than zero.")

    if args.start_index < 0:
        raise ValueError("--start-index cannot be negative.")

    if args.sleep_seconds < 0:
        raise ValueError("--sleep-seconds cannot be negative.")

    if args.max_input_tokens <= 0:
        raise ValueError("--max-input-tokens must be greater than zero.")

    if args.shard_size <= 0:
        raise ValueError("--shard-size must be greater than zero.")


def main() -> None:
    """Execute the document-refinement pipeline."""
    args = parse_args()
    validate_args(args)

    if args.emit_records:
        emit_records_to_stdout(
            dataset_name=args.dataset,
            limit=args.limit,
            start_index=args.start_index,
        )
        return

    output_directory = args.output_dir or get_default_output_directory(
        dataset_name=args.dataset,
        dry_run=args.dry_run,
    )

    if args.overwrite:
        clear_output_directory(output_directory)
    else:
        os.makedirs(
            output_directory,
            exist_ok=True,
        )

    connection = initialize_state_db(output_directory)

    try:
        validate_or_store_pipeline_metadata(
            connection=connection,
            dataset_name=args.dataset,
            shard_size=args.shard_size,
            dry_run=args.dry_run,
        )

        # Full shard scanning is only needed once when adopting an existing
        # shard directory without checkpoint rows. Normal resumes reconcile
        # only the shard currently being processed.
        if state_db_is_empty(connection):
            rebuild_state_from_existing_shards(
                connection=connection,
                output_directory=output_directory,
            )

        existing_at_start = count_terminal_documents(
            connection=connection,
            target_limit=args.limit,
        )

        resume_start_index = get_resume_start_index(
            connection=connection,
            target_limit=args.limit,
        )

        if existing_at_start > 0:
            print("Existing refined/skipped documents: " f"{existing_at_start}")

        if resume_start_index >= args.limit:
            print("The requested target is already complete.")

            status_counts = get_status_counts(
                connection=connection,
                target_limit=args.limit,
            )

            refined_total = status_counts.get(
                "refined",
                0,
            )

            pending_errors = sum(
                status_counts.get(status, 0)
                for status in (
                    "error",
                    "incomplete",
                    "empty_response",
                )
            )

            invalid_length_total = status_counts.get(
                "invalid_length",
                0,
            )

            print()
            print("Processing finished")
            print("-------------------")
            print(f"Target:                 {args.limit}")
            print(f"Already existing:       {existing_at_start}")
            print("Processed this run:      0")
            print(f"Refined:                {refined_total}")
            print(f"Pending errors:          {pending_errors}")
            print(f"Invalid length:          {invalid_length_total}")
            print(f"Output directory: {output_directory}")
            return

        client = None
        deployment = None

        if not args.dry_run:
            client = create_azure_client()
            deployment = get_deployment_name()

        # Helsinki records are loaded through iter_input_records() so that
        # dataset loading can be isolated in a subprocess when needed.
        records = iter_input_records(
            dataset_name=args.dataset,
            limit=args.limit,
            start_index=resume_start_index,
            streaming=True,
        )

        error_log_path = get_error_log_path(output_directory)

        processed_this_run = 0

        current_shard_index: Optional[int] = None
        current_shard_path: Optional[str] = None
        current_shard_indexes: Set[int] = set()

        progress = tqdm(
            records,
            total=max(
                0,
                args.limit - resume_start_index,
            ),
            desc=f"Refining {args.dataset}",
        )

        for record in progress:
            source_index = record.get("_index")

            if not isinstance(
                source_index,
                int,
            ):
                continue

            shard_index = get_shard_index(
                source_index=source_index,
                shard_size=args.shard_size,
            )

            if shard_index != current_shard_index:
                current_shard_index = shard_index
                current_shard_path = get_shard_path(
                    output_directory=output_directory,
                    shard_index=shard_index,
                )

                current_shard_indexes = reconcile_shard_with_state(
                    connection=connection,
                    shard_path=current_shard_path,
                    shard_index=shard_index,
                )

            if source_index in current_shard_indexes:
                continue

            current_status = get_document_status(
                connection=connection,
                source_index=source_index,
            )

            if current_status in TERMINAL_STATUSES:
                continue

            processed_this_run += 1

            original_text = normalize_text(record.get("text")).strip()

            if not original_text:
                output_record = build_output_record(
                    record=record,
                    refined_text="",
                    status="skipped_empty",
                    refinement_model=deployment,
                    error="Original text is empty.",
                )

                append_shard_record(
                    shard_path=current_shard_path,
                    record=output_record,
                )

                current_shard_indexes.add(source_index)

                mark_document_state(
                    connection=connection,
                    source_index=source_index,
                    status="skipped_empty",
                    shard_index=shard_index,
                    error=None,
                )

                continue

            model_for_counting = deployment or "gpt-5.4-mini"

            chunks = split_text_into_chunks(
                text=original_text,
                max_tokens=args.max_input_tokens,
                model=model_for_counting,
            )

            if args.dry_run:
                chunk_metadata = [
                    {
                        "index": index,
                        "input_length": len(chunk),
                        "input_tokens": count_tokens(
                            chunk,
                            model=model_for_counting,
                        ),
                    }
                    for index, chunk in enumerate(chunks)
                ]

                output_record = build_output_record(
                    record=record,
                    refined_text="",
                    status="dry_run",
                    refinement_model=None,
                    error="Azure OpenAI call skipped.",
                    chunk_count=len(chunks),
                    chunks=chunk_metadata,
                )

                append_shard_record(
                    shard_path=current_shard_path,
                    record=output_record,
                )

                current_shard_indexes.add(source_index)

                mark_document_state(
                    connection=connection,
                    source_index=source_index,
                    status="dry_run",
                    shard_index=shard_index,
                    error=None,
                )

                continue

            try:
                document_result = refine_document(
                    client=client,
                    deployment=deployment,
                    text=original_text,
                    max_input_tokens=args.max_input_tokens,
                )

                output_record = build_output_record(
                    record=record,
                    refined_text=document_result["text"],
                    status=document_result["status"],
                    refinement_model=deployment,
                    finish_reason=document_result["finish_reason"],
                    chunk_count=document_result["chunk_count"],
                    chunks=document_result["chunks"],
                    usage=document_result["usage"],
                )

            except Exception as exc:
                output_record = build_output_record(
                    record=record,
                    refined_text="",
                    status="error",
                    refinement_model=deployment,
                    error=str(exc),
                    chunk_count=len(chunks),
                )

            output_status = output_record["status"]

            if output_status == "refined":
                append_shard_record(
                    shard_path=current_shard_path,
                    record=output_record,
                )

                current_shard_indexes.add(source_index)

                mark_document_state(
                    connection=connection,
                    source_index=source_index,
                    status="refined",
                    shard_index=shard_index,
                    error=None,
                )

            else:
                # Failed attempts are kept out of the successful shard so that
                # retrying them never creates duplicate corpus rows.
                error_record = dict(output_record)
                error_record["attempted_at"] = utc_now_iso()

                append_error_record(
                    error_log_path=error_log_path,
                    record=error_record,
                )

                mark_document_state(
                    connection=connection,
                    source_index=source_index,
                    status=output_status,
                    shard_index=shard_index,
                    error=output_record.get("error"),
                )

            if args.sleep_seconds > 0:
                time.sleep(args.sleep_seconds)

        status_counts = get_status_counts(
            connection=connection,
            target_limit=args.limit,
        )

        refined_total = status_counts.get(
            "refined",
            0,
        )

        pending_errors = sum(
            status_counts.get(status, 0)
            for status in (
                "error",
                "incomplete",
                "empty_response",
            )
        )

        invalid_length_total = status_counts.get(
            "invalid_length",
            0,
        )

        print()
        print("Processing finished")
        print("-------------------")
        print(f"Target:                 {args.limit}")
        print(f"Already existing:       {existing_at_start}")
        print(f"Processed this run:      {processed_this_run}")
        print(f"Refined:                {refined_total}")
        print(f"Pending errors:          {pending_errors}")
        print(f"Invalid length:          {invalid_length_total}")
        print(f"Output directory: {output_directory}")

    finally:
        connection.close()


if __name__ == "__main__":
    main()