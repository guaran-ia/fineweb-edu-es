import csv
import json
import os
import random
import sys
import subprocess
from typing import Any, Dict, List, Optional

from datasets import load_dataset


OUTPUT_PATH = "outputs/evaluation_sample_original_translated.csv"
SAMPLE_SIZE = 50
RESERVOIR_MULTIPLIER = 4
MAX_HELSINKI_RECORDS = 20000
RANDOM_SEED = 42


def parse_metadata(metadata: Any) -> Dict[str, Any]:
    if metadata is None:
        return {}

    if isinstance(metadata, dict):
        return metadata

    if isinstance(metadata, str):
        try:
            return json.loads(metadata)
        except json.JSONDecodeError:
            return {}

    return {}


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def get_url(row: Dict[str, Any]) -> str:
    url = normalize_text(row.get("url")).strip()

    if url:
        return url

    metadata = parse_metadata(row.get("metadata"))
    return normalize_text(metadata.get("url")).strip()


def load_translated_dataset(name: str, config: Optional[str]):
    if config:
        return load_dataset(name, config, split="train", streaming=True)

    return load_dataset(name, split="train", streaming=True)


def build_translated_candidate(
    dataset_name: str,
    index: int,
    row: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    url = get_url(row)
    text = normalize_text(row.get("text")).strip()

    if not url or not text:
        return None

    return {
        "dataset": dataset_name,
        "source_index": index,
        "id": row.get("id", ""),
        "url": url,
        "title": row.get("title", ""),
        "texto_traducido": text,
    }


def reservoir_add(
    reservoir: List[Dict[str, Any]],
    candidate: Dict[str, Any],
    seen_count: int,
    reservoir_size: int,
) -> None:
    if len(reservoir) < reservoir_size:
        reservoir.append(candidate)
        return

    replacement_index = random.randint(0, seen_count - 1)

    if replacement_index < reservoir_size:
        reservoir[replacement_index] = candidate


def sample_translated_records(
    dataset_name: str,
    hf_name: str,
    config: Optional[str],
    max_records: Optional[int] = None,
) -> List[Dict[str, Any]]:
    reservoir_size = SAMPLE_SIZE * RESERVOIR_MULTIPLIER
    reservoir: List[Dict[str, Any]] = []
    valid_seen_count = 0

    print(f"Sampling {dataset_name} translated records...", flush=True)

    dataset = load_translated_dataset(hf_name, config)

    for index, row in enumerate(dataset):
        if max_records is not None and index >= max_records:
            break

        candidate = build_translated_candidate(
            dataset_name=dataset_name,
            index=index,
            row=row,
        )

        if candidate is None:
            continue

        valid_seen_count += 1

        reservoir_add(
            reservoir=reservoir,
            candidate=candidate,
            seen_count=valid_seen_count,
            reservoir_size=reservoir_size,
        )

    print(
        f"{dataset_name} valid records seen: {valid_seen_count}. "
        f"Candidates kept in memory: {len(reservoir)}",
        flush=True,
    )

    return reservoir


def collect_translated_candidates() -> Dict[str, Dict[str, Dict[str, Any]]]:
    tokenhaven_candidates = sample_translated_records(
        dataset_name="tokenhaven",
        hf_name="TokenHaven/FineWeb-Edu-Spanish",
        config=None,
    )

    helsinki_candidates = sample_translated_records(
        dataset_name="helsinki",
        hf_name="Helsinki-NLP/fineweb-edu-translated",
        config="spa",
        max_records=MAX_HELSINKI_RECORDS,
    )

    translated_by_dataset = {
        "tokenhaven": {
            candidate["url"]: candidate
            for candidate in tokenhaven_candidates
        },
        "helsinki": {
            candidate["url"]: candidate
            for candidate in helsinki_candidates
        },
    }

    return translated_by_dataset


def write_rows(rows: List[Dict[str, Any]]) -> None:
    os.makedirs("outputs", exist_ok=True)

    fieldnames = [
        "dataset",
        "source_index",
        "id",
        "url",
        "title",
        "texto_original",
        "texto_traducido",
        "fluidez",
        "precision",
        "promedio",
        "observacion",
        "original_found",
    ]

    with open(OUTPUT_PATH, "w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    random.seed(RANDOM_SEED)

    translated_by_dataset = collect_translated_candidates()

    found_counts = {
        "tokenhaven": 0,
        "helsinki": 0,
    }

    rows: List[Dict[str, Any]] = []

    print("Scanning FineWeb-Edu original dataset...", flush=True)

    original_dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        split="train",
        streaming=True,
    )

    for original_index, original in enumerate(original_dataset):
        original_url = normalize_text(original.get("url")).strip()

        if not original_url:
            continue

        for dataset_name in ["tokenhaven", "helsinki"]:
            if found_counts[dataset_name] >= SAMPLE_SIZE:
                continue

            translated = translated_by_dataset[dataset_name].pop(
                original_url,
                None,
            )

            if translated is None:
                continue

            rows.append(
                {
                    "dataset": translated["dataset"],
                    "source_index": translated["source_index"],
                    "id": translated["id"],
                    "url": translated["url"],
                    "title": translated["title"],
                    "texto_original": normalize_text(original.get("text")),
                    "texto_traducido": translated["texto_traducido"],
                    "fluidez": "",
                    "precision": "",
                    "promedio": "",
                    "observacion": "",
                    "original_found": True,
                }
            )

            found_counts[dataset_name] += 1

            print(
                f"Found {dataset_name}: "
                f"{found_counts[dataset_name]}/{SAMPLE_SIZE}",
                flush=True,
            )

            write_rows(rows)

        if (
            found_counts["tokenhaven"] >= SAMPLE_SIZE
            and found_counts["helsinki"] >= SAMPLE_SIZE
        ):
            break

        if original_index > 0 and original_index % 50000 == 0:
            print(
                f"Scanned {original_index} original records...",
                flush=True,
            )
            print(f"Current counts: {found_counts}", flush=True)
            write_rows(rows)

    write_rows(rows)

    print(f"Saved evaluation sheet to {OUTPUT_PATH}", flush=True)
    print(f"Final counts: {found_counts}", flush=True)

SUBPROCESS_ENV_VAR = "FINEWEB_EDU_ES_EVALUATION_SHEET_CHILD"


def run_main_in_subprocess() -> int:
    env = os.environ.copy()
    env[SUBPROCESS_ENV_VAR] = "1"

    command = [
        sys.executable,
        "-m",
        "fineweb_edu_es.create_evaluation_sheet",
    ]

    completed = subprocess.run(command, env=env, check=False)
    return completed.returncode


if __name__ == "__main__":
    if os.environ.get(SUBPROCESS_ENV_VAR) == "1":
        main()
    else:
        raise SystemExit(run_main_in_subprocess())