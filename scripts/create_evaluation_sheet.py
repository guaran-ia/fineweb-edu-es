import csv
import json
import os
import sys
from typing import Any, Dict, Optional

from datasets import load_dataset


OUTPUT_PATH = "outputs/evaluation_sample_original_translated.csv"
SAMPLE_SIZE = 50
MAX_HELSINKI_RECORDS = 20000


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


def get_url(row: Dict[str, Any]) -> str:
    metadata = parse_metadata(row.get("metadata"))
    return str(metadata.get("url", "") or "")


def load_translated_dataset(name: str, config: Optional[str]):
    if config:
        return load_dataset(name, config, split="train", streaming=True)

    return load_dataset(name, split="train", streaming=True)


def collect_translated_records() -> Dict[str, Dict[str, Dict[str, Any]]]:
    translated_by_dataset = {
        "tokenhaven": {},
        "helsinki": {},
    }

    print("Loading TokenHaven translated records...", flush=True)

    tokenhaven = load_translated_dataset(
        "TokenHaven/FineWeb-Edu-Spanish",
        None,
    )

    for index, row in enumerate(tokenhaven):
        url = get_url(row)
        text = str(row.get("text", "") or "").strip()

        if url and text:
            translated_by_dataset["tokenhaven"][url] = {
                "dataset": "tokenhaven",
                "source_index": index,
                "id": row.get("id", ""),
                "url": url,
                "title": row.get("title", ""),
                "texto_traducido": text,
            }

    print(
        f"TokenHaven URLs loaded: {len(translated_by_dataset['tokenhaven'])}",
        flush=True,
    )

    print("Loading Helsinki translated records...", flush=True)

    helsinki = load_translated_dataset(
        "Helsinki-NLP/fineweb-edu-translated",
        "spa",
    )

    for index, row in enumerate(helsinki):
        if index >= MAX_HELSINKI_RECORDS:
            break

        url = get_url(row)
        text = str(row.get("text", "") or "").strip()

        if url and text:
            translated_by_dataset["helsinki"][url] = {
                "dataset": "helsinki",
                "source_index": index,
                "id": row.get("id", ""),
                "url": url,
                "title": row.get("title", ""),
                "texto_traducido": text,
            }

    print(
        f"Helsinki URLs loaded: {len(translated_by_dataset['helsinki'])}",
        flush=True,
    )

    return translated_by_dataset


def write_rows(rows):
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
    translated_by_dataset = collect_translated_records()

    found_counts = {
        "tokenhaven": 0,
        "helsinki": 0,
    }

    rows = []

    print("Scanning FineWeb-Edu original dataset...", flush=True)

    original_dataset = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        split="train",
        streaming=True,
    )

    for original_index, original in enumerate(original_dataset):
        original_url = original.get("url")

        if not original_url:
            continue

        for dataset_name in ["tokenhaven", "helsinki"]:
            if found_counts[dataset_name] >= SAMPLE_SIZE:
                continue

            translated = translated_by_dataset[dataset_name].get(original_url)

            if translated is None:
                continue

            rows.append(
                {
                    "dataset": translated["dataset"],
                    "source_index": translated["source_index"],
                    "id": translated["id"],
                    "url": translated["url"],
                    "title": translated["title"],
                    "texto_original": original.get("text", ""),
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
                f"Found {dataset_name}: {found_counts[dataset_name]}/{SAMPLE_SIZE}",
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

    sys.stdout.flush()
    sys.stderr.flush()

    os._exit(0)


if __name__ == "__main__":
    main()