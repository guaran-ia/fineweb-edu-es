import argparse
import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional

from datasketch import MinHash, MinHashLSH
from tqdm import tqdm


DEFAULT_SHINGLE_SIZE = 5
DEFAULT_NUM_PERM = 128
DEFAULT_THRESHOLD = 0.8


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def ensure_parent_dir(path: str) -> None:
    parent_dir = os.path.dirname(path)

    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def canonicalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text, flags=re.UNICODE)
    return text.strip()


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text, flags=re.UNICODE)


def get_shingles(text: str, size: int = DEFAULT_SHINGLE_SIZE) -> set[str]:
    tokens = tokenize(text)

    if not tokens:
        return set()

    if len(tokens) < size:
        return {" ".join(tokens)}

    return {
        " ".join(tokens[i : i + size])
        for i in range(len(tokens) - size + 1)
    }


def compute_minhash(
    text: str,
    num_perm: int = DEFAULT_NUM_PERM,
    shingle_size: int = DEFAULT_SHINGLE_SIZE,
) -> tuple[MinHash, set[str]]:
    canonical_text = canonicalize_text(text)
    shingles = get_shingles(canonical_text, shingle_size)

    minhash = MinHash(num_perm=num_perm)

    for shingle in shingles:
        minhash.update(shingle.encode("utf-8"))

    return minhash, shingles


def jaccard_similarity(shingles_a: set[str], shingles_b: set[str]) -> float:
    union = shingles_a | shingles_b

    if not union:
        return 0.0

    return len(shingles_a & shingles_b) / len(union)


def get_record_id(record: Dict[str, Any], fallback_index: int) -> str:
    record_id = record.get("id")

    if record_id:
        return normalize_text(record_id)

    dataset = normalize_text(record.get("source_dataset")).strip() or "doc"
    source_index = record.get("source_index")

    if source_index is not None:
        return f"{dataset}_{source_index}"

    return f"{dataset}_{fallback_index}"


def deduplicate_jsonl(
    input_path: str,
    output_path: str,
    duplicates_path: str,
    text_field: str,
    threshold: float,
    num_perm: int,
    shingle_size: int,
) -> None:
    ensure_parent_dir(output_path)
    ensure_parent_dir(duplicates_path)

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)

    kept_shingles: Dict[str, set[str]] = {}

    total = 0
    kept = 0
    duplicates = 0
    empty_text = 0

    duplicate_rows = []

    with open(input_path, "r", encoding="utf-8") as input_file, open(
        output_path, "w", encoding="utf-8"
    ) as output_file:
        for index, line in enumerate(tqdm(input_file, desc="Deduplicating")):
            if not line.strip():
                continue

            total += 1
            record = json.loads(line)

            text = normalize_text(record.get(text_field)).strip()

            if not text:
                empty_text += 1
                record.setdefault("duplicate", {})
                record["duplicate"]["minhash"] = {
                    "has_duplicate": False,
                    "duplicate_of": None,
                    "similarity": None,
                    "reason": "empty_text",
                }
                output_file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )
                kept += 1
                continue

            record_id = get_record_id(record, index)
            minhash, shingles = compute_minhash(
                text=text,
                num_perm=num_perm,
                shingle_size=shingle_size,
            )

            candidate_ids = lsh.query(minhash)

            duplicate_of: Optional[str] = None
            duplicate_similarity: Optional[float] = None

            for candidate_id in candidate_ids:
                similarity = jaccard_similarity(
                    shingles,
                    kept_shingles[candidate_id],
                )

                if similarity >= threshold:
                    duplicate_of = candidate_id
                    duplicate_similarity = similarity
                    break

            record.setdefault("duplicate", {})

            if duplicate_of is not None:
                duplicates += 1
                record["duplicate"]["minhash"] = {
                    "has_duplicate": True,
                    "duplicate_of": duplicate_of,
                    "similarity": duplicate_similarity,
                    "threshold": threshold,
                    "shingle_size": shingle_size,
                    "num_perm": num_perm,
                }

                duplicate_rows.append(
                    {
                        "id": record_id,
                        "duplicate_of": duplicate_of,
                        "similarity": duplicate_similarity,
                    }
                )

                continue

            record["duplicate"]["minhash"] = {
                "has_duplicate": False,
                "duplicate_of": None,
                "similarity": None,
                "threshold": threshold,
                "shingle_size": shingle_size,
                "num_perm": num_perm,
            }

            lsh.insert(record_id, minhash, check_duplication=False)
            kept_shingles[record_id] = shingles

            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    with open(duplicates_path, "w", encoding="utf-8") as duplicates_file:
        for row in duplicate_rows:
            duplicates_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "input_path": input_path,
        "output_path": output_path,
        "duplicates_path": duplicates_path,
        "text_field": text_field,
        "total_records": total,
        "kept_records": kept,
        "duplicate_records": duplicates,
        "empty_text_records": empty_text,
        "similarity_threshold": threshold,
        "num_perm": num_perm,
        "shingle_size": shingle_size,
    }

    report_path = os.path.splitext(duplicates_path)[0] + "_report.json"

    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2, ensure_ascii=False)

    print("Deduplication finished")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deduplicate JSONL records using MinHash + LSH."
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--duplicates-output", required=True)
    parser.add_argument("--text-field", default="text_original")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--num-perm", type=int, default=DEFAULT_NUM_PERM)
    parser.add_argument("--shingle-size", type=int, default=DEFAULT_SHINGLE_SIZE)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    deduplicate_jsonl(
        input_path=args.input,
        output_path=args.output,
        duplicates_path=args.duplicates_output,
        text_field=args.text_field,
        threshold=args.threshold,
        num_perm=args.num_perm,
        shingle_size=args.shingle_size,
    )


if __name__ == "__main__":
    main()