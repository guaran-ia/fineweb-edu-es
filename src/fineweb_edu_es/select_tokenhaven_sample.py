import argparse
import json
import random
from datetime import date, datetime
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set, Tuple

from datasketch import MinHash, MinHashLSH
from datasets import load_dataset


DATASET_NAME = "TokenHaven/FineWeb-Edu-Spanish"
DEFAULT_SOURCE_LIMIT = 800
DEFAULT_TARGET_SIZE = 100
DEFAULT_SEED = 42

MINHASH_THRESHOLD = 0.8
MINHASH_NUM_PERM = 128
SHINGLE_SIZE = 5


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return str(text).strip()


def get_topic(record: Dict[str, Any]) -> str:
    metadata = record.get("metadata") or {}
    topic = metadata.get("wo_topic_label")
    return normalize_text(topic) or "SIN_TEMA"


def tokenize(text: str) -> List[str]:
    return normalize_text(text).lower().split()


def build_shingles(text: str, size: int = SHINGLE_SIZE) -> Set[str]:
    tokens = tokenize(text)

    if not tokens:
        return set()

    if len(tokens) < size:
        return {" ".join(tokens)}

    return {
        " ".join(tokens[i : i + size])
        for i in range(len(tokens) - size + 1)
    }


def build_minhash(
    shingles: Set[str],
    num_perm: int = MINHASH_NUM_PERM,
) -> MinHash:
    minhash = MinHash(num_perm=num_perm)

    for shingle in sorted(shingles):
        minhash.update(shingle.encode("utf-8"))

    return minhash


def jaccard_similarity(
    left: Set[str],
    right: Set[str],
) -> float:
    if not left and not right:
        return 1.0

    union = left | right
    if not union:
        return 1.0

    return len(left & right) / len(union)


def calculate_proportional_quotas(
    topic_counts: Counter,
    target_size: int,
    rng: random.Random,
) -> Dict[str, int]:
    """
    Allocate target_size proportionally using the largest-remainder method.

    Integer arithmetic is used so equal fractional remainders are detected
    exactly. Topics tied on the same remainder are shuffled with the seeded
    RNG before the remaining slots are assigned.
    """
    total = sum(topic_counts.values())

    if target_size > total:
        raise ValueError(
            f"target_size={target_size} is larger than the "
            f"available source size={total}."
        )

    quotas: Dict[str, int] = {}
    remainders: Dict[str, int] = {}

    for topic, count in topic_counts.items():
        numerator = count * target_size
        quotient, remainder = divmod(numerator, total)

        quotas[topic] = quotient
        remainders[topic] = remainder

    remaining = target_size - sum(quotas.values())

    # Shuffle first. Python's sort is stable, so topics with the same exact
    # remainder keep this seeded-random order instead of being resolved by
    # their names.
    ranked_topics = list(topic_counts.keys())
    rng.shuffle(ranked_topics)
    ranked_topics.sort(
        key=lambda topic: remainders[topic],
        reverse=True,
    )

    for topic in ranked_topics[:remaining]:
        quotas[topic] += 1

    return quotas


def json_default(value: Any) -> str:
    """Convert datetime/date values from dataset metadata to JSON strings."""
    if isinstance(value, (datetime, date)):
        return value.isoformat()

    raise TypeError(
        f"Object of type {value.__class__.__name__} "
        "is not JSON serializable"
    )


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                record,
                ensure_ascii=False,
                default=json_default,
            )
            + "\n"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a proportional random sample from TokenHaven "
            "FineWeb-Edu Spanish, with global MinHash duplicate checking."
        )
    )

    parser.add_argument(
        "--source-limit",
        type=int,
        default=DEFAULT_SOURCE_LIMIT,
        help=(
            "How many source documents to read for the test. "
            "Default: 800."
        ),
    )

    parser.add_argument(
        "--target-size",
        type=int,
        default=DEFAULT_TARGET_SIZE,
        help=(
            "Number of documents to select proportionally. "
            "Default: 100."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--output",
        default="outputs/tokenhaven_proportional_sample.jsonl",
    )

    parser.add_argument(
        "--rejected-output",
        default="outputs/tokenhaven_proportional_rejected.jsonl",
    )

    parser.add_argument(
        "--report",
        default="outputs/tokenhaven_proportional_report.json",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.source_limit <= 0:
        raise ValueError("--source-limit must be greater than 0.")

    if args.target_size <= 0:
        raise ValueError("--target-size must be greater than 0.")

    rng = random.Random(args.seed)

    print(f"Dataset: {DATASET_NAME}")
    print(f"Reading first {args.source_limit:,} source documents...")

    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True,
    )

    records: List[Dict[str, Any]] = []

    for index, record in enumerate(dataset):
        if index >= args.source_limit:
            break

        copied = dict(record)
        copied["_source_index"] = index
        records.append(copied)

    if not records:
        raise RuntimeError("No source documents were loaded.")

    if args.target_size > len(records):
        raise ValueError(
            f"Requested {args.target_size:,} documents but only "
            f"{len(records):,} were loaded."
        )

    topic_counts = Counter(
        get_topic(record)
        for record in records
    )

    quotas = calculate_proportional_quotas(
        topic_counts=topic_counts,
        target_size=args.target_size,
        rng=rng,
    )

    records_by_topic: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for record in records:
        records_by_topic[get_topic(record)].append(record)

    for topic_records in records_by_topic.values():
        rng.shuffle(topic_records)

    output_path = Path(args.output)
    rejected_path = Path(args.rejected_output)
    report_path = Path(args.report)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text("", encoding="utf-8")
    rejected_path.write_text("", encoding="utf-8")

    lsh = MinHashLSH(
        threshold=MINHASH_THRESHOLD,
        num_perm=MINHASH_NUM_PERM,
    )

    accepted_shingles: Dict[str, Set[str]] = {}
    accepted_ids: Set[str] = set()
    selected_counts = Counter()
    duplicate_rejections = Counter()

    # Randomize topic processing order too, while keeping the run reproducible.
    topic_order = list(records_by_topic.keys())
    rng.shuffle(topic_order)

    selected_total = 0

    for topic in topic_order:
        quota = quotas.get(topic, 0)

        if quota == 0:
            continue

        candidates = records_by_topic[topic]
        accepted_for_topic = 0

        for record in candidates:
            if accepted_for_topic >= quota:
                break

            text = normalize_text(record.get("text"))
            record_id = normalize_text(record.get("id"))

            if not text:
                continue

            if record_id and record_id in accepted_ids:
                duplicate_rejections[topic] += 1
                append_jsonl(
                    rejected_path,
                    {
                        "source_index": record["_source_index"],
                        "id": record_id,
                        "topic": topic,
                        "reason": "duplicate_id",
                    },
                )
                continue

            shingles = build_shingles(text)
            minhash = build_minhash(shingles)

            duplicate_key = None
            duplicate_similarity = None

            for candidate_key in lsh.query(minhash):
                similarity = jaccard_similarity(
                    shingles,
                    accepted_shingles[candidate_key],
                )

                if similarity >= MINHASH_THRESHOLD:
                    duplicate_key = candidate_key
                    duplicate_similarity = similarity
                    break

            if duplicate_key is not None:
                duplicate_rejections[topic] += 1
                append_jsonl(
                    rejected_path,
                    {
                        "source_index": record["_source_index"],
                        "id": record_id,
                        "topic": topic,
                        "reason": "minhash_duplicate",
                        "duplicate_of": duplicate_key,
                        "similarity": duplicate_similarity,
                    },
                )
                continue

            selection_key = f"selected-{selected_total}"

            lsh.insert(selection_key, minhash)
            accepted_shingles[selection_key] = shingles

            if record_id:
                accepted_ids.add(record_id)

            output_record = {
                key: value
                for key, value in record.items()
                if key != "_source_index"
            }

            output_record["selection"] = {
                "source_index": record["_source_index"],
                "topic": topic,
                "seed": args.seed,
                "method": "proportional_stratified_random_minhash",
            }

            append_jsonl(output_path, output_record)

            selected_counts[topic] += 1
            selected_total += 1
            accepted_for_topic += 1

        if accepted_for_topic < quota:
            raise RuntimeError(
                f"Could not fill quota for topic {topic!r}: "
                f"needed {quota}, selected {accepted_for_topic}. "
                "There were not enough non-duplicate candidates "
                "from the same topic."
            )

    if selected_total != args.target_size:
        raise RuntimeError(
            f"Expected {args.target_size} selected documents, "
            f"but selected {selected_total}."
        )

    report = {
        "dataset": DATASET_NAME,
        "source_documents": len(records),
        "target_size": args.target_size,
        "seed": args.seed,
        "topic_field": "metadata.wo_topic_label",
        "sampling_method": "proportional_stratified_random",
        "minhash": {
            "threshold": MINHASH_THRESHOLD,
            "num_perm": MINHASH_NUM_PERM,
            "shingle_size": SHINGLE_SIZE,
        },
        "topic_counts_source": dict(topic_counts),
        "topic_quotas": quotas,
        "topic_counts_selected": dict(selected_counts),
        "duplicate_rejections_by_topic": dict(duplicate_rejections),
        "selected_documents": selected_total,
        "duplicate_rejections_total": sum(
            duplicate_rejections.values()
        ),
    }

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("Selection complete")
    print("------------------")
    print(f"Source documents:  {len(records):,}")
    print(f"Selected documents: {selected_total:,}")
    print(
        f"Duplicate rejects:  "
        f"{sum(duplicate_rejections.values()):,}"
    )
    print()
    print("Topic distribution:")
    print()

    for topic, source_count in topic_counts.most_common():
        source_pct = source_count / len(records) * 100
        selected_count = selected_counts.get(topic, 0)
        selected_pct = selected_count / selected_total * 100

        print(
            f"{topic:24} "
            f"source={source_count:4d} ({source_pct:6.2f}%)  "
            f"quota={quotas.get(topic, 0):3d}  "
            f"selected={selected_count:3d} ({selected_pct:6.2f}%)"
        )

    print()
    print(f"Output:   {output_path}")
    print(f"Rejected: {rejected_path}")
    print(f"Report:   {report_path}")


if __name__ == "__main__":
    main()