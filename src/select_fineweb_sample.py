import argparse
import json
import os
import random
import re
import sqlite3
import sys
import unicodedata
from typing import Any

from datasketch import MinHash, MinHashLSH
from datasets import load_dataset, load_dataset_builder
from tqdm import tqdm


DEFAULT_DATASET = "HuggingFaceFW/fineweb-edu"
DEFAULT_CONFIG = "sample-10BT"

DEFAULT_TARGET_SIZE = 1000
DEFAULT_RESERVE_SIZE = 100
DEFAULT_RANDOM_SEED = 42

DEFAULT_SHINGLE_SIZE = 5
DEFAULT_NUM_PERM = 128
DEFAULT_THRESHOLD = 0.8


def normalize_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def canonicalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(
        r"[^\w\s]",
        "",
        text,
        flags=re.UNICODE,
    )

    return text.strip()


def tokenize(text: str) -> list[str]:
    return re.findall(
        r"\w+",
        text,
        flags=re.UNICODE,
    )


def get_shingles(
    text: str,
    size: int = DEFAULT_SHINGLE_SIZE,
) -> set[str]:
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
    num_perm: int,
    shingle_size: int,
) -> tuple[MinHash, set[str]]:
    canonical_text = canonicalize_text(text)

    shingles = get_shingles(
        canonical_text,
        shingle_size,
    )

    minhash = MinHash(
        num_perm=num_perm,
    )

    for shingle in shingles:
        minhash.update(
            shingle.encode("utf-8")
        )

    return minhash, shingles


def jaccard_similarity(
    shingles_a: set[str],
    shingles_b: set[str],
) -> float:
    union = shingles_a | shingles_b

    if not union:
        return 0.0

    intersection = shingles_a & shingles_b

    return len(intersection) / len(union)


def ensure_parent_dir(path: str) -> None:
    parent_dir = os.path.dirname(path)

    if parent_dir:
        os.makedirs(
            parent_dir,
            exist_ok=True,
        )


def get_dataset_size(
    dataset_name: str,
    config: str,
) -> int:
    builder = load_dataset_builder(
        dataset_name,
        config,
    )

    if (
        builder.info.splits is None
        or "train" not in builder.info.splits
    ):
        raise RuntimeError(
            "Could not determine train split size."
        )

    return builder.info.splits[
        "train"
    ].num_examples


def create_candidate_database(
    db_path: str,
) -> sqlite3.Connection:
    ensure_parent_dir(db_path)

    if os.path.exists(db_path):
        os.remove(db_path)

    connection = sqlite3.connect(
        db_path
    )

    connection.execute(
        """
        CREATE TABLE candidates (
            draw_order INTEGER PRIMARY KEY,
            dataset_index INTEGER NOT NULL,
            record_json TEXT NOT NULL
        )
        """
    )

    connection.commit()

    return connection


def collect_random_candidates(
    dataset_name: str,
    config: str,
    total_documents: int,
    candidate_pool_size: int,
    seed: int,
    db_path: str,
) -> None:
    rng = random.Random(seed)

    # Select distinct positions uniformly
    # without replacement.
    #
    # The order returned by random.sample()
    # is also random, so we preserve it as
    # draw_order.
    random_indices = rng.sample(
        range(total_documents),
        candidate_pool_size,
    )

    draw_order_by_index = {
        dataset_index: draw_order
        for draw_order, dataset_index
        in enumerate(random_indices)
    }

    # The dataset is streamed sequentially.
    # Positions are sorted only to collect
    # the selected records efficiently.
    sorted_indices = sorted(
        random_indices
    )

    dataset = load_dataset(
        dataset_name,
        name=config,
        split="train",
        streaming=True,
    )

    connection = create_candidate_database(
        db_path
    )

    candidate_position = 0

    next_index = (
        sorted_indices[0]
        if sorted_indices
        else None
    )

    progress = tqdm(
        total=candidate_pool_size,
        desc="Collecting random candidates",
    )

    try:
        for dataset_index, record in enumerate(
            dataset
        ):
            if next_index is None:
                break

            if dataset_index < next_index:
                continue

            if dataset_index > next_index:
                raise RuntimeError(
                    f"Candidate index {next_index} "
                    "was skipped."
                )

            draw_order = (
                draw_order_by_index[
                    dataset_index
                ]
            )

            connection.execute(
                """
                INSERT INTO candidates (
                    draw_order,
                    dataset_index,
                    record_json
                )
                VALUES (?, ?, ?)
                """,
                (
                    draw_order,
                    dataset_index,
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        default=str,
                    ),
                ),
            )

            candidate_position += 1
            progress.update(1)

            if candidate_position % 1000 == 0:
                connection.commit()

            if candidate_position >= len(
                sorted_indices
            ):
                next_index = None
                break

            next_index = sorted_indices[
                candidate_position
            ]

        connection.commit()

    finally:
        progress.close()
        connection.close()

    if candidate_position != candidate_pool_size:
        raise RuntimeError(
            "Could not collect all random "
            "candidates. "
            f"Expected {candidate_pool_size}, "
            f"collected {candidate_position}."
        )


def get_candidate_record(
    connection: sqlite3.Connection,
    draw_order: int,
) -> tuple[int, dict[str, Any]]:
    row = connection.execute(
        """
        SELECT
            dataset_index,
            record_json
        FROM candidates
        WHERE draw_order = ?
        """,
        (draw_order,),
    ).fetchone()

    if row is None:
        raise RuntimeError(
            f"Candidate with draw_order "
            f"{draw_order} was not found."
        )

    dataset_index = row[0]
    record = json.loads(
        row[1]
    )

    return dataset_index, record


def process_candidates(
    db_path: str,
    target_size: int,
    output_path: str,
    rejected_path: str,
    threshold: float,
    num_perm: int,
    shingle_size: int,
) -> dict[str, int]:
    ensure_parent_dir(
        output_path
    )

    ensure_parent_dir(
        rejected_path
    )

    # Global MinHash index.
    #
    # Every accepted document remains in this
    # index, so every new candidate is checked
    # against all documents accepted previously.
    lsh = MinHashLSH(
        threshold=threshold,
        num_perm=num_perm,
    )

    # Exact IDs are inexpensive to keep in RAM
    # and allow us to reject an identical ID
    # before computing MinHash.
    selected_ids: set[str] = set()

    # We intentionally do NOT keep every set
    # of shingles in RAM.
    #
    # For each accepted LSH entry, we only keep
    # the draw_order of the corresponding
    # candidate. If LSH returns that entry as a
    # possible duplicate, the original record is
    # retrieved from SQLite and its shingles are
    # rebuilt only at that moment.
    kept_draw_orders: dict[
        str,
        int,
    ] = {}

    accepted = 0
    candidates_processed = 0

    empty_text_rejections = 0
    duplicate_id_rejections = 0
    lsh_candidate_hits = 0
    minhash_duplicate_rejections = 0

    connection = sqlite3.connect(
        db_path
    )

    # Candidates were collected from the
    # dataset in increasing dataset_index order.
    #
    # Here we restore the ORIGINAL random draw
    # order before applying MinHash.
    cursor = connection.execute(
        """
        SELECT
            draw_order,
            dataset_index,
            record_json
        FROM candidates
        ORDER BY draw_order
        """
    )

    progress = tqdm(
        total=target_size,
        desc="Selecting FineWeb-Edu",
    )

    try:
        with (
            open(
                output_path,
                "w",
                encoding="utf-8",
            ) as output_file,
            open(
                rejected_path,
                "w",
                encoding="utf-8",
            ) as rejected_file,
        ):
            for (
                draw_order,
                dataset_index,
                record_json,
            ) in cursor:
                if accepted >= target_size:
                    break

                candidates_processed += 1

                record = json.loads(
                    record_json
                )

                text = normalize_text(
                    record.get("text")
                ).strip()

                record_id = normalize_text(
                    record.get("id")
                ).strip()

                if not text:
                    empty_text_rejections += 1

                    rejected_file.write(
                        json.dumps(
                            {
                                "id": record_id,
                                "reason": (
                                    "empty_text"
                                ),
                                "draw_order": (
                                    draw_order
                                ),
                                "dataset_index": (
                                    dataset_index
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    continue

                # Fast exact duplicate check.
                if (
                    record_id
                    and record_id in selected_ids
                ):
                    duplicate_id_rejections += 1

                    rejected_file.write(
                        json.dumps(
                            {
                                "id": record_id,
                                "reason": (
                                    "duplicate_id"
                                ),
                                "draw_order": (
                                    draw_order
                                ),
                                "dataset_index": (
                                    dataset_index
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    continue

                minhash, shingles = (
                    compute_minhash(
                        text=text,
                        num_perm=num_perm,
                        shingle_size=(
                            shingle_size
                        ),
                    )
                )

                if not shingles:
                    empty_text_rejections += 1

                    rejected_file.write(
                        json.dumps(
                            {
                                "id": record_id,
                                "reason": (
                                    "empty_shingles"
                                ),
                                "draw_order": (
                                    draw_order
                                ),
                                "dataset_index": (
                                    dataset_index
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    continue

                # LSH returns approximate
                # duplicate candidates.
                candidate_keys = lsh.query(
                    minhash
                )

                if candidate_keys:
                    lsh_candidate_hits += 1

                duplicate_of = None
                duplicate_similarity = None

                # LSH only gives approximate
                # candidates.
                #
                # For each hit, retrieve the
                # previously accepted document
                # from SQLite and confirm it with
                # exact Jaccard similarity.
                for candidate_key in (
                    candidate_keys
                ):
                    kept_draw_order = (
                        kept_draw_orders.get(
                            candidate_key
                        )
                    )

                    if kept_draw_order is None:
                        continue

                    (
                        kept_dataset_index,
                        kept_record,
                    ) = get_candidate_record(
                        connection,
                        kept_draw_order,
                    )

                    kept_text = normalize_text(
                        kept_record.get("text")
                    ).strip()

                    kept_record_id = (
                        normalize_text(
                            kept_record.get("id")
                        ).strip()
                    )

                    kept_canonical_text = (
                        canonicalize_text(
                            kept_text
                        )
                    )

                    kept_shingles = (
                        get_shingles(
                            kept_canonical_text,
                            shingle_size,
                        )
                    )

                    similarity = (
                        jaccard_similarity(
                            shingles,
                            kept_shingles,
                        )
                    )

                    if similarity >= threshold:
                        duplicate_of = (
                            kept_record_id
                            or (
                                "dataset_index:"
                                f"{kept_dataset_index}"
                            )
                        )

                        duplicate_similarity = (
                            similarity
                        )

                        break

                if duplicate_of is not None:
                    (
                        minhash_duplicate_rejections
                    ) += 1

                    rejected_file.write(
                        json.dumps(
                            {
                                "id": record_id,
                                "reason": (
                                    "minhash_duplicate"
                                ),
                                "duplicate_of": (
                                    duplicate_of
                                ),
                                "similarity": (
                                    duplicate_similarity
                                ),
                                "draw_order": (
                                    draw_order
                                ),
                                "dataset_index": (
                                    dataset_index
                                ),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    continue

                # The candidate is unique among
                # everything selected so far.
                accepted += 1

                lsh_key = (
                    f"selected_{accepted}"
                )

                lsh.insert(
                    lsh_key,
                    minhash,
                    check_duplication=False,
                )

                # Only keep the small integer
                # needed to retrieve the accepted
                # record from SQLite later.
                kept_draw_orders[
                    lsh_key
                ] = draw_order

                if record_id:
                    selected_ids.add(
                        record_id
                    )

                output_record = dict(
                    record
                )

                output_record[
                    "_selection"
                ] = {
                    "rank": accepted,
                    "draw_order": (
                        draw_order
                    ),
                    "dataset_index": (
                        dataset_index
                    ),
                }

                output_file.write(
                    json.dumps(
                        output_record,
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                )

                progress.update(1)

    finally:
        progress.close()
        connection.close()

    return {
        "selected_documents": accepted,
        "candidates_processed": (
            candidates_processed
        ),
        "empty_text_rejections": (
            empty_text_rejections
        ),
        "duplicate_id_rejections": (
            duplicate_id_rejections
        ),
        "lsh_candidate_hits": (
            lsh_candidate_hits
        ),
        "minhash_duplicate_rejections": (
            minhash_duplicate_rejections
        ),
    }


def select_sample(
    dataset_name: str,
    config: str,
    target_size: int,
    reserve_size: int,
    seed: int,
    output_path: str,
    rejected_path: str,
    candidate_db_path: str,
    threshold: float,
    num_perm: int,
    shingle_size: int,
) -> None:
    if target_size <= 0:
        raise ValueError(
            "target_size must be greater "
            "than 0."
        )

    if reserve_size < 0:
        raise ValueError(
            "reserve_size cannot be negative."
        )

    total_documents = get_dataset_size(
        dataset_name,
        config,
    )

    candidate_pool_size = (
        target_size
        + reserve_size
    )

    if candidate_pool_size > total_documents:
        raise ValueError(
            "Candidate pool cannot be larger "
            "than the dataset."
        )

    print(
        f"Dataset documents: "
        f"{total_documents:,}"
    )

    print(
        f"Target documents: "
        f"{target_size:,}"
    )

    print(
        f"Reserve candidates: "
        f"{reserve_size:,}"
    )

    print(
        f"Random candidates: "
        f"{candidate_pool_size:,}"
    )

    print(
        f"Random seed: {seed}"
    )

    print()
    print(
        "Step 1/2: collecting "
        "random candidates..."
    )

    collect_random_candidates(
        dataset_name=dataset_name,
        config=config,
        total_documents=total_documents,
        candidate_pool_size=(
            candidate_pool_size
        ),
        seed=seed,
        db_path=candidate_db_path,
    )

    print()
    print(
        "Step 2/2: applying "
        "MinHash deduplication..."
    )

    result = process_candidates(
        db_path=candidate_db_path,
        target_size=target_size,
        output_path=output_path,
        rejected_path=rejected_path,
        threshold=threshold,
        num_perm=num_perm,
        shingle_size=shingle_size,
    )

    if (
        result["selected_documents"]
        < target_size
    ):
        print()
        print(
            "WARNING: Candidate reserve was "
            "exhausted before reaching the "
            "requested target."
        )

    report = {
        "dataset": dataset_name,
        "config": config,
        "total_dataset_documents": (
            total_documents
        ),
        "target_size": target_size,
        "reserve_size": reserve_size,
        "candidate_pool_size": (
            candidate_pool_size
        ),
        "random_seed": seed,
        "candidate_db_path": (
            candidate_db_path
        ),
        "similarity_threshold": (
            threshold
        ),
        "num_perm": num_perm,
        "shingle_size": shingle_size,
        **result,
    }

    report_path = (
        os.path.splitext(
            output_path
        )[0]
        + "_report.json"
    )

    ensure_parent_dir(
        report_path
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as report_file:
        json.dump(
            report,
            report_file,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("Selection finished")

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a reproducible random "
            "FineWeb-Edu sample and reject "
            "duplicates with MinHash + LSH."
        )
    )

    parser.add_argument(
        "--target-size",
        type=int,
        default=DEFAULT_TARGET_SIZE,
    )

    parser.add_argument(
        "--reserve-size",
        type=int,
        default=DEFAULT_RESERVE_SIZE,
    )

    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
    )

    parser.add_argument(
        "--num-perm",
        type=int,
        default=DEFAULT_NUM_PERM,
    )

    parser.add_argument(
        "--shingle-size",
        type=int,
        default=DEFAULT_SHINGLE_SIZE,
    )

    parser.add_argument(
        "--output",
        default=(
            "outputs/"
            "fineweb_random_test1000.jsonl"
        ),
    )

    parser.add_argument(
        "--rejected-output",
        default=(
            "outputs/"
            "fineweb_random_test1000_rejected.jsonl"
        ),
    )

    parser.add_argument(
        "--candidate-db",
        default=(
            "outputs/"
            "fineweb_random_candidates.sqlite"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    select_sample(
        dataset_name=DEFAULT_DATASET,
        config=args.config,
        target_size=args.target_size,
        reserve_size=args.reserve_size,
        seed=args.seed,
        output_path=args.output,
        rejected_path=args.rejected_output,
        candidate_db_path=(
            args.candidate_db
        ),
        threshold=args.threshold,
        num_perm=args.num_perm,
        shingle_size=args.shingle_size,
    )

    # Workaround for the datasets/pyarrow
    # shutdown crash observed on the VM.
    #
    # This is reached only after the candidate
    # database, JSONL outputs and report have
    # already been successfully written.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()