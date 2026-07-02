from itertools import islice
from typing import Any, Dict, Iterator, Optional

from datasets import load_dataset


TOKENHAVEN_DATASET = "TokenHaven/FineWeb-Edu-Spanish"
HELSINKI_DATASET = "Helsinki-NLP/fineweb-edu-translated"
HELSINKI_SPANISH_SUBSET = "spa"


DATASET_CONFIGS = {
    "tokenhaven": {
        "path": TOKENHAVEN_DATASET,
        "subset": None,
        "split": "train",
        "source": TOKENHAVEN_DATASET,
    },
    "helsinki": {
        "path": HELSINKI_DATASET,
        "subset": HELSINKI_SPANISH_SUBSET,
        "split": "train",
        "source": (
            f"{HELSINKI_DATASET}/{HELSINKI_SPANISH_SUBSET}"
        ),
    },
}


def iter_records(
    dataset_name: str,
    limit: Optional[int] = None,
    streaming: bool = True,
) -> Iterator[Dict[str, Any]]:
    """
    Iterate over records from one of the supported FineWeb-Edu datasets.

    Args:
        dataset_name:
            Dataset alias: ``tokenhaven`` or ``helsinki``.
        limit:
            Maximum number of records to return. Use ``None`` for all records.
        streaming:
            Whether to use Hugging Face streaming mode.

    Yields:
        Dataset records enriched with source and index metadata.
    """

    if dataset_name not in DATASET_CONFIGS:
        valid_names = ", ".join(DATASET_CONFIGS.keys())
        raise ValueError(
            f"Invalid dataset name: {dataset_name!r}. "
            f"Use one of: {valid_names}."
        )

    if limit is not None and limit <= 0:
        raise ValueError(
            "limit must be a positive integer or None."
        )

    config = DATASET_CONFIGS[dataset_name]

    load_kwargs: Dict[str, Any] = {
        "path": config["path"],
        "split": config["split"],
        "streaming": streaming,
    }

    if config["subset"] is not None:
        load_kwargs["name"] = config["subset"]

    dataset = load_dataset(**load_kwargs)

    records = (
        dataset
        if limit is None
        else islice(dataset, limit)
    )

    for index, record in enumerate(records):
        item = dict(record)
        item["_source_dataset"] = config["source"]
        item["_index"] = index

        yield item