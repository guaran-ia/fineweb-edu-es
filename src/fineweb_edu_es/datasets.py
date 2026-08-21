from itertools import islice
from typing import Any, Dict, Iterator, Optional

from datasets import load_dataset

from .azure_client import load_environment

import os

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
        "source": (f"{HELSINKI_DATASET}/{HELSINKI_SPANISH_SUBSET}"),
    },
}


def iter_records(
    dataset_name: str,
    limit: Optional[int] = None,
    start_index: int = 0,
    streaming: bool = True,
) -> Iterator[Dict[str, Any]]:
    """
    Iterate over records from one of the supported FineWeb-Edu datasets.

    Args:
        dataset_name:
            Dataset alias: ``tokenhaven`` or ``helsinki``.
        limit:
            Absolute source-index stop target. For example, limit=20000
            means indexes 0 through 19999 are in scope.
        start_index:
            First source index to yield. This supports automatic resume.
        streaming:
            Whether to use Hugging Face streaming mode.

    Yields:
        Dataset records enriched with source and absolute index metadata.
    """
    if dataset_name not in DATASET_CONFIGS:
        valid_names = ", ".join(DATASET_CONFIGS.keys())
        raise ValueError(
            f"Invalid dataset name: {dataset_name!r}. " f"Use one of: {valid_names}."
        )

    if limit is not None and limit <= 0:
        raise ValueError("limit must be a positive integer or None.")

    if start_index < 0:
        raise ValueError("start_index cannot be negative.")

    if limit is not None and start_index >= limit:
        return

    load_environment()

    hf_token = os.getenv(
        "HF_TOKEN",
        "",
    ).strip()

    config = DATASET_CONFIGS[dataset_name]

    load_kwargs: Dict[str, Any] = {
        "path": config["path"],
        "split": config["split"],
        "streaming": streaming,
    }

    if config["subset"] is not None:
        load_kwargs["name"] = config["subset"]

    if hf_token:
        load_kwargs["token"] = hf_token

    dataset = load_dataset(**load_kwargs)

    if limit is None:
        records = islice(
            dataset,
            start_index,
            None,
        )
    else:
        records = islice(
            dataset,
            start_index,
            limit,
        )

    for absolute_index, record in enumerate(
        records,
        start=start_index,
    ):
        item = dict(record)
        item["_source_dataset"] = config["source"]
        item["_index"] = absolute_index

        yield item
