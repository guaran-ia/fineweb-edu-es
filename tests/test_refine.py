import json

from fineweb_edu_es.refine import (
    get_record_url,
    get_resume_start_index,
    initialize_state_db,
    load_shard_records,
    mark_document_state,
    split_text_into_chunks,
    build_output_record,
)


def test_get_record_url_from_top_level():
    record = {
        "url": " https://example.com/top ",
        "metadata": {"url": "https://example.com/metadata"},
    }

    assert get_record_url(record) == "https://example.com/top"


def test_get_record_url_from_metadata_dict():
    record = {
        "metadata": {
            "url": " https://example.com/from-metadata "
        }
    }

    assert get_record_url(record) == "https://example.com/from-metadata"


def test_get_record_url_from_metadata_json_string():
    record = {
        "metadata": json.dumps(
            {"url": "https://example.com/from-json"}
        )
    }

    assert get_record_url(record) == "https://example.com/from-json"


def test_get_record_url_returns_empty_for_invalid_metadata():
    record = {
        "metadata": "{invalid json"
    }

    assert get_record_url(record) == ""


def test_split_text_into_chunks_returns_one_chunk_when_under_limit(monkeypatch):
    monkeypatch.setattr(
        "fineweb_edu_es.refine.count_tokens",
        lambda text, model=None: len(text.split()),
    )

    text = "Texto corto para probar chunking."

    chunks = split_text_into_chunks(
        text=text,
        max_tokens=1000,
        model="test-model",
    )

    assert chunks == [text]


def test_split_text_into_chunks_splits_long_text_with_small_limit(monkeypatch):
    monkeypatch.setattr(
        "fineweb_edu_es.refine.count_tokens",
        lambda text, model=None: len(text.split()),
    )

    text = " ".join(["palabra"] * 300)

    chunks = split_text_into_chunks(
        text=text,
        max_tokens=50,
        model="test-model",
    )

    assert len(chunks) > 1
    assert " ".join(chunks).strip() == text.strip()


def test_load_shard_records_ignores_bad_json_and_invalid_indexes(tmp_path):
    shard_path = tmp_path / "part-000000.jsonl"

    shard_path.write_text(
        json.dumps({"source_index": 1, "status": "refined"}) + "\n"
        + "{invalid json\n"
        + json.dumps({"source_index": "2", "status": "refined"}) + "\n"
        + json.dumps({"source_index": 3, "status": "incomplete"}) + "\n",
        encoding="utf-8",
    )

    records = load_shard_records(str(shard_path))

    assert records == {
        1: "refined",
        3: "incomplete",
    }


def test_load_shard_records_returns_empty_for_missing_file(tmp_path):
    missing_path = tmp_path / "missing.jsonl"

    records = load_shard_records(str(missing_path))

    assert records == {}


def test_get_resume_start_index_starts_at_first_non_terminal_status(tmp_path):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()

    connection = initialize_state_db(str(output_dir))

    try:
        mark_document_state(connection, 0, "refined", 0)
        mark_document_state(connection, 1, "refined", 0)
        mark_document_state(connection, 2, "error", 0)
        mark_document_state(connection, 3, "refined", 0)

        assert get_resume_start_index(connection, target_limit=10) == 2

    finally:
        connection.close()


def test_get_resume_start_index_continues_after_last_attempt(tmp_path):
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()

    connection = initialize_state_db(str(output_dir))

    try:
        mark_document_state(connection, 0, "refined", 0)
        mark_document_state(connection, 1, "refined", 0)

        assert get_resume_start_index(connection, target_limit=10) == 2

    finally:
        connection.close()

def test_build_output_record_preserves_url_from_metadata():
    record = {
        "id": "doc-1",
        "text": "Texto original",
        "metadata": {"url": "https://example.com/documento"},
        "_source_dataset": "helsinki",
        "_index": 0,
    }

    output = build_output_record(
        record=record,
        refined_text="Texto refinado",
        status="refined",
        refinement_model="test-model",
        finish_reason="stop",
    )

    assert output["url"] == "https://example.com/documento"