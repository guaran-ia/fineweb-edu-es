import json

from fineweb_edu_es.refine import (
    get_record_url,
    load_processed_indexes,
    truncate_text,
)


def test_truncate_text_returns_original_when_under_limit():
    text = "Texto corto."

    result, was_truncated = truncate_text(text, max_chars=100)

    assert result == text
    assert was_truncated is False


def test_truncate_text_zero_disables_truncation():
    text = "a" * 200

    result, was_truncated = truncate_text(text, max_chars=0)

    assert result == text
    assert was_truncated is False


def test_truncate_text_cuts_at_safe_sentence_boundary():
    text = ("a" * 60) + ". " + ("b" * 100)

    result, was_truncated = truncate_text(text, max_chars=80)

    assert was_truncated is True
    assert result.endswith(".")
    assert len(result) <= 80


def test_truncate_text_cuts_at_max_chars_without_safe_boundary():
    text = "a" * 100

    result, was_truncated = truncate_text(text, max_chars=20)

    assert was_truncated is True
    assert len(result) == 20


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


def test_load_processed_indexes_ignores_bad_json_and_invalid_indexes(tmp_path):
    output_path = tmp_path / "output.jsonl"

    output_path.write_text(
        json.dumps({"source_index": 1}) + "\n"
        + "{invalid json\n"
        + json.dumps({"source_index": "2"}) + "\n"
        + json.dumps({"source_index": 3}) + "\n",
        encoding="utf-8",
    )

    processed_indexes = load_processed_indexes(str(output_path))

    assert processed_indexes == {1, 3}


def test_load_processed_indexes_returns_empty_for_missing_file(tmp_path):
    missing_path = tmp_path / "missing.jsonl"

    processed_indexes = load_processed_indexes(str(missing_path))

    assert processed_indexes == set()