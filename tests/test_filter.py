import json

from fineweb_edu_es.filter import (
    evaluate_record,
    read_jsonl,
)


def test_read_jsonl_yields_invalid_record_for_malformed_json(tmp_path):
    input_path = tmp_path / "input.jsonl"

    input_path.write_text(
        json.dumps({"status": "refined"}) + "\n"
        + "{invalid json\n",
        encoding="utf-8",
    )

    records = list(read_jsonl(str(input_path)))

    assert len(records) == 2
    assert records[0]["status"] == "refined"
    assert "_line_number" in records[0]

    assert records[1]["_invalid_json"] is True
    assert records[1]["_line_number"] == 2
    assert "_error" in records[1]


def test_evaluate_record_accepts_valid_refined_record():
    record = {
        "status": "refined",
        "finish_reason": "stop",
        "text_original": "Este es un texto de prueba.",
        "text_refined": "Este es un texto de prueba mejorado.",
    }

    accepted, reasons, length_ratio = evaluate_record(
        record=record,
        min_length_ratio=0.5,
        max_length_ratio=2.0,
        reject_unchanged=False,
    )

    assert accepted is True
    assert reasons == []
    assert length_ratio is not None


def test_evaluate_record_rejects_invalid_json_record():
    record = {
        "_invalid_json": True,
        "_line_number": 3,
        "_error": "Expecting value",
    }

    accepted, reasons, length_ratio = evaluate_record(
        record=record,
        min_length_ratio=0.98,
        max_length_ratio=1.4,
        reject_unchanged=False,
    )

    assert accepted is False
    assert reasons == ["invalid_json"]
    assert length_ratio is None


def test_evaluate_record_rejects_non_refined_status():
    record = {
        "status": "error",
        "finish_reason": None,
        "text_original": "Texto original.",
        "text_refined": "",
    }

    accepted, reasons, _ = evaluate_record(
        record=record,
        min_length_ratio=0.98,
        max_length_ratio=1.4,
        reject_unchanged=False,
    )

    assert accepted is False
    assert "invalid_status:error" in reasons
    assert "empty_refined_text" in reasons


def test_evaluate_record_rejects_incomplete_generation():
    record = {
        "status": "refined",
        "finish_reason": "length",
        "text_original": "Texto original bastante largo.",
        "text_refined": "Texto incompleto.",
    }

    accepted, reasons, _ = evaluate_record(
        record=record,
        min_length_ratio=0.1,
        max_length_ratio=2.0,
        reject_unchanged=False,
    )

    assert accepted is False
    assert "incomplete_generation" in reasons


def test_evaluate_record_rejects_unchanged_text_when_enabled():
    record = {
        "status": "refined",
        "finish_reason": "stop",
        "text_original": "Texto igual.",
        "text_refined": "Texto igual.",
    }

    accepted, reasons, _ = evaluate_record(
        record=record,
        min_length_ratio=0.5,
        max_length_ratio=2.0,
        reject_unchanged=True,
    )

    assert accepted is False
    assert "unchanged_text" in reasons


def test_evaluate_record_rejects_model_explanation():
    record = {
        "status": "refined",
        "finish_reason": "stop",
        "text_original": "Texto original.",
        "text_refined": "Texto refinado: Texto original mejorado.",
    }

    accepted, reasons, _ = evaluate_record(
        record=record,
        min_length_ratio=0.5,
        max_length_ratio=3.0,
        reject_unchanged=False,
    )

    assert accepted is False
    assert "model_explanation_detected" in reasons


def test_evaluate_record_rejects_non_string_text_fields():
    record = {
        "status": "refined",
        "finish_reason": "stop",
        "text_original": {"unexpected": "object"},
        "text_refined": ["texto refinado"],
    }

    accepted, reasons, length_ratio = evaluate_record(
        record=record,
        min_length_ratio=0.5,
        max_length_ratio=2.0,
        reject_unchanged=False,
    )

    assert accepted is False
    assert "invalid_text_original_type" in reasons
    assert "invalid_text_refined_type" in reasons
    assert length_ratio is None