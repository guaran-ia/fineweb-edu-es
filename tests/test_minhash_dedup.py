import json

from fineweb_edu_es.minhash_dedup import deduplicate_jsonl


def test_deduplicate_jsonl_allows_current_directory_outputs(
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)

    input_path = "input.jsonl"
    output_path = "deduped.jsonl"
    duplicates_path = "duplicates.jsonl"

    records = [
        {
            "id": "doc1",
            "text_original": "Este es un texto de prueba para detectar duplicados.",
        },
        {
            "id": "doc2",
            "text_original": "Este es un texto de prueba para detectar duplicados.",
        },
    ]

    with open(input_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    deduplicate_jsonl(
        input_path=input_path,
        output_path=output_path,
        duplicates_path=duplicates_path,
        text_field="text_original",
        threshold=0.8,
        num_perm=128,
        shingle_size=5,
    )

    assert (tmp_path / output_path).exists()
    assert (tmp_path / duplicates_path).exists()
    assert (tmp_path / "duplicates_report.json").exists()