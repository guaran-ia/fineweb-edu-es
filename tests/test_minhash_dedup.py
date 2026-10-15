import json

from minhash_dedup import deduplicate_jsonl_files


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False)
                + "\n"
            )


def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [
            json.loads(line)
            for line in f
            if line.strip()
        ]


def test_deduplicates_between_batches(tmp_path):
    batch_1 = tmp_path / "batch_1.jsonl"
    batch_2 = tmp_path / "batch_2.jsonl"

    output = tmp_path / "unique.jsonl"
    duplicates = tmp_path / "duplicates.jsonl"

    text = (
        "Este es un documento de prueba con suficiente "
        "contenido para comprobar correctamente la "
        "deduplicacion usando MinHash entre dos batches."
    )

    write_jsonl(
        batch_1,
        [
            {
                "id": "doc-1",
                "text_original": text,
            }
        ],
    )

    write_jsonl(
        batch_2,
        [
            {
                "id": "doc-2",
                "text_original": text,
            }
        ],
    )

    deduplicate_jsonl_files(
        input_paths=[
            str(batch_1),
            str(batch_2),
        ],
        output_path=str(output),
        duplicates_path=str(duplicates),
        text_field="text_original",
        threshold=0.8,
        num_perm=128,
        shingle_size=5,
    )

    unique_records = read_jsonl(output)
    duplicate_records = read_jsonl(duplicates)

    assert len(unique_records) == 1
    assert unique_records[0]["id"] == "doc-1"

    assert len(duplicate_records) == 1
    assert duplicate_records[0]["id"] == "doc-2"
    assert duplicate_records[0]["duplicate_of"] == "doc-1"
    assert duplicate_records[0]["similarity"] == 1.0


def test_deduplicates_inside_same_batch(tmp_path):
    batch = tmp_path / "batch.jsonl"

    output = tmp_path / "unique.jsonl"
    duplicates = tmp_path / "duplicates.jsonl"

    text = (
        "Otro documento de prueba con suficiente "
        "contenido para comprobar duplicados dentro "
        "del mismo batch usando MinHash."
    )

    write_jsonl(
        batch,
        [
            {
                "id": "doc-1",
                "text_original": text,
            },
            {
                "id": "doc-2",
                "text_original": text,
            },
        ],
    )

    deduplicate_jsonl_files(
        input_paths=[str(batch)],
        output_path=str(output),
        duplicates_path=str(duplicates),
        text_field="text_original",
        threshold=0.8,
        num_perm=128,
        shingle_size=5,
    )

    unique_records = read_jsonl(output)
    duplicate_records = read_jsonl(duplicates)

    assert len(unique_records) == 1
    assert len(duplicate_records) == 1
    assert duplicate_records[0]["id"] == "doc-2"
    assert duplicate_records[0]["duplicate_of"] == "doc-1"

def test_deduplicate_jsonl_allows_current_directory_outputs(
    tmp_path,
    monkeypatch,
):
    monkeypatch.chdir(tmp_path)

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

    write_jsonl("input.jsonl", records)

    deduplicate_jsonl_files(
        input_paths=["input.jsonl"],
        output_path="deduped.jsonl",
        duplicates_path="duplicates.jsonl",
        text_field="text_original",
        threshold=0.8,
        num_perm=128,
        shingle_size=5,
    )

    assert (tmp_path / "deduped.jsonl").exists()
    assert (tmp_path / "duplicates.jsonl").exists()
    assert (tmp_path / "duplicates_report.json").exists()
