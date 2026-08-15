# fineweb-edu-es

Pipeline for refining Spanish FineWeb-Edu documents with Azure OpenAI.

The project currently supports two translated Spanish datasets:

- `TokenHaven/FineWeb-Edu-Spanish`
- `Helsinki-NLP/fineweb-edu-translated` with the `spa` subset

## Setup

Create and activate a Python environment. The project was tested with Python 3.12.

```bash
python -m pip install -r requirements.txt
```

Alternatively, install the package in editable mode:

```bash
python -m pip install -e .
```

## Azure configuration

Copy the example environment file and fill the values locally:

```bash
cp .env.example .env
```

Required variables:

```bash
AZURE_ENDPOINT=
AZURE_API_KEY=
AZURE_API_VERSION=
AZURE_DEPLOYMENT=
```

Do not commit `.env` or any real API key.

## Refinement

Run a small dry run without calling Azure:

```bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset helsinki \
  --limit 2 \
  --dry-run
```

Run refinement with Azure:

```bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset helsinki \
  --limit 100
```

For TokenHaven:

```bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 100
```

The default output path is:

```bash
outputs/refined{dataset}{limit}.jsonl
```

Use `--output` to choose a custom output file:

```bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset helsinki \
  --limit 100 \
  --output outputs/refined_helsinki_100.jsonl
```

Use `--resume` to continue an existing output file and skip already processed source indexes:

```bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset helsinki \
  --limit 100 \
  --output outputs/refined_helsinki_100.jsonl \
  --resume
```

Use `--max-chars 0` to disable truncation:

```bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset helsinki \
  --limit 10 \
  --max-chars 0
```

## Filtering refined outputs

Filter accepted and rejected records:

```bash
PYTHONPATH=src python -m fineweb_edu_es.filter \
  --input outputs/refinedhelsinki100.jsonl
```

## Evaluation sample

Create a CSV evaluation sample with original English text and translated Spanish text:

```bash
python scripts/create_evaluation_sheet.py
```

The default output is:

```bash
outputs/evaluation_sample_original_translated.csv
```

## Notes

- `.env.example` must only contain variable names or placeholders.
- Real credentials must stay in `.env`.
- Long documents may be truncated before being sent to Azure unless `--max-chars 0` is used.
- Records include `was_truncated` so truncated outputs can be reviewed or handled separately.
