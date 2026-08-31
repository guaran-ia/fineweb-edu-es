# FineWeb-Edu Spanish Refinement Pipeline

## 1. Objective

This project refines Spanish documents from **FineWeb-Edu** using a
model deployed on Azure OpenAI.

The objective is not to translate the documents again, but to improve
their textual quality:

-   correct grammar, spelling, and punctuation;
-   improve clarity, cohesion, and fluency;
-   reorganize sentences when necessary;
-   preserve the original information;
-   avoid shortening the content;
-   avoid adding information that is not supported by the document;
-   preserve citations and basic text formatting.

Two corpora are currently supported:

-   `TokenHaven/FineWeb-Edu-Spanish`
-   `Helsinki-NLP/fineweb-edu-translated`, subset `spa`

------------------------------------------------------------------------

## 2. General Flow

The pipeline processes documents one by one.

Each document receives a `source_index`, which represents its position
within the corpus read from Hugging Face. This index is used to identify
the document, track its processing state, and avoid processing it again
after it has completed successfully.

The general flow is:

1.  Select the corpus.
2.  Read documents using Hugging Face `datasets`.
3.  Assign `source_dataset` and `source_index`.
4.  Check the document status in `state.sqlite3`.
5.  Skip documents that have already completed successfully.
6.  Obtain the original text.
7.  Count its tokens.
8.  Split the document into chunks when it exceeds the maximum input
    size.
9.  Refine each chunk with Azure OpenAI.
10. Validate the model response.
11. Retry the current chunk when necessary.
12. Continue with the next chunk only when the current chunk completes
    successfully.
13. Join the refined chunks when the complete document succeeds.
14. Build the final record.
15. Save successful documents to the corresponding shard.
16. Record failed attempts and update the document state.
17. Continue with the next document.

------------------------------------------------------------------------

## 3. Reading the Corpora

The datasets are loaded using `datasets.load_dataset()`.

Example:

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 100
```

`--dataset` specifies which corpus to process.

Supported values:

``` text
tokenhaven
helsinki
```

`--limit` specifies how many pending documents the execution will
attempt to process.

For example:

``` bash
--limit 100
```

means that the execution will work with up to 100 pending documents.

The limit does not represent the maximum total number of documents in
the corpus.

------------------------------------------------------------------------

## 4. `source_index`

Each document receives an index:

``` json
{
  "source_index": 0
}
```

Conceptually:

``` text
Document 1 -> source_index = 0
Document 2 -> source_index = 1
Document 3 -> source_index = 2
...
```

This value makes it possible to relate the refined result to the
position of the document in the source corpus.

It is also used by the resume mechanism.

------------------------------------------------------------------------

## 5. State Tracking

The pipeline uses:

``` text
state.sqlite3
```

to record processing state.

The database makes it possible to determine which documents:

-   have already completed successfully;
-   encountered errors;
-   remain pending.

This prevents successfully processed documents from being unnecessarily
sent to the model again.

Example:

``` text
First execution:

0 -> refined
1 -> refined
2 -> refined
3 -> error
4 -> refined
...
9 -> refined
```

In a later execution, successfully completed documents can be skipped
while documents that still require processing remain available according
to the state-management logic.

------------------------------------------------------------------------

## 6. Obtaining the Text

The text to be refined comes from the main field of the source record:

``` python
record.get("text")
```

The original text is preserved in the final record as:

``` json
"text_original": "..."
```

The model response is stored as:

``` json
"text_refined": "..."
```

A second document-level copy named `text_input` is not stored because it
would duplicate `text_original`.

------------------------------------------------------------------------

## 7. Token Counting

Before sending a document to the model, its token count is calculated.

The current maximum input size per chunk is:

``` python
DEFAULT_MAX_INPUT_TOKENS = 45_000
```

A document below the limit produces one chunk:

``` text
Document: 2,000 tokens
        |
        v
     1 chunk
```

A larger document is divided:

``` text
Document: 100,000 tokens
        |
        v
Chunk 0 <= 45,000
Chunk 1 <= 45,000
Chunk 2 = remainder
```

------------------------------------------------------------------------

## 8. Splitting into Chunks

Long documents are not truncated. They are split into multiple chunks so
that their content is preserved.

The algorithm attempts to find a natural cut near the token limit,
prioritizing:

1.  paragraph boundaries;
2.  line breaks;
3.  sentence endings with `.`;
4.  question endings with `?`;
5.  exclamation endings with `!`;
6.  whitespace when a better boundary is not available.

Chunks are processed sequentially.

Each chunk is refined and validated before the next chunk is sent to
Azure OpenAI. If a chunk does not complete successfully after its
applicable retry, processing stops for that document and the remaining
chunks are not sent to the model.

The refined chunk responses are joined only when all chunks complete
successfully.

------------------------------------------------------------------------

## 9. Refinement with Azure OpenAI

Each chunk is sent to the model configured in Azure OpenAI.

The refinement prompt requests the model to:

-   keep the text in Spanish;
-   improve grammar and writing quality;
-   improve cohesion and fluency;
-   preserve the original information;
-   avoid inventing facts;
-   preserve citations and basic formatting;
-   avoid returning explanations outside the refined text.

The model output must contain only the refined text.

------------------------------------------------------------------------

## 10. Output Budget

The generation budget is calculated dynamically according to the chunk
size.

The main constants are:

``` python
TARGET_MAX_LENGTH_RATIO = 1.4
COMPLETION_TOKEN_MARGIN = 256
MIN_COMPLETION_TOKENS = 512
MAX_COMPLETION_TOKENS = 64_000
```

`TARGET_MAX_LENGTH_RATIO = 1.4` establishes a maximum target equivalent
to approximately 140% of the input length.

The completion-token margin prevents the generation limit from being set
exactly at the expected output size.

`MIN_COMPLETION_TOKENS` and `MAX_COMPLETION_TOKENS` establish the lower
and upper bounds of the requested generation budget.

------------------------------------------------------------------------

## 11. Length Validation

After receiving a response, its character length is compared with the
input:

``` text
length_ratio = refined_length / input_length
```

Example:

``` text
Input:  10,000 characters
Output: 10,300 characters

length_ratio = 1.03
```

The current requirement is for the refined output not to be shorter than
the input and not to exceed approximately 140% of its length.

If the response does not satisfy this validation, one length retry may
be performed:

``` python
LENGTH_RETRY_ATTEMPTS = 1
```

Flow:

``` text
Initial request
      |
      v
Validate length
      |
   invalid
      |
      v
  1 retry
```

The retry uses the **same original refinement prompt and the same input
chunk**. No additional retry-specific prompt is added.

If the retry still does not satisfy the validation, the chunk fails and
processing of the remaining chunks for that document stops.

This retry is separate from retries caused by technical API errors.

------------------------------------------------------------------------

## 12. Retries for Technical Errors

Temporary API errors use a separate retry policy.

``` python
DEFAULT_MAX_RETRIES = 3
INITIAL_RETRY_DELAY_SECONDS = 2.0
RETRY_BACKOFF_FACTOR = 2.0
```

Conceptually:

``` text
Initial request
      |
    fails
      |
   wait 2 s
      |
   Retry 1
      |
    fails
      |
   wait 4 s
      |
   Retry 2
      |
    fails
      |
   wait 8 s
      |
   Retry 3
```

This mechanism is intended for temporary failures such as request
limits, service problems, or timeouts according to the error
classification implemented in the pipeline.

------------------------------------------------------------------------

## 13. Processing Multiple Chunks

Suppose a document contains enough tokens to produce three chunks:

``` text
Document
   |
   +-- Chunk 0
   |
   +-- Chunk 1
   |
   +-- Chunk 2
```

Each chunk is refined and validated separately and sequentially.

When all chunks succeed:

``` text
Chunk 0 -> refined
Chunk 1 -> refined
Chunk 2 -> refined
              |
              v
         join results
              |
              v
      Document -> refined
```

If a chunk fails after its retry:

``` text
Chunk 0 -> refined
Chunk 1 -> invalid length
              |
              v
       retry same chunk
              |
              v
Chunk 1 -> invalid_length
              |
              v
Chunk 2 -> not processed
```

Processing stops as soon as a chunk fails definitively. This avoids
sending unnecessary remaining chunks to Azure OpenAI when the complete
document can no longer be considered successfully refined.

`chunk_count` represents the number of chunks created from the original
document. The `chunks` metadata records the chunks that were actually
processed.

------------------------------------------------------------------------

## 14. Final Record

A successful record preserves information about the source document, the
refinement, and the processing operation.

Simplified example:

``` json
{
  "id": "<urn:uuid:...>",
  "source_dataset": "TokenHaven/FineWeb-Edu-Spanish",
  "source_index": 0,
  "language": "spa",
  "title": "...",
  "url": "https://...",
  "text_original": "...",
  "text_refined": "...",
  "metadata": {
    "dump": "...",
    "date": "...",
    "file_path": "...",
    "orig_text": "..."
  },
  "refinement_model": "gpt-5.4-mini",
  "original_length": 10057,
  "refined_length": 10232,
  "original_tokens": 2065,
  "refined_tokens": 2111,
  "chunk_count": 1,
  "chunks": [
    {
      "index": 0,
      "input_length": 10057,
      "input_tokens": 2065,
      "refined_length": 10232,
      "refined_tokens": 2111,
      "length_ratio": 1.0174,
      "finish_reason": "stop",
      "status": "refined",
      "retry_count": 0
    }
  ],
  "prompt_tokens": 2416,
  "completion_tokens": 2115,
  "total_tokens": 4531,
  "reasoning_tokens": 0,
  "finish_reason": "stop",
  "status": "refined",
  "error": null
}
```

------------------------------------------------------------------------

## 15. Shards

Successful results are stored in JSONL shards instead of one extremely
large file.

The default shard size is:

``` python
DEFAULT_SHARD_SIZE = 10_000
```

Example:

``` text
part-000000.jsonl
part-000001.jsonl
part-000002.jsonl
...
```

Each successful document occupies one JSONL record. Chunks are not
stored as separate shard rows; their processing information is nested
inside the document's `chunks` field.

This design makes it easier to process corpora containing millions of
documents without depending on one enormous output file.

------------------------------------------------------------------------

## 16. Failed Documents

A failure in one document does not remove or invalidate previously
completed work.

If a chunk fails definitively, the remaining chunks of that document are
not processed.

The failed document is not written to a successful `part-XXXXXX.jsonl`
shard. Its failed attempt is recorded in:

``` text
errors.jsonl
```

and its processing state is maintained in:

``` text
state.sqlite3
```

The pipeline can then continue with subsequent documents.

Conceptually:

``` text
9887 -> refined
9888 -> error
9889 -> refined
```

Successfully processed documents remain stored in their corresponding
shards.

------------------------------------------------------------------------

## 17. Subsequent Executions

Suppose the pipeline is first executed with:

``` bash
--limit 10
```

and the first 10 documents complete successfully.

A later execution can use:

``` bash
--limit 20
```

The system checks the stored state and avoids processing successfully
completed documents again.

The purpose of `--limit` is to control how much pending work is
attempted during an execution rather than forcing every execution to
begin from index zero.

------------------------------------------------------------------------

## 18. `--overwrite`

`--overwrite` is used when the output for a dataset needs to be started
again.

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 10 \
  --overwrite
```

It should be used carefully because it resets the existing output
according to the pipeline's overwrite logic.

For a normal execution that should continue existing work, `--overwrite`
should not be used.

------------------------------------------------------------------------

## 19. Recommended Test

Before processing a large number of documents, run a small test:

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 10
```

Verify:

-   the expected files are created;
-   `source_index` is correct;
-   `text_original` is complete;
-   `text_refined` contains the refined result;
-   successful documents have `status = refined`;
-   successful documents have `error = null`;
-   token and length counts are reasonable;
-   chunk metadata is correct;
-   a failed chunk prevents subsequent chunks of that document from
    being sent;
-   successful records are stored in shards;
-   failed attempts are recorded separately.

Then progressively increase the amount of processed data.

------------------------------------------------------------------------

# Complete Flow

``` text
                         START
                           |
                           v
                     Select dataset
                  TokenHaven / Helsinki
                           |
                           v
                  Read source records
                           |
                           v
              Assign source_dataset/index
                           |
                           v
                  Check state.sqlite3
                           |
                 +---------+---------+
                 |                   |
        Already refined           Pending
                 |                   |
                 v                   v
               Skip             Obtain text
                                     |
                                     v
                                Count tokens
                                     |
                          +----------+----------+
                          |                     |
                     <= 45,000             > 45,000
                          |                     |
                          v                     v
                       1 chunk            Split into chunks
                          |                     |
                          +----------+----------+
                                     |
                                     v
                            Send current chunk
                              to Azure OpenAI
                                     |
                                     v
                            Receive refined text
                                     |
                                     v
                         Validate output/length
                                     |
                         +-----------+-----------+
                         |                       |
                       valid                   invalid
                         |                       |
                         |                 retry same prompt
                         |                  and same chunk
                         |                       |
                         +-----------+-----------+
                                     |
                                     v
                            Chunk successful?
                               |          |
                              Yes         No
                               |          |
                               v          v
                         More chunks?  Stop document
                           |      |        |
                          Yes     No       v
                           |      |   Record failure
                           |      |   in errors/state
                           |      |
                           |      v
                           |   Join refined chunks
                           |      |
                           |      v
                           |   Build final record
                           |      |
                           |      v
                           |   Save to shard
                           |
                           +--> Process next chunk

                                     |
                                     v
                            Update document state
                                     |
                                     v
                           Documents remaining?
                               |          |
                              Yes         No
                               |          |
                               +--> repeat |
                                          v
                                         END
```

------------------------------------------------------------------------

## Summary

The pipeline is designed around four main objectives:

1.  **Do not lose content:** long documents are split into chunks
    instead of being truncated.
2.  **Do not repeat work:** state tracking identifies documents that
    have already completed successfully.
3.  **Tolerate failures:** a failed chunk stops the current document
    without destroying previous progress or wasting calls on its
    remaining chunks.
4.  **Scale:** shards, state tracking, and incremental processing make
    it possible to progressively process corpora containing millions of
    documents.
