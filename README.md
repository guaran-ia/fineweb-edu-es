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
-   preserve the basic text formatting.

Two corpora are currently supported:

-   `TokenHaven/FineWeb-Edu-Spanish`
-   `Helsinki-NLP/fineweb-edu-translated`, subset `spa`

------------------------------------------------------------------------

## 2. General Flow

The pipeline processes documents one by one.

Each document receives a `source_index`, which represents its position
within the corpus read from Hugging Face. This index is used to identify
the document, track progress, and avoid processing it again once it has
completed successfully.

The general flow is:

1.  Select the corpus.
2.  Read documents using Hugging Face `datasets`.
3.  Assign `source_dataset` and `source_index`.
4.  Check the document status.
5.  Skip documents that have already been processed successfully.
6.  Obtain the original text.
7.  Count its tokens.
8.  Split it into chunks if it exceeds the maximum allowed size.
9.  Refine each chunk with Azure OpenAI.
10. Validate the response.
11. Retry when necessary.
12. Join the refined chunks.
13. Build the final record.
14. Save it to the corresponding shard.
15. Update the document status.
16. Continue with the next document.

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

`--limit` specifies how many documents the execution will attempt to
process.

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

Then:

``` text
Document 1 -> source_index = 0
Document 2 -> source_index = 1
Document 3 -> source_index = 2
...
```

This value makes it possible to relate the refined result to the
position of the document in the source corpus.

It is also essential for the resume mechanism.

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

Thanks to this, a later execution can continue without unnecessarily
sending successfully processed documents to the model again.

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
and the pipeline can process the documents that still require work
according to the state-management logic.

------------------------------------------------------------------------

## 6. Obtaining the Text

The text to be refined comes from the main field of the record:

``` python
record.get("text")
```

In the final file, it is preserved as:

``` json
"text_original": "..."
```

The response produced by the model is stored as:

``` json
"text_refined": "..."
```

A second copy named `text_input` is not stored because the input text
currently corresponds to the original text and that copy would be
redundant.

------------------------------------------------------------------------

## 7. Token Counting

Before sending a document to the model, its token count is calculated.

The current configuration uses:

``` python
DEFAULT_MAX_INPUT_TOKENS = 45_000
```

This means that a chunk can contain at most approximately 45,000 tokens.

If a document is below this limit:

``` text
Document: 2,000 tokens
        |
        v
1 chunk
```

If it exceeds the limit:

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

Long documents are not truncated. Instead of removing content, they are
split into multiple chunks.

The algorithm attempts to find a natural cut near the limit,
prioritizing:

1.  paragraph boundaries;
2.  line breaks;
3.  sentence endings with `.`;
4.  question endings with `?`;
5.  exclamation endings with `!`.

This reduces the possibility of cutting a sentence or word at an
inappropriate point.

Each chunk is processed independently, and the resulting responses are
later joined again.

------------------------------------------------------------------------

## 9. Refinement with Azure OpenAI

Each chunk is sent to the model configured in Azure OpenAI.

Among other things, the prompt requests the model to:

-   keep the text in Spanish;
-   improve grammar and writing quality;
-   improve cohesion and fluency;
-   preserve the information;
-   avoid inventing facts;
-   preserve citations and basic formatting;
-   avoid returning additional explanations.

The model output must contain only the refined text.

------------------------------------------------------------------------

## 10. Output Budget

The maximum generation budget is calculated dynamically according to the
chunk size.

The main constants are:

``` python
TARGET_MAX_LENGTH_RATIO = 1.4

COMPLETION_TOKEN_MARGIN = 256
MIN_COMPLETION_TOKENS = 512
MAX_COMPLETION_TOKENS = 64_000
```

`TARGET_MAX_LENGTH_RATIO = 1.4` establishes a maximum target equivalent
to 140% of the input text length.

The 256-token margin prevents the generation limit from being set
exactly at the expected size.

`MIN_COMPLETION_TOKENS` and `MAX_COMPLETION_TOKENS` establish the lower
and upper limits of the generation budget requested from the model.

------------------------------------------------------------------------

## 11. Length Validation

After receiving a response, its length is compared with the input.

``` text
length_ratio = refined_length / input_length
```

Example:

``` text
Input:   10,000 characters
Output:  10,300 characters

length_ratio = 1.03
```

The current requirement is for the output not to be shorter than the
input and not to exceed approximately 140% of its length.

If the response does not satisfy the length validation, one specific
retry may be performed:

``` python
LENGTH_RETRY_ATTEMPTS = 1
```

``` text
Initial request
      |
      v
Invalid length
      |
      v
1 retry
```

The retry uses the **same original refinement prompt and the same input
chunk**. No additional retry-specific prompt is added.

This retry is different from retries caused by technical errors.

------------------------------------------------------------------------

## 12. Retries for Technical Errors

Temporary API errors use a separate retry policy.

``` python
DEFAULT_MAX_RETRIES = 3
INITIAL_RETRY_DELAY_SECONDS = 2.0
RETRY_BACKOFF_FACTOR = 2.0
```

Example:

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

This mechanism can be used for temporary errors such as request limits,
service problems, or timeouts, according to the classification
implemented in the pipeline.

------------------------------------------------------------------------

## 13. Processing Multiple Chunks

Suppose the document with `source_index = 4` contains 90,000 tokens.

``` text
Document 4
   |
   +-- Chunk 0
   |
   +-- Chunk 1
   |
   +-- Chunk 2
```

Each chunk is refined and validated separately.

If all chunks complete successfully:

``` text
Chunk 0 -> refined
Chunk 1 -> refined
Chunk 2 -> refined
              |
              v
       join results
              |
              v
Document 4 -> refined
```

Chunk information is preserved because it makes it possible to audit
what happened with long documents.

------------------------------------------------------------------------

## 14. Final Record

After removing redundant fields, the record preserves information about
the original document, the refinement, and the processing operation.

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

### Removed Redundant Fields

The following fields are no longer stored at document level:

``` text
text_input
input_length
input_tokens
was_chunked
```

The URL is also prevented from being duplicated. The normalized URL
remains at the top level:

``` json
"url": "https://..."
```

and `url` is removed from the copy of `metadata`.

Important: `metadata.orig_text` from TokenHaven is not removed because
it does not represent the same content as `text_original`.

``` text
metadata.orig_text
    -> original source text, for example in English

text_original
    -> Spanish version from the corpus received by our pipeline

text_refined
    -> Spanish version refined by our model
```

------------------------------------------------------------------------

## 15. Shards

The results do not need to be stored in a single enormous JSONL file.

Shards are used instead. A shard is a file containing a group of
results.

Example:

``` python
DEFAULT_SHARD_SIZE = 10_000
```

``` text
part-000000.jsonl
part-000001.jsonl
part-000002.jsonl
...
```

Conceptually:

``` text
part-000000.jsonl -> first 10,000 indices
part-000001.jsonl -> next 10,000
part-000002.jsonl -> next 10,000
```

This makes it easier to work with corpora containing millions of
documents and avoids depending on one extremely large file.

For testing, a small shard size such as 10 can be configured to quickly
verify shard rotation.

------------------------------------------------------------------------

## 16. What Happens if a Document Fails

A failure in one document should not cause all previous processing to be
lost.

``` text
0    -> refined
1    -> refined
...
9887 -> refined
9888 -> error
9889 -> refined
...
```

The failed document's state is recorded, and the pipeline can continue
with subsequent documents according to the implemented logic.

Successfully processed documents remain saved.

------------------------------------------------------------------------

## 17. Subsequent Executions

Suppose the pipeline is first run with:

``` bash
--limit 10
```

and the first 10 documents complete successfully.

In a later execution:

``` bash
--limit 20
```

the system checks the stored state and avoids processing already
completed documents again, continuing with pending documents until the
requested amount of work for the execution is reached.

The purpose of `--limit` is to control how much work is performed,
rather than forcing every execution to begin from index zero.

------------------------------------------------------------------------

## 18. `--overwrite`

`--overwrite` should be used when the dataset output needs to be started
again.

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 10 \
  --overwrite
```

It should be used carefully because it represents a new execution over
the existing output according to the pipeline's reset logic.

For a normal execution that should continue existing work, `--overwrite`
should not be used.

------------------------------------------------------------------------

## 19. Recommended Test

Before processing large numbers of documents:

``` bash
PYTHONPATH=src python -m fineweb_edu_es.refine \
  --dataset tokenhaven \
  --limit 10
```

Verify:

-   that the expected files are created;
-   that `source_index` is correct;
-   that `text_original` is complete;
-   that `text_refined` is actually different when appropriate;
-   that `status` is `refined`;
-   that `error` is `null`;
-   that the counts are reasonable;
-   that chunks are recorded correctly.

Then progressively increase the amount:

``` text
10
100
800
...
```

before starting a large-scale execution.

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
                  Hugging Face datasets
                           |
                           v
                    Read next record
                           |
                           v
             Assign source_dataset/index
                           |
                           v
                  Check state.sqlite3
                           |
                +----------+----------+
                |                     |
        Already processed           Pending
                |                     |
                v                     v
              Skip               Obtain text
                                      |
                                      v
                                 Count tokens
                                      |
                         +------------+------------+
                         |                         |
                    <= 45,000                 > 45,000
                         |                         |
                         v                         v
                      1 chunk              Split into chunks
                         |                         |
                         +------------+------------+
                                      |
                                      v
                            Send chunk to Azure
                                      |
                                      v
                          Receive refined text
                                      |
                                      v
                         Validate length/output
                                      |
                    +-----------------+-----------------+
                    |                                   |
                  valid                               invalid
                    |                                   |
                    |                     Retry with the same prompt
                    |                        and the same chunk
                    |                                   |
                    +-----------------+-----------------+
                                      |
                                      v
                          Technical API error?
                                      |
                         +------------+------------+
                         |                         |
                        No                        Yes
                         |                         |
                         |                 Retries with
                         |               exponential backoff
                         |                         |
                         +------------+------------+
                                      |
                                      v
                          Process all chunks
                                      |
                                      v
                           Join refined texts
                                      |
                                      v
                           Build final record
                                      |
                                      v
                     Save to part-XXXXXX.jsonl
                                      |
                                      v
                         Update state.sqlite3
                                      |
                                      v
                         Documents remaining?
                             |              |
                            Yes             No
                             |              |
                             +--> repeat     v
                                           END
```

------------------------------------------------------------------------

## Summary

The design aims to meet four main objectives:

1.  **Do not lose content:** long documents are split into chunks
    instead of being truncated.
2.  **Do not repeat work:** state tracking identifies documents that
    have already been processed.
3.  **Tolerate failures:** an error in one document or request should
    not destroy previous progress.
4.  **Scale:** shards and incremental processing make it possible to
    progressively process corpora containing millions of documents.
