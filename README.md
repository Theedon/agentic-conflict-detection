# Agentic Conflict Detection

Code for the CSI 5187 (uOttawa, Fall 2026) project **"Agentic LLM-Driven Detection of Requirement Conflicts"**.

Each candidate pair of natural-language requirements gets a verdict (**Conflict**, **No conflict** or **Undetermined**) with a justification that cites the requirements it relies on. Three configurations are compared on the Fazelnia et al. (RE 2024) dataset:

- **A:** a single LLM call on the pair alone.
- **B:** the pair plus retrieved context requirements, in a single LLM call.
- **C:** the same context, then an analyzer–verifier loop (at most 2 send-backs), where the analyzer may retrieve more context.

An external baseline (Wang et al., PLOS ONE 2026) judges the same pairs.

## Status

Done so far: the dataset loader, the evaluation pair set and the context retriever, with tests.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

## Evaluation pair set

Every configuration and the baseline are scored on the same fixed pairs, in `data/pairs/`:

- `pairs_test.jsonl`: 97 conflicts and 291 hard negatives from the six test documents.
- `pairs_dev.jsonl`: 26 conflicts and 78 hard negatives from Coffee Machine.

Each line is one pair: `doc`, `id_1`, `id_2`, `text_1`, `text_2`, `gold` (the answer key's label, `Conflict` or `No conflict`), `conflict_type` (the dataset's detailed label, where it has one), `kind` (`conflict` or `hard_negative`) and `similarity` (cosine similarity of the two requirements' embeddings).

A document contributes all its conflicts plus three hard negatives per conflict: its most similar non-conflicting pairs. Near-duplicate pairs (character overlap ≥ 0.95) are skipped, as is the unlabelled third pair of each composite group, which can reasonably be read as a conflict when the third requirement is taken into account. `build_report.json` lists every skipped pair. The files are built with `uv run python scripts/build_pairs.py` and are frozen once any system has run on them. They were rebuilt once before that, when the loader started decoding Excel character escapes in 13 P6 and P10 texts; the corrected texts changed one P6 hard negative (P6-84/P6-85 replaced by P6-63/P6-67).

## Context retriever

`conflict_detection.retrieval.retrieve(query, document, k=5, exclude_ids=())` returns the `k` requirements of `document` most similar to `query`, as `(id, text, score)`. The query can be any text, and the document can be a modified copy (for example, with a bridge requirement deleted). Embeddings come from `sentence-transformers/all-mpnet-base-v2`, pinned to one revision and run on the CPU, and are cached per document.

## Layout

```
data/raw/fazelnia2024nli/   the dataset as released (see data/raw/fazelnia2024nli/ATTRIBUTION.md)
src/conflict_detection/
  data.py                   loads and cleans the dataset
  embeddings.py             the pinned sentence-embedding model
  pairs.py                  builds the evaluation pair set
  retrieval.py              the context retriever
data/pairs/                 the frozen evaluation pair set
scripts/build_pairs.py      builds data/pairs/ (run once)
tests/
```

Planned modules (added as they are built): LLM client with on-disk cache, prompts, configurations A/B/C, deletion tests, metrics and McNemar tests, Wang baseline.

## Reproducibility rules

- **Prompts and code are frozen before any run on the test documents.** Coffee Machine is the only document used for development.
- **The evaluation pair set is built once and frozen** before any system run.
- **One pinned Gemini model, temperature 0, thinking off,** for every configuration and role.
- **Every LLM call is cached on disk,** keyed on prompt and model. The cache entry keeps the original call's tokens and latency, so re-runs are free and reproducible.
- **Every reported number can be recomputed** from the stored run logs.
