# Agentic Conflict Detection

Code for the CSI 5187 (uOttawa, Fall 2026) project **"Agentic LLM-Driven Detection of Requirement Conflicts"**.

Each candidate pair of natural-language requirements gets a verdict (**Conflict**, **No conflict** or **Undetermined**) with a justification that cites the requirements it relies on. Three configurations are compared on the Fazelnia et al. (RE 2024) dataset:

- **A:** a single LLM call on the pair alone.
- **B:** the pair plus retrieved context requirements, in a single LLM call.
- **C:** the same context, then an analyzer–verifier loop (at most 2 send-backs), where the analyzer may retrieve more context.

An external baseline, TSRCDF-SS (Wang et al., PLOS ONE 2026), judges the same pairs.

## Frozen setup

The prompts, code and settings used on the test documents are tagged `freeze-v1`.

| | |
|---|---|
| LLM | `gemini-3.6-flash`, for every configuration and role |
| Temperature | 0 |
| Thinking level | `minimal`, the lowest this model allows; thinking tokens are logged on every call |
| Maximum output | 1024 tokens |
| Context | 5 requirements for B and for C's first analysis; up to 5 more per retrieval in C |
| Send-backs in C | at most 2 |
| Embedding model | `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130` |
| Prompt hash | `225eeeebd19d` (over every file in `prompts/`; stored in each record) |

## Results

- [`results/test_results.md`](results/test_results.md): precision, recall, F1, tokens and cost per system on the 388 test pairs, McNemar's tests, and F1 per document.
- [`results/rq2_cases.md`](results/rq2_cases.md): the eight composite conflicts, with and without their bridge requirement.

`scripts/evaluate.py` recomputes both from the stored records, without calling the API.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

Running a configuration needs a Gemini API key, as `GEMINI_API_KEY` in the environment or in `.env`.

## Running a configuration

```
uv run python scripts/run_config.py --config C --split test
```

- `--config` is `A`, `B` or `C`.
- `--split` is `dev`, `test` or `deletion`.
- `--limit N` runs only the first N pairs, `--max-cost` sets the spending cap for the run in USD (default 2.00), and `--hide-scores` prints only the number of pairs and failures.

Each pair is judged on its own. The run writes one record per pair to `runs/<split>/<config>.jsonl`, with the verdict, justification, prompts, tokens, cost, model version, prompt hash and commit. C's records also hold every analyzer and verifier call and every retrieval.

The final records are committed in `runs/test/` and `runs/deletion/`. `runs/dev/C.jsonl` (C on the development pairs with the frozen setup) and `runs/exploratory/` are committed too, so the exploratory comparison can be recomputed. The A, B and C test answers date from 9 December 2026, except for the six pairs added by the hard-negative replacement, which were run on 10 December. The test files were then rebuilt over the full pair set from the saved answers, so every record carries the rebuild's time and commit, and `cached` is true for the answers that were reused. Their tokens, cost and latency are those of the original calls.

### Exploratory runs

`--thinking-level` (`minimal`, `low`, `medium` or `high`) and `--max-output-tokens` default to the frozen values in `config.py`. A run with any other value is exploratory and is not part of the reported results. It writes to `runs/exploratory/<split>/<config>_thinking-<level>_max-<tokens>.jsonl` and never to `runs/<split>/`, its records carry the values used, and its calls have their own cache entries. Raise `--max-output-tokens` with the thinking level, because thinking tokens may count towards the output limit.

```
uv run python scripts/run_config.py --config C --split dev --thinking-level high --max-output-tokens 8192
```

## Deletion cases

`data/rq2/deletion_cases.jsonl` lists eight composite conflicts whose bridge requirement is deleted. Each case judges its pair, exactly as in the test set, against the document without the bridge. `gold` is the verdict the pair deserves once the bridge is gone, and is scored by exact match. The reduced documents are built in code from the dataset.

## External baseline

```
uv run python scripts/run_tsrcdf.py --seed 1
```

TSRCDF-SS is a trained classifier: two fine-tuned sentence encoders (SBERT and SimCSE) and a feed-forward network that labels a pair Conflict or Neutral, scored here as No conflict. This is our own PyTorch implementation, because the authors' released main script does not run. Settings follow the paper, then the released code where the paper is silent. `tsrcdf.py` marks the source of each one.

- **Training data:** 90% of the CN pairs and every Coffee Machine pair. CN is downloaded from the authors' repository on first use. It has no licence, so it isn't redistributed here.
- **Build check:** macro-F1 on the other 10% of CN must reach 95% (the paper reports 99.3%), or no test pair is predicted.
- **Seeds:** seed 1 is the reported result. Other seeds only show how much it varies.
- `--predict-only` reuses a seed's saved model, and `--hide-scores` prints only the number of pairs predicted.

The model and its training log go to `models/tsrcdf/seed<N>/`, and the predictions to `runs/test/TSRCDF-SS_seed<N>.jsonl`. Training one seed takes about 45 minutes on an 8 GB GPU. If loading a model fails offline, set `USE_HUB_KERNELS=0`.

## Evaluation pair set

Every configuration and the baseline are scored on the same fixed pairs, in `data/pairs/`:

- `pairs_test.jsonl`: 97 conflicts and 291 hard negatives from the six test documents.
- `pairs_dev.jsonl`: 26 conflicts and 78 hard negatives from Coffee Machine.

Each line is one pair: `doc`, `id_1`, `id_2`, `text_1`, `text_2`, `gold` (the answer key's label, `Conflict` or `No conflict`), `conflict_type` (the dataset's detailed label, where it has one), `kind` (`conflict` or `hard_negative`) and `similarity` (cosine similarity of the two requirements' embeddings).

A document contributes all its conflicts plus three hard negatives per conflict: its most similar non-conflicting pairs. Near-duplicate pairs (character overlap ≥ 0.95) are skipped, as is the unlabelled third pair of each composite group, which can reasonably be read as a conflict when the third requirement is taken into account. `build_report.json` lists every skipped pair. The files are built with `uv run python scripts/build_pairs.py`.

After `freeze-v1`, a manual review of the hard negatives, done before anyone looked at the test verdicts, replaced 6 of the 291 test pairs with the next most similar ones. The six removed pairs can be read as conflicts the answer key misses; `removed_negatives.json` gives the reason for each. Prompts, code and settings for the configurations did not change. The files had been rebuilt once before any run, when the loader started decoding Excel character escapes in 13 P6 and P10 texts; the corrected texts changed one P6 hard negative (P6-84/P6-85 replaced by P6-63/P6-67).

## Results

```
uv run python scripts/evaluate.py
```

Scores the test records in `runs/test/` and writes `results/test_results.md` and `results/test_results.json`: precision, recall, F1, Undetermined counts, tokens, calls and cost per system, F1 per document, and McNemar's tests for A vs B, B vs C, A vs C and C vs TSRCDF-SS seed 1. It also writes `results/rq2_cases.md` and `.json`: for each of the 8 composite pairs, whether the bridge was in the context, and each configuration's verdict with and without the bridge.

Undetermined counts as No conflict and a failed call as wrong. McNemar's test is the exact two-sided version, which uses only the pairs exactly one of the two systems got right.

## Context retriever

`conflict_detection.retrieval.retrieve(query, document, k=5, exclude_ids=())` returns the `k` requirements of `document` most similar to `query`, as `(id, text, score)`. The query can be any text, and the document can be a modified copy (for example, with a bridge requirement deleted). Embeddings come from `sentence-transformers/all-mpnet-base-v2`, pinned to one revision and run on the CPU, and are cached per document.

## Layout

```
data/raw/fazelnia2024nli/   the dataset as released (see data/raw/fazelnia2024nli/ATTRIBUTION.md)
data/pairs/                 the evaluation pair set
data/rq2/                   the deletion cases
prompts/                    every prompt, one file each
src/conflict_detection/
  config.py                 the shared settings
  data.py                   loads and cleans the dataset
  embeddings.py             the pinned sentence-embedding model
  pairs.py                  builds the evaluation pair set
  retrieval.py              the context retriever
  llm.py                    the Gemini client: output models, cache, retries, spending cap
  configurations.py         the messages of A and B
  agent.py                  C's analyzer and verifier calls, retrieval and records
  loop.py                   C's analyzer–verifier loop
  deletion.py               the deletion cases and their documents
  scoring.py                scores records against the answer key; McNemar's test
  tsrcdf.py                 the external baseline: encoders, loss, classifier and training
scripts/build_pairs.py      builds data/pairs/ (run once)
scripts/run_config.py       runs a configuration
scripts/run_tsrcdf.py       trains the external baseline and predicts the test pairs
scripts/evaluate.py         scores the test runs into results/
results/                    the test results: per system, McNemar's tests, F1 per document
tests/
```

## Reproducibility rules

- **Prompts and code are frozen before any run on the test documents.** Coffee Machine is the only document used for development.
- **The evaluation pair set is built once and frozen** before any system run. The hard negatives and the deletion labels are also checked by hand, without seeing any system's verdicts; a correction from those checks is its own commit.
- **One Gemini model, temperature 0, minimal thinking,** for every configuration and role.
- **Every successful LLM call is cached on disk,** keyed on the model and the full request. The cache entry keeps the original call's tokens and latency, so re-runs are free and reproducible.
- **Every reported number can be recomputed** from the stored run logs.
