# Agentic Conflict Detection

Code for the CSI 5187 (uOttawa, Fall 2026) project **"Agentic LLM-Driven Detection of Requirement Conflicts"**.

Each candidate pair of natural-language requirements gets a verdict (**Conflict**, **No conflict** or **Undetermined**) with a justification that cites the requirements it relies on. Three configurations are compared on the Fazelnia et al. (RE 2024) dataset:

- **A:** a single LLM call on the pair alone.
- **B:** the pair plus retrieved context requirements, in a single LLM call.
- **C:** the same context, then an analyzer–verifier loop (at most 2 send-backs), where the analyzer may retrieve more context.

An external baseline (Wang et al., PLOS ONE 2026) judges the same pairs.

## Status

Scaffolded. Done so far: the dataset loader (`conflict_detection.data`) with tests.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run pytest
```

## Layout

```
data/raw/fazelnia2024nli/   the dataset as released (see data/raw/fazelnia2024nli/ATTRIBUTION.md)
src/conflict_detection/
  data.py                   loads and cleans the dataset (done)
tests/
```

Planned modules (added as they are built): evaluation pair set, context retriever, LLM client with on-disk cache, prompts, configurations A/B/C, deletion tests, metrics and McNemar tests, Wang baseline.

## Reproducibility rules

- **Prompts and code are frozen before any run on the test documents.** Coffee Machine is the only document used for development.
- **The evaluation pair set is built once and frozen** before any system run.
- **One pinned Gemini model, temperature 0, thinking off,** for every configuration and role.
- **Every LLM call is cached on disk,** keyed on prompt and model. The cache entry keeps the original call's tokens and latency, so re-runs are free and reproducible.
- **Every reported number can be recomputed** from the stored run logs.
