"""Build the frozen evaluation pair sets and a report of what was skipped.

Usage: uv run python scripts/build_pairs.py

Writes data/pairs/pairs_test.jsonl, data/pairs/pairs_dev.jsonl and data/pairs/build_report.json.
The pairs listed in data/pairs/removed_negatives.json are left out and replaced by the next most
similar ones. The pair sets are frozen: if one changes, every system must judge the new pairs.
"""

import json
from dataclasses import asdict
from pathlib import Path

from conflict_detection.data import DEV_DOCUMENT, TEST_DOCUMENTS, load
from conflict_detection.embeddings import MODEL_NAME, MODEL_REVISION, SbertEmbedder
from conflict_detection.pairs import (
    NEAR_DUPLICATE_THRESHOLD,
    NEGATIVES_PER_CONFLICT,
    build_pair_set,
    read_removed,
    write_jsonl,
)

OUT = Path(__file__).resolve().parents[1] / "data" / "pairs"


def main() -> None:
    dataset = load()
    embedder = SbertEmbedder()
    removed = read_removed(OUT / "removed_negatives.json")
    summary = {
        "embedding_model": MODEL_NAME,
        "embedding_revision": MODEL_REVISION,
        "negatives_per_conflict": NEGATIVES_PER_CONFLICT,
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "splits": {},
    }
    for split, docs in [("test", TEST_DOCUMENTS), ("dev", (DEV_DOCUMENT,))]:
        pairs, reports = build_pair_set(dataset, docs, embedder, removed)
        write_jsonl(pairs, OUT / f"pairs_{split}.jsonl")
        summary["splits"][split] = [asdict(r) for r in reports]
        n_conf = sum(p.kind == "conflict" for p in pairs)
        print(f"{split}: {n_conf} conflicts + {len(pairs) - n_conf} hard negatives = {len(pairs)} pairs")
        for r in reports:
            print(
                f"  {r.doc:8s} {r.conflicts:3d} + {r.hard_negatives:3d}"
                f"  near-duplicates skipped {len(r.skipped_near_duplicates)}"
                f"  composite third pairs skipped {len(r.skipped_composite_third_pairs)}"
                f"  removed after review {len(r.removed_after_review)}"
                f"  lowest negative similarity {r.lowest_negative_similarity}"
            )
    (OUT / "build_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
