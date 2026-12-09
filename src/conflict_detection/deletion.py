"""Deletion tests: composite conflicts with their bridge requirement removed.

A composite conflict links three requirements: a pair conflicts only because of a third, the
bridge. Each deletion case takes one labelled pair of such a group and removes the bridge from a
copy of the pair's document, so the conflict's support is gone. The case's gold label is the
verdict the pair deserves once the bridge is deleted. Deletion verdicts are scored by exact match,
so a correct "Undetermined" counts as right.

The cases are listed in `data/rq2/deletion_cases.jsonl`. The reduced documents are never stored:
they are rebuilt here from the dataset, so the only change from the original is the deletion.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from conflict_detection.data import Dataset, Document
from conflict_detection.pairs import Pair

DEFAULT_CASES = Path(__file__).resolve().parents[2] / "data" / "rq2" / "deletion_cases.jsonl"

VERDICTS = ("Conflict", "No conflict", "Undetermined")
BRIDGE_ROLES = ("makes the rule's condition true", "is what the rule forbids")


@dataclass(frozen=True)
class DeletionCase:
    case: str  # e.g. "D7"
    doc: str
    id_1: str
    id_2: str  # the "if X then not Y" rule of the group
    bridge: str  # the requirement deleted from the document
    bridge_role: str
    gold: str  # the verdict the pair deserves once the bridge is deleted


def read_cases(path: Path | str = DEFAULT_CASES) -> list[DeletionCase]:
    with Path(path).open(encoding="utf-8") as f:
        return [DeletionCase(**json.loads(line)) for line in f if line.strip()]


def without(document: Document, req_id: str) -> Document:
    """The document with one requirement removed and everything else, order included, unchanged."""
    kept = tuple(r for r in document.requirements if r.id != req_id)
    if len(kept) == len(document.requirements):
        raise KeyError(f"{req_id} is not in {document.name}")
    return Document(name=document.name, requirements=kept)


def deletion_document(case: DeletionCase, dataset: Dataset) -> Document:
    return without(dataset.documents[case.doc], case.bridge)


def deletion_pair(case: DeletionCase, test_pairs: Iterable[Pair]) -> Pair:
    """The case's pair exactly as in the test set (same texts, same order), with the case's gold label.

    Keeping the order means the only difference between a case and its full-document run is the
    deleted bridge.
    """
    (pair,) = [p for p in test_pairs if (p.id_1, p.id_2) == (case.id_1, case.id_2)]
    return replace(pair, gold=case.gold, kind="deletion")
