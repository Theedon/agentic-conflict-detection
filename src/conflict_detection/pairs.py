"""Build the fixed evaluation pair set: every labelled conflict plus hard negatives.

Scoring every pair of a document would be dominated by easy non-conflicts (under 1% of pairs
conflict), so each document contributes all of its conflicts plus, for each conflict, three
non-conflicting pairs chosen because their two requirements are the most similar in that
document. These hard negatives are the pairs most likely to be mistaken for conflicts.

Three kinds of non-conflicting pair are never used as hard negatives:
- near-duplicates (almost the same sentence), which are trivially not conflicts;
- the unlabelled third pair of each composite group. A composite conflict links three
  requirements, and the answer key labels only two of the three pairs. Read with the third
  requirement as context, the remaining pair can reasonably be called a conflict, so scoring
  it as "No conflict" would penalise a defensible answer;
- pairs removed after a manual review found that they can be read as conflicts the answer key
  misses (`data/pairs/removed_negatives.json`). The next most similar pair takes their place.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path

from conflict_detection.data import Conflict, Dataset, Document, Requirement
from conflict_detection.embeddings import Embedder

NEGATIVES_PER_CONFLICT = 3
NEAR_DUPLICATE_THRESHOLD = 0.95


@dataclass(frozen=True)
class Pair:
    doc: str
    id_1: str
    id_2: str
    text_1: str
    text_2: str
    gold: str  # answer-key label: "Conflict" or "No conflict"
    conflict_type: str | None  # the dataset's detailed label, where it has one; None for negatives
    kind: str  # "conflict" or "hard_negative"
    similarity: float  # cosine similarity of the two requirements' embeddings


@dataclass
class DocumentReport:
    doc: str
    conflicts: int
    hard_negatives: int
    skipped_near_duplicates: list[tuple[str, str]] = field(default_factory=list)
    skipped_composite_third_pairs: list[tuple[str, str]] = field(default_factory=list)
    removed_after_review: list[tuple[str, str]] = field(default_factory=list)
    lowest_negative_similarity: float | None = None


def overlap(a: str, b: str) -> float:
    """Character overlap of two texts, ignoring case and spacing (0 = nothing shared, 1 = identical)."""
    return difflib.SequenceMatcher(None, " ".join(a.lower().split()), " ".join(b.lower().split())).ratio()


def composite_third_pairs(conflicts: Iterable[Conflict]) -> set[frozenset[str]]:
    """The unlabelled pair of each composite group.

    Two composite conflicts that share one requirement form a group of three; the third pair
    is the other two requirements.
    """
    composite = [c.pair for c in conflicts if c.type and c.type.startswith("Composit")]
    third = set()
    for a, b in combinations(composite, 2):
        if len(a & b) == 1:
            third.add(a ^ b)
    return third


def _id_number(req_id: str) -> int:
    return int(req_id.rsplit("-", 1)[1])


def _pair(r1: Requirement, r2: Requirement, similarity: float, conflict: Conflict | None) -> Pair:
    r1, r2 = sorted((r1, r2), key=lambda r: _id_number(r.id))
    return Pair(
        doc=r1.doc,
        id_1=r1.id,
        id_2=r2.id,
        text_1=r1.text,
        text_2=r2.text,
        gold="Conflict" if conflict else "No conflict",
        conflict_type=conflict.type if conflict else None,
        kind="conflict" if conflict else "hard_negative",
        similarity=round(similarity, 4),
    )


def build_document_pairs(
    document: Document,
    conflicts: list[Conflict],
    embedder: Embedder,
    negatives_per_conflict: int = NEGATIVES_PER_CONFLICT,
    near_duplicate_threshold: float = NEAR_DUPLICATE_THRESHOLD,
    removed: Collection[frozenset[str]] = (),
) -> tuple[list[Pair], DocumentReport]:
    """All of a document's conflicts (in ID order), then its hard negatives (most similar first)."""
    reqs = document.requirements
    sims = embedder.encode([r.text for r in reqs])
    sims = sims @ sims.T
    index = {r.id: i for i, r in enumerate(reqs)}
    by_pair = {c.pair: c for c in conflicts}
    third = composite_third_pairs(conflicts)
    report = DocumentReport(doc=document.name, conflicts=len(conflicts), hard_negatives=0)

    positives = []
    for c in sorted(conflicts, key=lambda c: sorted(_id_number(i) for i in c.pair)):
        i, j = (index[x] for x in c.pair)
        positives.append(_pair(reqs[i], reqs[j], float(sims[i, j]), c))

    candidates = sorted(
        ((float(sims[i, j]), i, j) for i, j in combinations(range(len(reqs)), 2)),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    wanted = negatives_per_conflict * len(conflicts)
    negatives = []
    for sim, i, j in candidates:
        if len(negatives) == wanted:
            break
        ids = frozenset((reqs[i].id, reqs[j].id))
        if ids in by_pair:
            continue
        ordered = tuple(sorted(ids, key=_id_number))
        if ids in third:
            report.skipped_composite_third_pairs.append(ordered)
            continue
        if overlap(reqs[i].text, reqs[j].text) >= near_duplicate_threshold:
            report.skipped_near_duplicates.append(ordered)
            continue
        if ids in removed:
            report.removed_after_review.append(ordered)
            continue
        negatives.append(_pair(reqs[i], reqs[j], sim, None))

    if len(negatives) < wanted:
        raise ValueError(f"{document.name}: only {len(negatives)} hard negatives available, {wanted} needed")
    report.hard_negatives = len(negatives)
    report.lowest_negative_similarity = negatives[-1].similarity if negatives else None
    return positives + negatives, report


def build_pair_set(
    dataset: Dataset, documents: Iterable[str], embedder: Embedder, removed: Collection[frozenset[str]] = ()
) -> tuple[list[Pair], list[DocumentReport]]:
    pairs, reports = [], []
    for name in documents:
        doc_pairs, report = build_document_pairs(
            dataset.documents[name], dataset.conflicts_in(name), embedder, removed=removed
        )
        pairs += doc_pairs
        reports.append(report)
    return pairs, reports


def read_removed(path: Path) -> set[frozenset[str]]:
    """The pairs a manual review removed from the hard negatives."""
    return {frozenset(entry["pair"]) for entry in json.loads(path.read_text(encoding="utf-8"))}


def write_jsonl(pairs: Iterable[Pair], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[Pair]:
    with path.open(encoding="utf-8") as f:
        return [Pair(**json.loads(line)) for line in f if line.strip()]
