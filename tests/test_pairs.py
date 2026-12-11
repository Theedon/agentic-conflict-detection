"""Pair-set construction, and checks on the frozen pair-set files the experiments use."""

from collections import Counter
from pathlib import Path

import pytest

from conflict_detection.data import (
    DEV_DOCUMENT,
    TEST_DOCUMENTS,
    Conflict,
    Document,
    Requirement,
    load,
)
from conflict_detection.pairs import (
    build_document_pairs,
    composite_third_pairs,
    overlap,
    read_jsonl,
    read_removed,
)

PAIRS_DIR = Path(__file__).resolve().parents[1] / "data" / "pairs"


def _doc(*texts, name="D"):
    return Document(name=name, requirements=tuple(Requirement(f"{name}-{i}", name, t) for i, t in enumerate(texts, 1)))


def _conflict(a, b, ctype=None):
    return Conflict(doc="D", pair=frozenset((f"D-{a}", f"D-{b}")), type=ctype)


def test_composite_third_pair_is_the_unlabelled_pair_of_the_group():
    conflicts = [_conflict(2, 4, "Composit-Negation"), _conflict(3, 4, "Composit-Negation"), _conflict(1, 5, "Negation")]
    assert composite_third_pairs(conflicts) == {frozenset(("D-2", "D-3"))}


def test_hard_negatives_skip_conflicts_near_duplicates_and_third_pairs(embedder):
    doc = _doc(
        "alpha beta gamma delta",            # 1
        "alpha beta gamma delta.",           # 2  near-duplicate of 1
        "alpha beta gamma epsilon",          # 3
        "alpha beta zeta epsilon",           # 4
        "alpha beta zeta eta",               # 5
        "theta iota kappa lambda",           # 6
    )
    conflicts = [_conflict(3, 6, "Composit-Negation"), _conflict(4, 6, "Composit-Negation")]  # third pair: 3-4
    pairs, report = build_document_pairs(doc, conflicts, embedder)

    negatives = [p for p in pairs if p.kind == "hard_negative"]
    assert len(negatives) == 6
    chosen = {(p.id_1, p.id_2) for p in negatives}
    assert ("D-1", "D-2") not in chosen and ("D-3", "D-4") not in chosen
    assert report.skipped_composite_third_pairs == [("D-3", "D-4")]
    assert report.skipped_near_duplicates == [("D-1", "D-2")]
    assert all(overlap(p.text_1, p.text_2) < 0.95 for p in negatives)
    assert [p.similarity for p in negatives] == sorted((p.similarity for p in negatives), reverse=True)


def test_a_removed_pair_is_replaced_by_the_next_most_similar(embedder):
    doc = _doc("alpha beta gamma delta", "alpha beta gamma epsilon", "alpha beta zeta eta", "alpha theta iota kappa", "lambda mu")
    before, _ = build_document_pairs(doc, [_conflict(4, 5)], embedder, negatives_per_conflict=4)
    negatives = [(p.id_1, p.id_2) for p in before if p.kind == "hard_negative"]
    after, report = build_document_pairs(
        doc, [_conflict(4, 5)], embedder, negatives_per_conflict=3, removed={frozenset(negatives[1])}
    )
    assert [(p.id_1, p.id_2) for p in after if p.kind == "hard_negative"] == [negatives[0], *negatives[2:]]
    assert report.removed_after_review == [negatives[1]]


def test_too_few_candidates_is_an_error(embedder):
    with pytest.raises(ValueError):
        build_document_pairs(_doc("a b", "c d", "e f"), [_conflict(1, 2)], embedder, negatives_per_conflict=3)


def test_real_dataset_composite_groups():
    ds = load()
    third = {pair for d in TEST_DOCUMENTS for pair in composite_third_pairs(ds.conflicts_in(d))}
    assert third == {
        frozenset(p) for p in [("P2-40", "P2-41"), ("P6-75", "P6-76"), ("P10-53", "P10-54"), ("Broker-2", "Broker-3")]
    }


# The frozen files: every experiment is scored on these, so they must keep matching the answer key.

@pytest.fixture(scope="module")
def ds():
    return load()


@pytest.mark.parametrize("split, docs, n_conflicts", [("test", TEST_DOCUMENTS, 97), ("dev", (DEV_DOCUMENT,), 26)])
def test_frozen_pair_set(ds, split, docs, n_conflicts):
    pairs = read_jsonl(PAIRS_DIR / f"pairs_{split}.jsonl")
    keys = [(p.doc, frozenset((p.id_1, p.id_2))) for p in pairs]
    assert len(keys) == len(set(keys)), "a pair appears twice"

    conflicts = {(c.doc, c.pair) for d in docs for c in ds.conflicts_in(d)}
    assert {k for k, p in zip(keys, pairs) if p.kind == "conflict"} == conflicts
    assert len(conflicts) == n_conflicts

    per_doc = Counter(p.doc for p in pairs if p.kind == "hard_negative")
    assert per_doc == {d: 3 * len(ds.conflicts_in(d)) for d in docs}

    removed = read_removed(PAIRS_DIR / "removed_negatives.json")
    third = {(d, t) for d in docs for t in composite_third_pairs(ds.conflicts_in(d))}
    for key, p in zip(keys, pairs):
        doc = ds.documents[p.doc]
        assert (p.text_1, p.text_2) == (doc.by_id(p.id_1).text, doc.by_id(p.id_2).text)
        assert p.gold == ("Conflict" if p.kind == "conflict" else "No conflict")
        if p.kind == "hard_negative":
            assert key not in conflicts and key not in third and key[1] not in removed
            assert overlap(p.text_1, p.text_2) < 0.95
