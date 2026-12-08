import pytest

from conflict_detection.data import Document, Requirement, load
from conflict_detection.deletion import (
    BRIDGE_ROLES,
    VERDICTS,
    deletion_document,
    read_cases,
    without,
)
from conflict_detection.pairs import composite_third_pairs


def test_without_removes_exactly_one_requirement_and_keeps_the_order():
    doc = Document("D", tuple(Requirement(f"D-{i}", "D", f"text {i}") for i in range(1, 5)))
    reduced = without(doc, "D-2")
    assert [r.id for r in reduced.requirements] == ["D-1", "D-3", "D-4"]
    assert reduced.name == doc.name


def test_without_an_unknown_requirement_is_an_error():
    doc = Document("D", (Requirement("D-1", "D", "text"),))
    with pytest.raises(KeyError):
        without(doc, "D-9")


@pytest.fixture(scope="module")
def ds():
    return load()


@pytest.fixture(scope="module")
def cases():
    return read_cases()


def test_case_file_has_the_eight_cases_once_each(cases):
    assert [c.case for c in cases] == [f"D{i}" for i in range(1, 9)]


def test_every_case_is_labelled(cases):
    for c in cases:
        assert c.gold in VERDICTS, c.case
        assert c.bridge_role in BRIDGE_ROLES, c.case


def test_cases_match_the_composite_groups_of_the_answer_key(ds, cases):
    """The pair and the bridge-rule pair are labelled conflicts; the pair and the bridge are the
    group's unlabelled third pair. Each group gives two cases, one per bridge role."""
    labelled = {(c.doc, c.pair) for c in ds.conflicts}
    third_pairs = composite_third_pairs(ds.conflicts)
    for c in cases:
        assert (c.doc, frozenset((c.id_1, c.id_2))) in labelled, c.case
        assert (c.doc, frozenset((c.bridge, c.id_2))) in labelled, c.case
        assert frozenset((c.id_1, c.bridge)) in third_pairs, c.case
    by_group = {}
    for c in cases:
        by_group.setdefault((c.doc, c.id_2), []).append(c.bridge_role)
    assert all(sorted(roles) == sorted(BRIDGE_ROLES) for roles in by_group.values())


def test_deletion_document_is_the_original_minus_only_the_bridge(ds, cases):
    for c in cases:
        original = ds.documents[c.doc]
        reduced = deletion_document(c, ds)
        assert reduced.requirements == tuple(r for r in original.requirements if r.id != c.bridge), c.case
        assert len(reduced.requirements) == len(original.requirements) - 1
        assert {c.id_1, c.id_2} <= {r.id for r in reduced.requirements}
