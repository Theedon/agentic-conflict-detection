"""The loader must reproduce the counts reported in the proposal; every later number depends on it."""

import re

import pytest

from conflict_detection.data import DEV_DOCUMENT, TEST_DOCUMENTS, load


@pytest.fixture(scope="module")
def ds():
    return load()


def test_proposal_totals(ds):
    assert sum(len(d.requirements) for d in ds.documents.values()) == 446
    assert sum(d.n_pairs for d in ds.documents.values()) == 16_835
    assert len(ds.conflicts) == 123


def test_test_split(ds):
    assert sum(ds.documents[d].n_pairs for d in TEST_DOCUMENTS) == 16_645
    assert sum(len(ds.conflicts_in(d)) for d in TEST_DOCUMENTS) == 97
    assert ds.documents[DEV_DOCUMENT].n_pairs == 190


@pytest.mark.parametrize("doc, n_reqs, n_conflicts", [
    ("P2", 65, 13), ("P6", 95, 15), ("P10", 68, 13), ("Broker", 45, 13),
    ("ETCS", 44, 23), ("Library", 109, 20), ("Coffee", 20, 26),
])
def test_per_document_counts(ds, doc, n_reqs, n_conflicts):
    # ETCS: 64 rows but 44 unique texts, and 34 conflict rows collapse to 23 pairs (incl. a dropped self-pair).
    assert len(ds.documents[doc].requirements) == n_reqs
    assert len(ds.conflicts_in(doc)) == n_conflicts


def test_conflicts_are_within_document_pairs_of_known_ids(ds):
    for c in ds.conflicts:
        assert len(c.pair) == 2
        for req_id in c.pair:
            assert ds.documents[c.doc].by_id(req_id).doc == c.doc


def test_ids_are_unique_and_stable(ds):
    ids = [r.id for d in ds.documents.values() for r in d.requirements]
    assert len(ids) == len(set(ids))
    # IDs used in the walkthrough PDF and the deletion-test case table.
    assert "account lock notification email" in ds.documents["Broker"].by_id("Broker-2").text
    assert "SMS" in ds.documents["Broker"].by_id("Broker-3").text
    assert "local database" in ds.documents["P2"].by_id("P2-40").text


def test_composite_conflicts_form_four_triples(ds):
    composite = [c for c in ds.conflicts if c.type == "Composit-Negation"]
    assert len(composite) == 8
    by_doc: dict[str, set[str]] = {}
    for c in composite:
        by_doc.setdefault(c.doc, set()).update(c.pair)
    assert sorted(by_doc) == ["Broker", "P10", "P2", "P6"]
    assert all(len(members) == 3 for members in by_doc.values())


def test_excel_escapes_are_decoded(ds):
    # P6 and P10 store "product's" as "product_x0092_s"; the loader must give back the apostrophe.
    texts = [r.text for d in ds.documents.values() for r in d.requirements]
    assert not any(re.search(r"_x[0-9A-Fa-f]{4}_|[\u0080-\u009f]", t) for t in texts)
    assert any(t.startswith("The product’s Look and Feel") for t in texts)
