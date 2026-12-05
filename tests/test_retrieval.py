from conflict_detection.data import Document, Requirement
from conflict_detection.retrieval import Retriever


def _doc(*texts, name="D"):
    return Document(name=name, requirements=tuple(Requirement(f"{name}-{i}", name, t) for i, t in enumerate(texts, 1)))


DOC = _doc(
    "the system shall send an email when an account is locked",
    "the system shall send an sms when an account is locked",
    "users who received the email shall not receive the sms",
    "reports are exported as pdf files",
    "the coffee machine heats water to 90 degrees",
)


def test_returns_most_similar_first_and_respects_k(embedder):
    hits = Retriever(embedder).retrieve("send an sms when locked", DOC, k=2)
    assert [h.id for h in hits] == ["D-2", "D-1"]
    assert hits[0].score >= hits[1].score


def test_excluded_ids_never_returned(embedder):
    hits = Retriever(embedder).retrieve("send an sms when locked", DOC, k=5, exclude_ids={"D-1", "D-2"})
    assert {h.id for h in hits} == {"D-3", "D-4", "D-5"}


def test_modified_document_copy_is_respected(embedder):
    # A deletion test removes the bridge requirement; it must not come back from the cache of the full document.
    retriever = Retriever(embedder)
    retriever.retrieve("email", DOC)
    without_bridge = Document(name="D", requirements=tuple(r for r in DOC.requirements if r.id != "D-1"))
    assert "D-1" not in {h.id for h in retriever.retrieve("email", without_bridge, k=5)}


def test_document_embeddings_are_cached(embedder):
    retriever = Retriever(embedder)
    retriever.retrieve("email", DOC)
    retriever.retrieve("sms", DOC)
    assert embedder.calls == 3  # the document once, then one call per query
