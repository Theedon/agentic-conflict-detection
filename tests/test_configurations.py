from conflict_detection.configurations import build_messages
from conflict_detection.data import Document, Requirement
from conflict_detection.pairs import Pair
from conflict_detection.retrieval import Retriever

DOC = Document("D", tuple(Requirement(f"D-{i}", "D", t) for i, t in enumerate([
    "send an email when an account is locked",
    "send an sms when an account is locked",
    "if the user was emailed do not send the sms",
    "invoices are issued monthly",
    "reports are exported as pdf",
    "the rate table is visible to brokers",
    "accounts are audited weekly",
], 1)))
PAIR = Pair("D", "D-2", "D-3", DOC.requirements[1].text, DOC.requirements[2].text, "Conflict", None, "conflict", 0.5)


def test_a_sees_only_the_pair():
    m = build_messages("A", PAIR)
    assert "D-2" in m.user and "D-3" in m.user and m.context == []
    assert "Other requirements" not in m.user


def test_b_adds_five_context_requirements_never_the_pair_itself(embedder):
    m = build_messages("B", PAIR, DOC, Retriever(embedder))
    assert len(m.context) == 5
    assert {"D-2", "D-3"}.isdisjoint(h.id for h in m.context)
    assert all(f"Requirement {h.id}: {h.text}" in m.user for h in m.context)


def test_a_and_b_share_the_system_prompt(embedder):
    assert build_messages("A", PAIR).system == build_messages("B", PAIR, DOC, Retriever(embedder)).system
