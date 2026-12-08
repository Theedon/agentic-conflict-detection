"""Configuration C's building blocks: messages, retrieval routes, output models and records."""

import pytest
from c_fixtures import DOC, PAIR, ScriptedClient, accept, answer
from pydantic import ValidationError

from conflict_detection import config
from conflict_detection.agent import (
    ROUTE_ANALYZER,
    ROUTE_INITIAL,
    AnalyzerAnswerOutput,
    AnalyzerOutput,
    Proposal,
    Review,
    VerifierOutput,
    analyzer_messages,
    ask_analyzer,
    ask_verifier,
    record,
    retrieve_more,
    start,
    verifier_checks,
    verifier_messages,
)
from conflict_detection.configurations import build_messages, load_prompt
from conflict_detection.llm import cache_key, request_body, wire_schema
from conflict_detection.retrieval import Retriever


@pytest.fixture
def retriever(embedder):
    return Retriever(embedder)


def test_first_analyzer_pass_starts_exactly_where_b_does(retriever):
    state = start(PAIR, DOC, retriever)
    b = build_messages("B", PAIR, DOC, retriever)
    system, user = analyzer_messages(state)
    assert user == b.user
    assert system.startswith(b.system) and load_prompt("analyzer.txt") in system
    assert [(r.route, r.ids) for r in state.retrievals] == [(ROUTE_INITIAL, [h.id for h in b.context])]


def test_extra_retrieval_shows_only_new_requirements_under_its_query(retriever):
    state = start(PAIR, DOC, retriever)
    hits = retrieve_more(state, retriever, "email sent on lock", ROUTE_ANALYZER)
    assert 0 < len(hits) <= config.K_CONTEXT
    assert {h.id for h in hits}.isdisjoint({PAIR.id_1, PAIR.id_2} | {h.id for h in state.initial})
    assert state.retrievals[-1].route == ROUTE_ANALYZER and state.retrievals[-1].query == "email sent on lock"
    _, user = analyzer_messages(state)
    assert 'More requirements found for your query "email sent on lock":' in user
    assert all(f"Requirement {h.id}: {h.text}" in user for h in hits)
    # Every requirement has been shown now (2 + 5 + 5 of 12), so a further retrieval finds nothing.
    assert retrieve_more(state, retriever, "anything", ROUTE_ANALYZER) == []
    assert "(no further requirements)" in analyzer_messages(state)[1]


def test_send_back_shows_the_previous_answer_and_the_failed_checks_in_full(retriever):
    state = start(PAIR, DOC, retriever)
    previous = Proposal("Conflict", "An email may have been sent.", ["D-2", "D-3"])
    review = Review(False, [3, 5], "Nothing says an email is sent.")
    _, user = analyzer_messages(state, previous, review, allow_retrieve=True)
    checks = verifier_checks()
    assert "An email may have been sent." in user and "Nothing says an email is sent." in user
    assert f"3. {checks[3]}" in user and f"5. {checks[5]}" in user and f"1. {checks[1]}" not in user
    assert user.endswith("You may ask for more requirements first.")
    assert not analyzer_messages(state, previous, review, allow_retrieve=False)[1].endswith("first.")


def test_verifier_sees_the_analyzers_instructions_every_check_and_all_context(retriever):
    state = start(PAIR, DOC, retriever)
    retrieve_more(state, retriever, "email sent on lock", ROUTE_ANALYZER)
    system, user = verifier_messages(state, Proposal("Conflict", "Because.", ["D-2"]))
    assert load_prompt("system.txt") in system
    assert list(verifier_checks()) == [1, 2, 3, 4, 5, 6]
    assert all(text in system for text in verifier_checks().values())
    assert all(f"Requirement {h.id}: {h.text}" in user for h in state.context)


def test_analyzer_output_must_fit_its_action():
    AnalyzerOutput.model_validate(answer())
    AnalyzerOutput.model_validate({"action": "retrieve", "query": "email"})
    AnalyzerAnswerOutput.model_validate(answer())
    for bad, output in [({"action": "retrieve", "query": "email"}, AnalyzerAnswerOutput),
                        ({"action": "retrieve", "query": " "}, AnalyzerOutput),
                        ({"action": "retrieve"}, AnalyzerOutput),
                        (answer(verdict="Maybe"), AnalyzerOutput),
                        ({"action": "answer", "verdict": "Conflict"}, AnalyzerOutput),
                        ({"verdict": "Conflict"}, AnalyzerOutput)]:
        with pytest.raises(ValidationError):
            output.model_validate(bad)


def test_verifier_output_names_only_real_checks():
    VerifierOutput.model_validate(accept())
    for bad in [{"decision": "reject", "failed_checks": [], "explanation": ""},
                {"decision": "send_back", "failed_checks": [7], "explanation": "x"},
                {"decision": "send_back", "failed_checks": "3", "explanation": "x"}]:
        with pytest.raises(ValidationError):
            VerifierOutput.model_validate(bad)


def test_analyzer_schema_is_flat_with_only_action_required():
    """Gemini gets plain types: no null branches, defaults, titles or docstrings from Pydantic."""
    schema = wire_schema(AnalyzerOutput)
    assert schema["required"] == ["action"] and set(schema) == {"type", "properties", "required"}
    assert schema["properties"]["query"] == {
        "type": "string", "description": "Only when action is retrieve: what the requirement you need is about."}
    assert schema["properties"]["verdict"] == {"type": "string", "enum": ["Conflict", "No conflict", "Undetermined"]}
    assert wire_schema(AnalyzerAnswerOutput)["properties"]["action"] == {"type": "string", "enum": ["answer"]}


def test_retrieval_is_offered_only_while_allowed(retriever):
    state = start(PAIR, DOC, retriever)
    client = ScriptedClient(answer(), answer())
    ask_analyzer(state, client, allow_retrieve=True)
    ask_analyzer(state, client, allow_retrieve=False)
    assert [r["output"] for r in client.requests] == [AnalyzerOutput, AnalyzerAnswerOutput]


def test_record_totals_every_call_and_keeps_the_trace(retriever):
    state = start(PAIR, DOC, retriever, tag="dev/C/D-2|D-3")
    client = ScriptedClient(answer(), accept())
    proposal = ask_analyzer(state, client).proposal
    assert ask_verifier(state, client, proposal).review.accepted
    r = record(state, proposal, "accepted")
    assert (r["verdict"], r["outcome"], r["llm_calls"], r["send_backs"]) == ("Conflict", "accepted", 2, 0)
    assert r["input_tokens"] == 200 and r["cost_usd"] == pytest.approx(0.002)
    assert [c["role"] for c in r["calls"]] == ["analyzer", "verifier"]
    assert [q["tag"] for q in client.requests] == ["dev/C/D-2|D-3/analyzer/0", "dev/C/D-2|D-3/verifier/0"]


def test_default_request_and_its_cache_key_are_unchanged():
    """A and B's cached answers are found by this key; a change to the default request would orphan them."""
    key = cache_key("gemini-3.6-flash", request_body("sys", "user"))
    assert key == "17581b38482999b07b17271476c049687d9f1b71d14ac7db2bf7ab6d5d1557a4"
