"""The analyzer–verifier loop, with the LLM replaced by a script.

These tests are expected to fail until `run_c` is written. Once it passes them, remove the
xfail marker: it is strict, so passing tests show up as failures until then.
"""

import pytest
from c_fixtures import DOC, PAIR, ScriptedClient, accept, answer, retrieve, send_back

from conflict_detection.agent import (
    ANALYZER_ANSWER_SCHEMA,
    ROUTE_AFTER_SEND_BACK,
    ROUTE_ANALYZER,
    ROUTE_INITIAL,
)
from conflict_detection.loop import run_c
from conflict_detection.retrieval import Retriever

pytestmark = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="run_c is not written yet")


@pytest.fixture
def run(embedder):
    def go(*script):
        client = ScriptedClient(*script)
        rec = run_c(PAIR, DOC, client, Retriever(embedder), tag="dev/C/D-2|D-3")
        assert client.script == [], "the loop made fewer calls than scripted"
        return rec, client
    return go


def test_accepted_first_proposal(run):
    rec, _ = run(answer("Conflict"), accept())
    assert (rec["verdict"], rec["outcome"], rec["send_backs"], rec["llm_calls"]) == ("Conflict", "accepted", 0, 2)
    assert [r["route"] for r in rec["retrievals"]] == [ROUTE_INITIAL]


def test_one_retrieval_then_the_analyzer_must_answer(run):
    rec, client = run(retrieve("email sent on lock"), answer("Conflict"), accept())
    assert [r["route"] for r in rec["retrievals"]] == [ROUTE_INITIAL, ROUTE_ANALYZER]
    assert client.requests[1]["schema"] == ANALYZER_ANSWER_SCHEMA
    assert rec["verdict"] == "Conflict"


def test_send_back_then_accept(run):
    rec, client = run(
        answer("Conflict", "An email may have been sent."), send_back([3]),
        retrieve("email sent on lock"), answer("Undetermined", "Nothing says an email is sent."), accept(),
    )
    assert (rec["verdict"], rec["outcome"], rec["send_backs"]) == ("Undetermined", "accepted", 1)
    assert [r["route"] for r in rec["retrievals"]] == [ROUTE_INITIAL, ROUTE_AFTER_SEND_BACK]
    assert "An email may have been sent." in client.requests[2]["user"]
    assert [c["round"] for c in rec["calls"]] == [0, 0, 1, 1, 1]


def test_limit_reached_gives_undetermined(run):
    rec, _ = run(*[answer("Conflict"), send_back([2])] * 3)
    assert (rec["verdict"], rec["outcome"], rec["send_backs"], rec["llm_calls"]) == ("Undetermined", "limit_reached", 2, 6)


def test_a_failed_analyzer_call_makes_the_pair_a_failure(run):
    rec, _ = run("fail")
    assert rec["failure"] and rec["outcome"] == "failure" and rec["verdict"] is None
