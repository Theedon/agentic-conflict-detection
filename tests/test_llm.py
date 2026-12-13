"""The client's cache, retries and spending cap, with the API replaced by a fake."""

import json

import pytest

from conflict_detection.llm import (
    BudgetExceeded,
    Client,
    FatalAPIError,
    Ledger,
    VerdictOutput,
    _Retryable,
    wire_schema,
)


def response(verdict="Conflict", cited=("Requirement P2-49", "P2-61"), thoughts=0):
    text = json.dumps({"verdict": verdict, "justification": "Daily versus weekly.", "cited_requirements": list(cited)})
    usage = {"promptTokenCount": 100, "candidatesTokenCount": 40}
    if thoughts:
        usage["thoughtsTokenCount"] = thoughts
    return {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": usage, "modelVersion": "gemini-3.6-flash"}


class FakeAPI:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.bodies = []

    def __call__(self, url, body, key):
        self.calls += 1
        self.bodies.append(body)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


@pytest.fixture
def make_client(tmp_path):
    def make(api, total_cap=15.0, run_cap=None):
        ledger = Ledger(path=tmp_path / "ledger.jsonl", total_cap=total_cap, run_cap=run_cap)
        return Client(cache_dir=tmp_path / "cache", ledger=ledger, post=api, sleep=lambda s: None, api_key="test")
    return make


def test_answer_is_parsed_and_ids_normalised(make_client):
    ans = make_client(FakeAPI(response(thoughts=7))).ask("sys", "user")
    assert ans.verdict == "Conflict" and ans.failure is None
    assert ans.cited_requirements == ["P2-49", "P2-61"]
    assert (ans.input_tokens, ans.output_tokens, ans.thinking_tokens) == (100, 40, 7)
    assert ans.cost_usd == pytest.approx((100 * 0.75 + 47 * 3.75) / 1e6)


def test_second_identical_call_comes_from_the_cache(make_client):
    api = FakeAPI(response())
    client = make_client(api)
    first = client.ask("sys", "user")
    second = client.ask("sys", "user")
    assert api.calls == 1
    assert second.cached and second.verdict == first.verdict and second.cost_usd == first.cost_usd
    assert client.ledger.spent() == pytest.approx(first.cost_usd)  # the cached call cost nothing new


def test_retries_then_succeeds(make_client):
    api = FakeAPI(_Retryable("HTTP 503"), {"candidates": []}, response())
    ans = make_client(api).ask("sys", "user")
    assert ans.verdict == "Conflict" and ans.attempts == 3 and len(ans.errors) == 2


def test_failure_after_all_retries_is_recorded_not_cached(make_client, tmp_path):
    api = FakeAPI(*[_Retryable("HTTP 503")] * 4)
    ans = make_client(api).ask("sys", "user")
    assert ans.failure == "HTTP 503" and ans.verdict is None and api.calls == 4
    assert not list((tmp_path / "cache").rglob("*.json"))


def test_bad_request_stops_the_run(make_client):
    with pytest.raises(FatalAPIError):
        make_client(FakeAPI(FatalAPIError("HTTP 400"))).ask("sys", "user")


def test_spending_cap_refuses_a_call_that_could_exceed_it(make_client):
    api = FakeAPI(response())
    with pytest.raises(BudgetExceeded):
        make_client(api, total_cap=0.001).ask("sys", "user")
    assert api.calls == 0


def test_answer_that_breaks_the_model_is_retried(make_client):
    ans = make_client(FakeAPI(response(verdict="Maybe"), response())).ask("sys", "user")
    assert ans.verdict == "Conflict" and ans.attempts == 2
    assert ans.errors[0].startswith("answer does not match VerdictOutput: verdict:")


def test_verdict_schema_is_exactly_what_a_and_b_have_always_sent():
    """A and B's cached answers are keyed on the request, schema included."""
    assert wire_schema(VerdictOutput) == {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": ["Conflict", "No conflict", "Undetermined"]},
            "justification": {"type": "string"},
            "cited_requirements": {
                "type": "array",
                "items": {"type": "string", "description": "A requirement ID exactly as given, such as P2-49."},
            },
        },
        "required": ["verdict", "justification", "cited_requirements"],
    }


def test_an_exploratory_thinking_level_is_sent_and_cached_apart(tmp_path):
    """A different thinking level or output limit reaches the API and gets its own cache entry."""
    api = FakeAPI(response(), response())
    ledger = Ledger(path=tmp_path / "ledger.jsonl")
    frozen = Client(cache_dir=tmp_path / "cache", ledger=ledger, post=api, sleep=lambda s: None, api_key="test")
    frozen.ask("sys", "user")
    thinking = Client(cache_dir=tmp_path / "cache", ledger=ledger, post=api, sleep=lambda s: None, api_key="test",
                      thinking_level="high", max_output_tokens=8192)
    ans = thinking.ask("sys", "user")
    assert api.calls == 2 and not ans.cached
    sent = api.bodies[-1]["generationConfig"]
    assert sent["thinkingConfig"] == {"thinkingLevel": "high"} and sent["maxOutputTokens"] == 8192
