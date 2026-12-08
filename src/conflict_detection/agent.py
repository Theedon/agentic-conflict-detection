"""Configuration C's building blocks: the analyzer and verifier calls, and retrieval with routes.

The loop that decides how these blocks are used is `conflict_detection.loop.run_c`. Everything
here writes what happened into a `CState`, so a finished state becomes one run record with
every call (role, round, tokens, messages) and every retrieval (query, IDs, scores, route).

- The **analyzer** proposes a verdict. On any pass it may instead ask for one retrieval
  (`AnalyzerReply.query`); after that retrieval it must answer (`allow_retrieve=False`).
- The **verifier** checks a proposal against a numbered checklist and accepts it or sends it
  back, naming the failed checks. It never gives a verdict of its own.

What each role may write is a Pydantic model (`AnalyzerOutput`, `AnalyzerAnswerOutput`,
`VerifierOutput`): the client sends its schema to Gemini and retries an answer that fails it.

Each analyzer call is one self-contained message rebuilt from the state: the pair, the initial
context exactly as B gives it, any requirements retrieved since (each block under its query),
and after a send-back the previous proposal with the verifier's review.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator

from conflict_detection import config
from conflict_detection.configurations import context_query, load_prompt
from conflict_detection.data import Document
from conflict_detection.llm import Answer, Client, RequirementId, Verdict, normalise_ids
from conflict_detection.pairs import Pair
from conflict_detection.retrieval import Hit, Retriever

ROUTE_INITIAL = "initial"
ROUTE_ANALYZER = "analyzer"  # the analyzer asked on its own, before any send-back
ROUTE_AFTER_SEND_BACK = "after_send_back"

def verifier_checks() -> dict[int, str]:
    """The verifier's checklist, by number, read from prompts/verifier_checks.txt."""
    checks = {}
    for line in load_prompt("verifier_checks.txt").splitlines():
        if m := re.match(r"(\d+)\.\s+(.*)", line.strip()):
            checks[int(m.group(1))] = m.group(2)
    return checks


class AnalyzerAnswerOutput(BaseModel):
    """The analyzer's answer; its whole output once it may no longer ask for a retrieval."""

    action: Literal["answer"]
    verdict: Verdict
    justification: str
    cited_requirements: list[RequirementId]

    def proposal(self) -> Proposal:
        return Proposal(self.verdict, self.justification, normalise_ids(self.cited_requirements))


class AnalyzerOutput(BaseModel):
    """The analyzer's output while it may still ask for a retrieval: an answer, or a query.

    Gemini gets one flat schema in which only `action` is required. Which other fields must be
    filled depends on the action, and that rule is checked here: a retrieval needs a query, and
    an answer must be a complete `AnalyzerAnswerOutput`.
    """

    action: Literal["answer", "retrieve"]
    query: str = Field("", description="Only when action is retrieve: what the requirement you need is about.")
    verdict: Verdict | None = None
    justification: str | None = None
    cited_requirements: list[RequirementId] | None = None

    @model_validator(mode="after")
    def _fields_for_the_action(self) -> Self:
        if self.action == "retrieve" and not self.query.strip():
            raise ValueError("a retrieval needs a query")
        if self.action == "answer":
            self.answer()
        return self

    def answer(self) -> AnalyzerAnswerOutput:
        return AnalyzerAnswerOutput.model_validate(self.model_dump(exclude={"query"}))


class VerifierOutput(BaseModel):
    decision: Literal["accept", "send_back"]
    failed_checks: list[Annotated[int, Field(description="The number of a check that fails.")]]
    explanation: str

    @field_validator("failed_checks")
    @classmethod
    def _known_checks(cls, failed: list[int]) -> list[int]:
        numbers = verifier_checks()
        if unknown := [n for n in failed if n not in numbers]:
            raise ValueError(f"{unknown} are not check numbers {sorted(numbers)}")
        return failed


@dataclass
class Proposal:
    verdict: str
    justification: str
    cited_requirements: list[str]


@dataclass
class Review:
    accepted: bool
    failed_checks: list[int]
    explanation: str


@dataclass
class AnalyzerReply:
    """Exactly one of `query` (the analyzer wants a retrieval) and `proposal` is set, unless the call failed."""
    query: str | None = None
    proposal: Proposal | None = None
    failure: str | None = None


@dataclass
class VerifierReply:
    review: Review | None = None
    failure: str | None = None


@dataclass
class Retrieval:
    round: int
    route: str
    query: str
    ids: list[str]
    scores: list[float]


@dataclass
class Call:
    role: str  # "analyzer" or "verifier"
    round: int
    answer: Answer
    system: str
    user: str


@dataclass
class CState:
    pair: Pair
    document: Document
    tag: str = ""
    round: int = 0  # send-backs so far; set by the loop
    initial: list[Hit] = field(default_factory=list)
    found: list[tuple[str, list[Hit]]] = field(default_factory=list)  # (query, hits) per extra retrieval
    retrievals: list[Retrieval] = field(default_factory=list)
    calls: list[Call] = field(default_factory=list)

    @property
    def context(self) -> list[Hit]:
        """Every requirement shown besides the pair, in the order it arrived."""
        return self.initial + [h for _, hits in self.found for h in hits]

    def seen_ids(self) -> set[str]:
        return {self.pair.id_1, self.pair.id_2} | {h.id for h in self.context}


def _lines(hits: list[Hit]) -> str:
    return "\n".join(f"Requirement {h.id}: {h.text}" for h in hits)


def _fields(pair: Pair) -> dict:
    return {"id_1": pair.id_1, "text_1": pair.text_1, "id_2": pair.id_2, "text_2": pair.text_2}


def start(pair: Pair, document: Document, retriever: Retriever, tag: str = "") -> CState:
    """A new state with the initial context: the same requirements B is given."""
    state = CState(pair=pair, document=document, tag=tag)
    query = context_query(pair)
    state.initial = retriever.retrieve(query, document, k=config.K_CONTEXT, exclude_ids={pair.id_1, pair.id_2})
    state.retrievals.append(Retrieval(0, ROUTE_INITIAL, query, [h.id for h in state.initial], [h.score for h in state.initial]))
    return state


def retrieve_more(state: CState, retriever: Retriever, query: str, route: str) -> list[Hit]:
    """Retrieve up to K_CONTEXT requirements not yet shown, add them to the state, and log the route."""
    hits = retriever.retrieve(query, state.document, k=config.K_CONTEXT, exclude_ids=state.seen_ids())
    state.found.append((query, hits))
    state.retrievals.append(Retrieval(state.round, route, query, [h.id for h in hits], [h.score for h in hits]))
    return hits


def analyzer_messages(state: CState, previous: Proposal | None = None, review: Review | None = None,
                      allow_retrieve: bool = True) -> tuple[str, str]:
    system = load_prompt("system.txt") + "\n\n" + load_prompt("analyzer.txt")
    parts = [load_prompt("user_b.txt").format(**_fields(state.pair), context=_lines(state.initial))]
    for query, hits in state.found:
        found = _lines(hits) if hits else "(no further requirements)"
        parts.append(load_prompt("analyzer_retrieved.txt").format(query=query, requirements=found))
    if previous is not None and review is not None:
        checks = verifier_checks()
        failed = "\n".join(f"{n}. {checks[n]}" for n in review.failed_checks) or "(none named)"
        sendback = load_prompt("analyzer_sendback.txt").format(
            verdict=previous.verdict, justification=previous.justification,
            cited=", ".join(previous.cited_requirements) or "(none)", checks=failed, explanation=review.explanation,
        )
        if allow_retrieve:
            sendback += " You may ask for more requirements first."
        parts.append(sendback)
    return system, "\n\n".join(parts)


def ask_analyzer(state: CState, client: Client, previous: Proposal | None = None, review: Review | None = None,
                 allow_retrieve: bool = True) -> AnalyzerReply:
    system, user = analyzer_messages(state, previous, review, allow_retrieve)
    n = sum(c.role == "analyzer" for c in state.calls)
    output = AnalyzerOutput if allow_retrieve else AnalyzerAnswerOutput
    ans = client.ask(system, user, tag=f"{state.tag}/analyzer/{n}", output=output)
    state.calls.append(Call("analyzer", state.round, ans, system, user))
    if ans.failure:
        return AnalyzerReply(failure=ans.failure)
    if allow_retrieve:
        out = ans.parsed(AnalyzerOutput)
        if out.action == "retrieve":
            return AnalyzerReply(query=out.query.strip())
        return AnalyzerReply(proposal=out.answer().proposal())
    return AnalyzerReply(proposal=ans.parsed(AnalyzerAnswerOutput).proposal())


def verifier_messages(state: CState, proposal: Proposal) -> tuple[str, str]:
    checks = "\n".join(f"{n}. {text}" for n, text in verifier_checks().items())
    system = load_prompt("verifier_system.txt").format(instructions=load_prompt("system.txt"), checks=checks)
    user = load_prompt("verifier_user.txt").format(
        **_fields(state.pair), context=_lines(state.context) or "(none)",
        verdict=proposal.verdict, justification=proposal.justification,
        cited=", ".join(proposal.cited_requirements) or "(none)",
    )
    return system, user


def ask_verifier(state: CState, client: Client, proposal: Proposal) -> VerifierReply:
    system, user = verifier_messages(state, proposal)
    n = sum(c.role == "verifier" for c in state.calls)
    ans = client.ask(system, user, tag=f"{state.tag}/verifier/{n}", output=VerifierOutput)
    state.calls.append(Call("verifier", state.round, ans, system, user))
    if ans.failure:
        return VerifierReply(failure=ans.failure)
    out = ans.parsed(VerifierOutput)
    return VerifierReply(review=Review(out.decision == "accept", sorted(set(out.failed_checks)), out.explanation))


def record(state: CState, final: Proposal | None, outcome: str, failure: str | None = None) -> dict:
    """One run record for the pair: the final answer, totals for scoring and cost, and the full trace.

    `outcome` names how the loop ended, e.g. "accepted", "limit_reached" or "failure".
    """
    answers = [c.answer for c in state.calls]
    return {
        "doc": state.pair.doc, "id_1": state.pair.id_1, "id_2": state.pair.id_2, "gold": state.pair.gold,
        "kind": state.pair.kind, "conflict_type": state.pair.conflict_type,
        "verdict": final.verdict if final else None,
        "justification": final.justification if final else None,
        "cited_requirements": final.cited_requirements if final else [],
        "failure": failure, "outcome": outcome, "send_backs": state.round,
        "context_ids": [h.id for h in state.initial], "context_scores": [round(h.score, 4) for h in state.initial],
        "llm_calls": len(state.calls),
        "input_tokens": sum(a.input_tokens for a in answers),
        "output_tokens": sum(a.output_tokens for a in answers),
        "thinking_tokens": sum(a.thinking_tokens for a in answers),
        "cost_usd": sum(a.cost_usd for a in answers),
        "latency_s": round(sum(a.latency_s or 0 for a in answers), 3),
        "model_version": next((a.model_version for a in answers if a.model_version), None),
        "cached": bool(answers) and all(a.cached for a in answers),
        "retrievals": [asdict(r) | {"scores": [round(s, 4) for s in r.scores]} for r in state.retrievals],
        "calls": [
            {"role": c.role, "round": c.round, "data": c.answer.data, "failure": c.answer.failure, "errors": c.answer.errors,
             "input_tokens": c.answer.input_tokens, "output_tokens": c.answer.output_tokens,
             "thinking_tokens": c.answer.thinking_tokens, "cost_usd": c.answer.cost_usd, "latency_s": c.answer.latency_s,
             "attempts": c.answer.attempts, "cached": c.answer.cached, "cache_key": c.answer.cache_key,
             "system_prompt": c.system, "user_prompt": c.user}
            for c in state.calls
        ],
    }
