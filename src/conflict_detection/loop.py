"""Configuration C's analyzer–verifier loop: the decision logic.

The rules the loop must follow:

1. Start from the same context as B: `state = agent.start(pair, document, retriever, tag)`.
2. On each pass, ask the analyzer (`agent.ask_analyzer`). If it asks for a retrieval
   (`reply.query`), run it once with `agent.retrieve_more` and ask again with
   `allow_retrieve=False`. The route is `ROUTE_ANALYZER` before any send-back and
   `ROUTE_AFTER_SEND_BACK` after one.
3. Every proposal, whatever its verdict, goes to the verifier (`agent.ask_verifier`).
4. The verifier accepts or sends back. It never gives a verdict of its own.
5. A send-back gives the analyzer its previous proposal and the verifier's review
   (`previous=`, `review=`). Increase `state.round` before the next pass, so calls and
   retrievals are logged under the right round.
6. At most `MAX_SEND_BACKS` send-backs. If the verifier still rejects after that, the final
   verdict is Undetermined, with outcome "limit_reached".
7. End with `agent.record(state, final, outcome, failure)`. Outcomes: "accepted",
   "limit_reached" or "failure". For A and B, a call that still fails after its retries makes the
   pair a failure, which is scored as wrong.
"""

from __future__ import annotations

from conflict_detection import agent
from conflict_detection.data import Document
from conflict_detection.llm import Client
from conflict_detection.pairs import Pair
from conflict_detection.retrieval import Retriever

MAX_SEND_BACKS = 2


def run_c(
    pair: Pair, document: Document, client: Client, retriever: Retriever, tag: str = ""
) -> dict:
    """Judge one pair with the analyzer–verifier loop and return its run record."""

    state = agent.start(pair, document, retriever, tag)

    previous, review = None, None

    while True:
        analyzer_reply = agent.ask_analyzer(
            state,
            client,
            previous=previous,
            review=review,
        )

        if analyzer_reply.query:
            agent.retrieve_more(
                state,
                retriever,
                query=analyzer_reply.query,
                route=(
                    agent.ROUTE_AFTER_SEND_BACK
                    if state.round > 0
                    else agent.ROUTE_ANALYZER
                ),
            )

            analyzer_reply = agent.ask_analyzer(
                state, client, allow_retrieve=False, previous=previous, review=review
            )

        if analyzer_reply.failure:
            return agent.record(
                state,
                final=None,
                outcome="failure",
                failure=analyzer_reply.failure,
            )

        verifier_reply = agent.ask_verifier(
            state, client, proposal=analyzer_reply.proposal
        )

        if verifier_reply.failure:
            return agent.record(
                state,
                final=None,
                outcome="failure",
                failure=verifier_reply.failure,
            )

        if verifier_reply.review.accepted:
            return agent.record(
                state,
                final=analyzer_reply.proposal,
                outcome="accepted",
                failure=None,
            )

        if state.round == MAX_SEND_BACKS:
            justification = (
                f"No proposal was accepted after {MAX_SEND_BACKS} send-backs. "
                f"Last rejected verdict: {analyzer_reply.proposal.verdict}. "
                f"Verifier: {verifier_reply.review.explanation}"
            )
            return agent.record(
                state,
                final=agent.Proposal("Undetermined", justification, []),
                outcome="limit_reached",
                failure=None,
            )
        else:
            state.round += 1
            previous = analyzer_reply.proposal
            review = verifier_reply.review
