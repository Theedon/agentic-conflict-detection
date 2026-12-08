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

from conflict_detection.data import Document
from conflict_detection.llm import Client
from conflict_detection.pairs import Pair
from conflict_detection.retrieval import Retriever

MAX_SEND_BACKS = 2


def run_c(pair: Pair, document: Document, client: Client, retriever: Retriever, tag: str = "") -> dict:
    """Judge one pair with the analyzer–verifier loop and return its run record."""
    raise NotImplementedError("the loop's decision logic goes here")
