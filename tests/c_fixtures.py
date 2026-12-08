"""A small document, a pair and a scripted LLM shared by the configuration C tests."""

from conflict_detection.data import Document, Requirement
from conflict_detection.llm import Answer, VerdictOutput, normalise_ids
from conflict_detection.pairs import Pair

DOC = Document("D", tuple(Requirement(f"D-{i}", "D", t) for i, t in enumerate([
    "send an email when an account is locked",
    "send an sms when an account is locked",
    "if the user was emailed do not send the sms",
    "invoices are issued monthly",
    "reports are exported as pdf",
    "the rate table is visible to brokers",
    "accounts are audited weekly",
    "brokers can approve invoices",
    "the audit log is kept for a year",
    "users reset passwords by email",
    "the dashboard loads in two seconds",
    "subscribers receive payment reminders",
], 1)))
PAIR = Pair("D", "D-2", "D-3", DOC.requirements[1].text, DOC.requirements[2].text, "Conflict", None, "conflict", 0.5)


class ScriptedClient:
    """Stands in for `llm.Client`: returns scripted answers in order and records every request.

    Each script item is an answer dict, checked against the caller's output model as the real
    client would, or "fail" for a call that fails after all its retries.
    """

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []

    def ask(self, system, user, tag="", output=VerdictOutput):
        self.requests.append({"system": system, "user": user, "tag": tag, "output": output})
        item = self.script.pop(0)
        if item == "fail":
            return Answer(None, None, [], failure="scripted failure", attempts=4)
        output.model_validate(item)
        return Answer(item.get("verdict"), item.get("justification"), normalise_ids(item.get("cited_requirements")),
                      failure=None, input_tokens=100, output_tokens=20, cost_usd=0.001, attempts=1, data=item)


def answer(verdict="Conflict", justification="They clash.", cited=("D-2", "D-3")):
    return {"action": "answer", "verdict": verdict, "justification": justification, "cited_requirements": list(cited)}


def retrieve(query="email sent on lock"):
    return {"action": "retrieve", "query": query}


def accept():
    return {"decision": "accept", "failed_checks": [], "explanation": "Supported."}


def send_back(checks=(3,), explanation="The email is not established."):
    return {"decision": "send_back", "failed_checks": list(checks), "explanation": explanation}
