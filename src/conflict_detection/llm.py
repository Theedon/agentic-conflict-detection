"""Gemini client: one structured JSON answer per call, cached on disk, with retries and a spending cap.

Each call names the shape of its answer as a Pydantic model: by default `VerdictOutput`
(configurations A and B); C's analyzer and verifier pass their own. The model gives both the JSON
schema sent to Gemini (`wire_schema`) and the check the answer must pass, so the two cannot drift
apart. An answer that fails the check is retried like any other bad response.

Every successful call is cached under a hash of everything that can change its output (model,
prompts, generation settings), so re-running costs nothing and gives identical answers. The
cache entry keeps the original call's tokens, latency and cost, so a re-run reports the same
numbers. Failures are not cached: a re-run tries them again.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, Field, ValidationError

from conflict_detection import config

Verdict = Literal["Conflict", "No conflict", "Undetermined"]
VERDICTS: tuple[str, ...] = get_args(Verdict)

RequirementId = Annotated[str, Field(description="A requirement ID exactly as given, such as P2-49.")]


class VerdictOutput(BaseModel):
    """A verdict with its justification: the answer configurations A and B ask for."""

    verdict: Verdict
    justification: str
    cited_requirements: list[RequirementId]


def wire_schema(output: type[BaseModel]) -> dict:
    """The JSON schema sent to Gemini for `output`: Pydantic's schema without what Gemini doesn't need.

    Field descriptions are kept: they are written for the model. Dropped or rewritten:
    - the model's own description, which Pydantic takes from the class docstring, written for
      readers of the code;
    - every "title" (Pydantic names each field) and "default";
    - an optional field, which Pydantic writes as `anyOf: [<type>, {"type": "null"}]`, becomes
      plain `<type>` and is simply left out of "required";
    - a one-value Literal, which Pydantic writes as "const", becomes a one-value "enum".
    The result is the minimal schema the project has always sent, so the requests, and with them
    the cache keys, do not depend on Pydantic's conventions.
    """
    schema = _clean(output.model_json_schema())
    schema.pop("description", None)
    return schema


def _clean(schema: dict) -> dict:
    schema = {k: v for k, v in schema.items() if k not in ("title", "default")}
    branches = schema.get("anyOf")
    if isinstance(branches, list) and len(branches) == 2 and {"type": "null"} in branches:
        (kept,) = [b for b in branches if b != {"type": "null"}]
        schema = {**kept, **{k: v for k, v in schema.items() if k != "anyOf"}}
    if "const" in schema:
        schema["enum"] = [schema.pop("const")]
    for key, value in schema.items():
        if key in ("properties", "$defs"):  # a mapping from names to schemas, not a schema itself
            schema[key] = {name: _clean(sub) for name, sub in value.items()}
        elif key in ("items", "additionalProperties") and isinstance(value, dict):
            schema[key] = _clean(value)
        elif key in ("anyOf", "oneOf", "allOf"):
            schema[key] = [_clean(sub) for sub in value]
    return schema


ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRIES = 3
FATAL_STATUSES = {400, 401, 403, 404}  # a bad request or key: retrying cannot help


class BudgetExceeded(RuntimeError):
    pass


class FatalAPIError(RuntimeError):
    pass


class _Retryable(Exception):
    pass


@dataclass
class Answer:
    verdict: str | None
    justification: str | None
    cited_requirements: list[str]
    failure: str | None  # why the call failed after all retries, None on success
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float | None = None
    model_version: str | None = None
    attempts: int = 0
    cached: bool = False
    cache_key: str | None = None
    raw_text: str | None = None
    errors: list[str] = field(default_factory=list)
    data: dict | None = None  # the whole answer as written, for outputs with more than a verdict

    def parsed[T: BaseModel](self, output: type[T]) -> T:
        """The answer as an `output` object. Only for a call that succeeded."""
        if self.data is None:
            raise ValueError(f"no answer to parse: {self.failure or 'answer has no data'}")
        return output.model_validate(self.data)


def generation_config(
    output: type[BaseModel] = VerdictOutput,
    thinking_level: str = config.THINKING_LEVEL,
    max_output_tokens: int = config.MAX_OUTPUT_TOKENS,
) -> dict:
    return {
        "temperature": config.TEMPERATURE,
        "maxOutputTokens": max_output_tokens,
        "thinkingConfig": {"thinkingLevel": thinking_level},
        "responseMimeType": "application/json",
        "responseJsonSchema": wire_schema(output),
    }


def request_body(
    system: str,
    user: str,
    output: type[BaseModel] = VerdictOutput,
    thinking_level: str = config.THINKING_LEVEL,
    max_output_tokens: int = config.MAX_OUTPUT_TOKENS,
) -> dict:
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": generation_config(output, thinking_level, max_output_tokens),
    }


def cache_key(model: str, body: dict) -> str:
    return hashlib.sha256(json.dumps({"model": model, "body": body}, sort_keys=True).encode()).hexdigest()


def cost(input_tokens: int, output_tokens: int, thinking_tokens: int) -> float:
    return (input_tokens * config.PRICE_INPUT_PER_M + (output_tokens + thinking_tokens) * config.PRICE_OUTPUT_PER_M) / 1e6


def _normalise_id(req_id: str) -> str:
    req_id = req_id.strip()
    return req_id.removeprefix("Requirement ").strip()


def normalise_ids(ids: list[str] | None) -> list[str]:
    return [_normalise_id(str(x)) for x in ids or []]


def parse(response: dict, output: type[BaseModel] = VerdictOutput) -> tuple[dict, str]:
    """Return (answer, raw text), with the answer checked against `output`, or raise _Retryable.

    The answer is returned as the JSON object the model wrote, which is what the cache keeps.
    """
    candidates = response.get("candidates") or []
    if not candidates:
        raise _Retryable(f"no candidates (promptFeedback={response.get('promptFeedback')})")
    cand = candidates[0]
    if cand.get("finishReason") not in (None, "STOP"):
        raise _Retryable(f"finishReason={cand.get('finishReason')}")
    text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []) if not p.get("thought"))
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise _Retryable(f"unreadable JSON: {e}") from e
    if not isinstance(data, dict):
        raise _Retryable(f"answer is not an object: {text[:200]}")
    try:
        output.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'answer'}: {err['msg']}" for err in e.errors())
        raise _Retryable(f"answer does not match {output.__name__}: {problems}") from e
    return data, text


def _post(url: str, body: dict, api_key: str, timeout: float = 120) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "x-goog-api-key": api_key}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:500]
        if e.code in FATAL_STATUSES:
            raise FatalAPIError(f"HTTP {e.code}: {detail}") from e
        raise _Retryable(f"HTTP {e.code}: {detail}") from e
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise _Retryable(f"network: {e}") from e


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key and (config.ROOT / ".env").exists():
        for line in (config.ROOT / ".env").read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        raise FatalAPIError("GEMINI_API_KEY is not set (put it in .env)")
    return key


class Ledger:
    """Append-only record of what every API call cost; enforces the project and per-run caps."""

    def __init__(self, path: Path = config.LEDGER, total_cap: float = config.BUDGET_TOTAL_USD, run_cap: float | None = None):
        self.path = path
        self.total_cap = total_cap
        self.run_cap = run_cap
        self.run_spent = 0.0

    def spent(self) -> float:
        if not self.path.exists():
            return 0.0
        return sum(json.loads(line)["cost_usd"] for line in self.path.read_text().splitlines() if line.strip())

    def check(self, worst_case: float) -> None:
        if self.spent() + worst_case > self.total_cap:
            raise BudgetExceeded(f"project cap ${self.total_cap:.2f} would be exceeded (spent ${self.spent():.4f})")
        if self.run_cap is not None and self.run_spent + worst_case > self.run_cap:
            raise BudgetExceeded(f"run cap ${self.run_cap:.2f} would be exceeded (run spent ${self.run_spent:.4f})")

    def record(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(entry) + "\n")
        self.run_spent += entry["cost_usd"]


class Client:
    def __init__(
        self,
        model: str = config.MODEL,
        cache_dir: Path = config.CACHE_DIR,
        ledger: Ledger | None = None,
        post: Callable[[str, dict, str], dict] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        api_key: str | None = None,
        thinking_level: str = config.THINKING_LEVEL,
        max_output_tokens: int = config.MAX_OUTPUT_TOKENS,
    ):
        """`thinking_level` and `max_output_tokens` differ from config.py only in exploratory runs."""
        self.model = model
        self.thinking_level = thinking_level
        self.max_output_tokens = max_output_tokens
        self.cache_dir = cache_dir
        self.ledger = ledger or Ledger()
        self._post = post or _post
        self._sleep = sleep
        self._api_key = api_key

    def ask(
        self, system: str, user: str, tag: str = "", output: type[BaseModel] = VerdictOutput
    ) -> Answer:
        body = request_body(system, user, output, self.thinking_level, self.max_output_tokens)
        key = cache_key(self.model, body)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            entry = json.loads(path.read_text())
            return Answer(**{**entry["answer"], "cached": True})

        # Worst case for the cap: a generous input estimate plus the full output allowance.
        worst = cost(len(system + user) // 2, self.max_output_tokens, 0)
        api_key = self._api_key or _api_key()
        answer = Answer(None, None, [], failure=None, cache_key=key)
        for attempt in range(1, RETRIES + 2):  # the first try plus RETRIES retries
            self.ledger.check(worst)
            answer.attempts = attempt
            started = time.monotonic()
            try:
                response = self._post(ENDPOINT.format(model=self.model), body, api_key)
            except _Retryable as e:
                answer.errors.append(str(e))
                if attempt <= RETRIES:
                    self._sleep(2**attempt)
                continue
            latency = time.monotonic() - started
            usage = response.get("usageMetadata", {})
            tokens = (usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0), usage.get("thoughtsTokenCount", 0))
            call_cost = cost(*tokens)
            self.ledger.record({
                "time": datetime.now(UTC).isoformat(timespec="seconds"),
                "model": self.model, "tag": tag, "cache_key": key, "attempt": attempt,
                "input_tokens": tokens[0], "output_tokens": tokens[1], "thinking_tokens": tokens[2],
                "cost_usd": call_cost,
            })
            answer.cost_usd += call_cost
            try:
                data, text = parse(response, output)
            except _Retryable as e:
                answer.errors.append(str(e))
                if attempt <= RETRIES:
                    self._sleep(2**attempt)
                continue
            answer.data, answer.raw_text = data, text
            answer.verdict, answer.justification = data.get("verdict"), data.get("justification")
            answer.cited_requirements = normalise_ids(data.get("cited_requirements"))
            answer.input_tokens, answer.output_tokens, answer.thinking_tokens = tokens
            answer.latency_s = round(latency, 3)
            answer.model_version = response.get("modelVersion")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"model": self.model, "request": body, "response": response, "answer": asdict(answer)}, indent=1))
            return answer

        answer.failure = answer.errors[-1] if answer.errors else "unknown failure"
        return answer
