"""Gemini client: one structured JSON answer per call, cached on disk, with retries and a spending cap.

By default an answer is a verdict (configurations A and B). C's analyzer and verifier pass their
own schema and check; the request for the default schema is unchanged, so A and B's cache keys
are too.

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

from conflict_detection import config

VERDICTS = ("Conflict", "No conflict", "Undetermined")

SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "justification": {"type": "string"},
        "cited_requirements": {
            "type": "array",
            "items": {"type": "string", "description": "A requirement ID exactly as given, such as P2-49."},
        },
    },
    "required": ["verdict", "justification", "cited_requirements"],
}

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
    data: dict | None = None  # the whole parsed answer, for schemas with more than a verdict


def generation_config(schema: dict = SCHEMA) -> dict:
    return {
        "temperature": config.TEMPERATURE,
        "maxOutputTokens": config.MAX_OUTPUT_TOKENS,
        "thinkingConfig": {"thinkingLevel": config.THINKING_LEVEL},
        "responseMimeType": "application/json",
        "responseJsonSchema": schema,
    }


def request_body(system: str, user: str, schema: dict = SCHEMA) -> dict:
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": generation_config(schema),
    }


def cache_key(model: str, body: dict) -> str:
    return hashlib.sha256(json.dumps({"model": model, "body": body}, sort_keys=True).encode()).hexdigest()


def cost(input_tokens: int, output_tokens: int, thinking_tokens: int) -> float:
    return (input_tokens * config.PRICE_INPUT_PER_M + (output_tokens + thinking_tokens) * config.PRICE_OUTPUT_PER_M) / 1e6


def _normalise_id(req_id: str) -> str:
    req_id = req_id.strip()
    return req_id.removeprefix("Requirement ").strip()


def normalise_ids(ids: object) -> list[str]:
    return [_normalise_id(str(x)) for x in ids or []]


def check_verdict(data: dict) -> None:
    """The default check: a verdict from the three and a justification. Raises _Retryable if not."""
    if data.get("verdict") not in VERDICTS or not isinstance(data.get("justification"), str):
        raise _Retryable(f"answer does not match the schema: {json.dumps(data)[:200]}")


def parse(response: dict, check: Callable[[dict], None] = check_verdict) -> tuple[dict, str]:
    """Return (parsed answer, raw text), or raise _Retryable."""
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
    check(data)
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
    ):
        self.model = model
        self.cache_dir = cache_dir
        self.ledger = ledger or Ledger()
        self._post = post or _post
        self._sleep = sleep
        self._api_key = api_key

    def ask(
        self, system: str, user: str, tag: str = "", schema: dict = SCHEMA, check: Callable[[dict], None] = check_verdict
    ) -> Answer:
        body = request_body(system, user, schema)
        key = cache_key(self.model, body)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            entry = json.loads(path.read_text())
            return Answer(**{**entry["answer"], "cached": True})

        # Worst case for the cap: a generous input estimate plus the full output allowance.
        worst = cost(len(system + user) // 2, config.MAX_OUTPUT_TOKENS, 0)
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
                data, text = parse(response, check)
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
