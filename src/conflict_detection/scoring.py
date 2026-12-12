"""Scoring of run records against the answer key.

The primary scheme: Undetermined counts as No conflict, and a failed call counts as wrong
(the opposite of the gold label). The number of Undetermined verdicts and of failures is
reported alongside.

McNemar's test compares two systems on the same pairs, using only the pairs exactly one of them
got right. It is the exact two-sided version: under the null hypothesis each such pair is equally
likely to favour either system, so the split follows a binomial distribution with p = 0.5.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import comb


def predicted_conflict(record: dict) -> bool:
    if record.get("failure") or record.get("verdict") is None:
        return record["gold"] != "Conflict"  # a failure is scored as wrong
    return record["verdict"] == "Conflict"


def is_correct(record: dict) -> bool:
    return predicted_conflict(record) == (record["gold"] == "Conflict")


def summarise(records: Iterable[dict]) -> dict:
    records = list(records)
    tp = sum(1 for r in records if predicted_conflict(r) and r["gold"] == "Conflict")
    fp = sum(1 for r in records if predicted_conflict(r) and r["gold"] != "Conflict")
    fn = sum(1 for r in records if not predicted_conflict(r) and r["gold"] == "Conflict")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    answered = [r for r in records if not r.get("failure")]
    thinking = [r["thinking_tokens"] for r in answered]
    return {
        "pairs": len(records),
        "TP/FP/FN": f"{tp}/{fp}/{fn}",
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "F1": round(f1, 3),
        "accuracy": round(sum(map(is_correct, records)) / len(records), 3) if records else 0.0,
        "undetermined": sum(1 for r in records if r.get("verdict") == "Undetermined"),
        "failures": sum(1 for r in records if r.get("failure")),
        "calls with thinking": sum(1 for t in thinking if t > 0),
        "mean thinking tokens": round(sum(thinking) / len(thinking), 2) if thinking else 0.0,
        "cost of these answers (incl. cached)": round(sum(r["cost_usd"] for r in records), 4),
    }


@dataclass(frozen=True)
class McNemar:
    only_first: int  # pairs the first system got right and the second got wrong
    only_second: int  # pairs the second system got right and the first got wrong
    p_value: float


def exact_mcnemar_p(only_first: int, only_second: int) -> float:
    """Two-sided p-value: the chance of a split at least this uneven if each pair were a fair coin flip."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**n)


def mcnemar(first: Iterable[dict], second: Iterable[dict]) -> McNemar:
    """Compare two runs over the same pairs, in the same order."""
    first, second = list(first), list(second)
    pairs = [(r["doc"], r["id_1"], r["id_2"]) for r in first]
    if pairs != [(r["doc"], r["id_1"], r["id_2"]) for r in second]:
        raise ValueError("the two runs must judge the same pairs in the same order")
    only_first = sum(1 for a, b in zip(first, second) if is_correct(a) and not is_correct(b))
    only_second = sum(1 for a, b in zip(first, second) if is_correct(b) and not is_correct(a))
    return McNemar(only_first, only_second, exact_mcnemar_p(only_first, only_second))
