"""Scoring of run records against the answer key.

The primary scheme: Undetermined counts as No conflict, and a failed call counts as wrong
(the opposite of the gold label). The number of Undetermined verdicts and of failures is
reported alongside.
"""

from __future__ import annotations

from collections.abc import Iterable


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
