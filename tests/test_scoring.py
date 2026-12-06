from conflict_detection.scoring import is_correct, summarise


def rec(gold, verdict=None, failure=None):
    return {"gold": gold, "verdict": verdict, "failure": failure, "thinking_tokens": 0, "cost_usd": 0.0}


def test_undetermined_counts_as_no_conflict():
    assert is_correct(rec("No conflict", "Undetermined"))
    assert not is_correct(rec("Conflict", "Undetermined"))


def test_a_failure_is_always_wrong():
    assert not is_correct(rec("Conflict", failure="HTTP 503"))
    assert not is_correct(rec("No conflict", failure="HTTP 503"))


def test_summary_counts():
    s = summarise([rec("Conflict", "Conflict"), rec("No conflict", "Conflict"), rec("Conflict", "Undetermined"),
                   rec("No conflict", failure="x")])
    assert s["TP/FP/FN"] == "1/2/1" and s["undetermined"] == 1 and s["failures"] == 1
