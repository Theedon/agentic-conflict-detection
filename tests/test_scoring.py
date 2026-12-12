import pytest

from conflict_detection.scoring import exact_mcnemar_p, is_correct, mcnemar, summarise


def rec(gold, verdict=None, failure=None, pair=("D", "D-1", "D-2")):
    doc, id_1, id_2 = pair
    return {"doc": doc, "id_1": id_1, "id_2": id_2, "gold": gold, "verdict": verdict, "failure": failure,
            "thinking_tokens": 0, "cost_usd": 0.0}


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


def test_exact_mcnemar_p_values():
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(7, 8) == 1.0  # capped: the most even split possible
    assert exact_mcnemar_p(0, 6) == pytest.approx(2 / 64)  # all six disagreements one way
    assert exact_mcnemar_p(13, 5) == pytest.approx(0.0962524, abs=1e-6)  # 2 * P(X <= 5), X ~ Binomial(18, 0.5)
    assert exact_mcnemar_p(5, 13) == exact_mcnemar_p(13, 5)


def test_mcnemar_counts_only_disagreements():
    pairs = [("D", "D-1", f"D-{i}") for i in range(2, 7)]
    gold = ["Conflict", "Conflict", "No conflict", "No conflict", "Conflict"]
    first = ["Conflict", "Conflict", "Conflict", "No conflict", "Undetermined"]  # wrong on the 3rd and 5th
    second = ["Conflict", "No conflict", "No conflict", "Conflict", "Undetermined"]  # wrong on the 2nd, 4th and 5th
    result = mcnemar([rec(g, v, pair=p) for g, v, p in zip(gold, first, pairs)],
                     [rec(g, v, pair=p) for g, v, p in zip(gold, second, pairs)])
    assert (result.only_first, result.only_second) == (2, 1)


def test_mcnemar_needs_the_same_pairs():
    with pytest.raises(ValueError):
        mcnemar([rec("Conflict", "Conflict", pair=("D", "D-1", "D-2"))], [rec("Conflict", "Conflict", pair=("D", "D-1", "D-3"))])
