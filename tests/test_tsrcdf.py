"""The TSRCDF-SS baseline: its loss against hand-worked values, its training data and its features."""

import pytest
import torch

from conflict_detection.data import TEST_DOCUMENTS, load
from conflict_detection.tsrcdf import (
    CN_PATH,
    CONFLICT,
    NEUTRAL,
    Example,
    afc_loss,
    development_examples,
    load_cn,
    pair_features,
    split_cn,
)


def _loss(probs, labels, mix, gamma=2.0):
    return afc_loss(torch.tensor(probs), torch.tensor(labels), torch.tensor(mix), gamma).item()


def test_loss_of_one_pair_matches_the_hand_worked_value():
    # The average prediction equals the target mix, so only two terms remain:
    #   focal       0.4 * (1 - 0.6)^2 * -ln 0.6            =  0.032693
    #   confidence  0.1 * (0.4 ln 0.4 + 0.6 ln 0.6)        = -0.067301
    assert _loss([[0.4, 0.6]], [CONFLICT], [0.4, 0.6]) == pytest.approx(-0.034608, abs=1e-5)


def test_loss_of_a_batch_averages_the_pairs_and_compares_the_average_prediction_with_the_mix():
    # Average prediction (0.5, 0.5).
    #   focal       0.4 * mean(0.2^2 * -ln 0.8, 0.2^2 * -ln 0.8)       =  0.003570
    #   confidence  0.1 * (0.8 ln 0.8 + 0.2 ln 0.2)                    = -0.050040
    #   class mix   0.1 * (0.39 ln(0.39 / 0.5) + 0.61 ln(0.61 / 0.5))  =  0.002440
    assert _loss([[0.8, 0.2], [0.2, 0.8]], [NEUTRAL, CONFLICT], [0.39, 0.61]) == pytest.approx(-0.044030, abs=1e-5)


def test_higher_gamma_lowers_the_weight_of_a_pair_the_model_already_gets_right():
    easy = [[0.1, 0.9]], [CONFLICT], [0.1, 0.9]
    assert _loss(*easy, gamma=3.0) < _loss(*easy, gamma=2.0)


def test_loss_is_finite_for_a_fully_confident_wrong_prediction():
    assert torch.isfinite(torch.tensor(_loss([[1.0, 0.0]], [CONFLICT], [0.39, 0.61])))


def test_features_are_both_vectors_and_their_difference_from_each_encoder_in_turn():
    first = {"a": torch.tensor([5.0, 1.0]), "b": torch.tensor([2.0, 3.0])}
    second = {"a": torch.tensor([10.0]), "b": torch.tensor([4.0])}
    assert pair_features([("a", "b")], [first, second]).tolist() == [[5, 1, 2, 3, 3, -2, 10, 4, 6]]


def test_split_keeps_every_copy_of_a_pair_on_one_side_in_either_order():
    cn = [Example(f"r{i}", f"s{i}", i % 2) for i in range(100)]
    cn += [Example(e.text_2, e.text_1, e.label) for e in cn[:50]] + cn[50:75]
    train, held_out = split_cn(cn)
    assert len(train) + len(held_out) == len(cn)
    assert held_out
    pairs = [{frozenset((e.text_1, e.text_2)) for e in side} for side in (train, held_out)]
    assert not pairs[0] & pairs[1]


def test_every_development_pair_is_used_with_its_label():
    examples = development_examples(load())
    assert len(examples) == 190
    assert sum(e.label == CONFLICT for e in examples) == 26


@pytest.mark.skipif(not CN_PATH.exists(), reason="CN is downloaded by scripts/run_tsrcdf.py")
def test_no_test_requirement_is_trained_on():
    def norm(text):
        return " ".join(text.lower().split()).rstrip(".")

    dataset = load()
    trained_on = {norm(t) for e in load_cn() + development_examples(dataset) for t in (e.text_1, e.text_2)}
    test_texts = {norm(r.text) for d in TEST_DOCUMENTS for r in dataset.documents[d].requirements}
    assert not trained_on & test_texts


@pytest.mark.skipif(not CN_PATH.exists(), reason="CN is downloaded by scripts/run_tsrcdf.py")
def test_cn_split_sizes_and_class_mix():
    train, held_out = split_cn(load_cn())
    assert (len(train), len(held_out)) == (8058, 895)
    shares = [sum(e.label for e in side) / len(side) for side in (train, held_out)]
    assert shares[0] == pytest.approx(shares[1], abs=0.005)
