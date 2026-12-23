"""Tests for the explanation methods."""
import pytest
import torch

from models.advanced import AlignmentModel
from models.utils import load_config, set_seed
from src.explanations import (explain_alignment, explain_attention, explain_lime,
                              explain_occlusion, explain_random, remove_words, word_positions)
from src.preprocessing import make_pair

PAIRS = [make_pair("A man is playing a guitar.", "A man is playing a piano."),
         make_pair("Two dogs run, fast.", "Dogs run.")]


@pytest.fixture(scope="module")
def model() -> AlignmentModel:
    """Alignment model with non-uniform word weights, on the CPU."""
    set_seed(0)
    model = AlignmentModel(load_config()["model"]["encoder"]).eval()
    torch.nn.init.normal_(model.importance.weight, std=0.5)
    return model


def test_remove_words_keeps_phrases_consistent() -> None:
    """Phrases still point at the right words after a deletion."""
    shorter = remove_words(PAIRS[0], {0, 2, 3}, set())
    assert shorter["words_a"] == ["man", "a", "guitar", "."]
    assert shorter["phrases_a"] == [[0], [1, 2]]
    assert shorter["words_b"] == PAIRS[0]["words_b"]


def test_every_method_gives_one_value_per_word_and_zero_for_punctuation(
        model: AlignmentModel) -> None:
    """All five methods share the same output format."""
    results = [explain_alignment(model, PAIRS), explain_occlusion(model, PAIRS),
               explain_lime(model, PAIRS, samples=32), explain_attention(model, PAIRS),
               explain_random(PAIRS)]
    for explanations in results:
        for pair, sides in zip(PAIRS, explanations):
            assert [len(s) for s in sides] == [len(pair["words_a"]), len(pair["words_b"])]
            words = set(word_positions(pair))
            for side, values in enumerate(sides):
                assert all(values[i] == 0 for i in range(len(values)) if (side, i) not in words)


@pytest.mark.parametrize("channel", ["word", "sentence"])
def test_alignment_effect_is_the_derivative_of_the_channel(model: AlignmentModel,
                                                           channel: str) -> None:
    """Compare with a numerical derivative: give one word slightly more weight."""
    pair, step = PAIRS[0], 1e-3
    value = explain_alignment(model, [pair], (channel,))[0][0][5]
    output = model.analyze([pair])
    gain = model.gains[model.channels.index(channel)].item()
    if channel == "word":
        part = output["word"]
        weight = part.weight_a[0].detach().double().clone()
        match = part.match_a[0].detach().double()
        before = (weight * match).sum() / weight.sum()
        weight[5] *= 1 + step
        after = (weight * match).sum() / weight.sum()
        numeric = (after - before) / 2 / step
    else:
        hidden = output["hidden"][0].detach().double()
        other = output["sentence"][1][0].detach().double()
        tokens = output["mask"][0].double().clone()
        before = torch.cosine_similarity((hidden * tokens[:, None]).sum(0), other, dim=0)
        tokens[output["word_map"][0, 5] > 0] *= 1 + step
        after = torch.cosine_similarity((hidden * tokens[:, None]).sum(0), other, dim=0)
        numeric = (after - before) / step
    assert value == pytest.approx(gain * float(numeric), rel=0.02, abs=1e-5)


def test_phrase_effects_sum_to_zero_per_sentence(model: AlignmentModel) -> None:
    """Effects are measured against the average match, so they cancel out."""
    for sides in explain_alignment(model, PAIRS, ("phrase",)):
        assert all(abs(values.sum()) < 1e-5 for values in sides)


def test_occlusion_is_the_score_drop_without_the_word(model: AlignmentModel) -> None:
    """Occlusion equals the difference of two real model scores."""
    pair = PAIRS[0]
    values = explain_occlusion(model, [pair])[0]
    drop = model.predict([pair])[0] - model.predict([remove_words(pair, set(), {5})])[0]
    assert values[1][5] == pytest.approx(drop, abs=1e-3)
