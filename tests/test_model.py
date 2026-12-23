"""Tests for the forward pass, training and saving of the models."""
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from models.advanced import CHANNELS, AlignmentModel, align, soft_match
from models.baseline import SiameseModel, TfidfBaseline
from models.utils import load_config, mean_pool, set_seed
from src.preprocessing import make_pair
from src.training import load_model, make_batches, save_model, train

ENCODER = load_config()["model"]["encoder"]
PAIRS = [make_pair("A man is playing a guitar.", "A man plays the guitar."),
         make_pair("A dog runs in the park.", "The stock market fell sharply on Monday, he said."),
         make_pair("Stop!", "Stop!")]


@pytest.fixture(scope="module")
def model() -> AlignmentModel:
    """Alignment model with the pre-trained encoder, on the CPU."""
    set_seed(0)
    return AlignmentModel(ENCODER).eval()


def test_mean_pool_ignores_padding() -> None:
    """Padding tokens do not change the sentence vector."""
    hidden = torch.tensor([[[1.0], [3.0], [100.0]]])
    assert mean_pool(hidden, torch.tensor([[1, 1, 0]])).item() == 2.0


def test_soft_match_ignores_masked_columns_and_approaches_maximum() -> None:
    """Masked words get no weight; a low temperature gives the best match."""
    similarity = torch.tensor([[[0.2, 0.8, 0.99]]])
    match = soft_match(similarity, torch.tensor([[True, True, False]]), temperature=0.01)
    assert match.item() == pytest.approx(0.8, abs=1e-3)


def test_align_identical_units_scores_one() -> None:
    """Two identical sentences have a channel value of 1."""
    units, weights = torch.eye(3)[None], torch.full((1, 3), 1 / 3)
    assert align(units, units, weights, weights, 0.05).score.item() == pytest.approx(1, abs=1e-3)


def test_scores_are_on_the_scale_and_ordered(model: AlignmentModel) -> None:
    """Scores lie in 0-5, and a similar pair beats a different one."""
    scores = model.predict(PAIRS)
    assert ((scores >= 0) & (scores <= 5)).all()
    assert scores[0] > scores[1] and scores[2] == max(scores)


def test_score_is_symmetric_and_independent_of_the_batch(model: AlignmentModel) -> None:
    """Swapping the sentences or batching differently changes nothing."""
    swapped = [{"words_a": p["words_b"], "words_b": p["words_a"],
                "phrases_a": p["phrases_b"], "phrases_b": p["phrases_a"]} for p in PAIRS]
    together = model.predict(PAIRS)
    assert np.allclose(together, model.predict(swapped), atol=1e-3)
    assert np.allclose(together, [model.predict([p])[0] for p in PAIRS], atol=1e-3)


def test_weights_sum_to_one_and_skip_punctuation(model: AlignmentModel) -> None:
    """Word weights form an average over real words."""
    weights = model.analyze(PAIRS)["word"].weight_a.detach()
    assert torch.allclose(weights.sum(-1), torch.ones(3))
    assert weights[0, PAIRS[0]["words_a"].index(".")] == 0


@pytest.mark.parametrize("channel", CHANNELS)
def test_single_channel_ablations_run(channel: str) -> None:
    """The model works with only one channel."""
    scores = AlignmentModel(ENCODER, channels=[channel], learned_weights=False).predict(PAIRS)
    assert scores[0] > scores[1]


def test_unknown_channel_is_rejected() -> None:
    """A misspelt channel name raises an error."""
    with pytest.raises(ValueError):
        AlignmentModel(ENCODER, channels=["letter"])


def test_empty_and_very_long_sentences_do_not_crash(model: AlignmentModel) -> None:
    """Extreme lengths still give a finite score."""
    empty = {"words_a": [], "words_b": ["dog"], "phrases_a": [], "phrases_b": [[0]]}
    assert np.isfinite(model.predict([empty, make_pair("dog " * 400, "a dog")])).all()


def test_baselines_give_the_highest_score_to_identical_sentences() -> None:
    """TF-IDF and the siamese model rank an identical pair first."""
    assert TfidfBaseline().fit(PAIRS).predict(PAIRS)[2] == pytest.approx(5)
    assert SiameseModel(ENCODER).predict(PAIRS)[2] == pytest.approx(5, abs=1e-3)


def test_batches_contain_every_pair_once() -> None:
    """Batching neither loses nor repeats a pair."""
    pairs = [{"id": i, "words_a": ["x"] * (i % 7), "words_b": []} for i in range(100)]
    batches = make_batches(pairs, 8, random.Random(0))
    assert sorted(p["id"] for batch in batches for p in batch) == list(range(100))


def test_training_lowers_the_loss_and_the_model_can_be_saved(tmp_path: Path) -> None:
    """Training works, and a reloaded model gives the same scores."""
    set_seed(0)
    model = AlignmentModel(ENCODER)
    pairs = [{**p, "score": s} for p, s in zip(PAIRS, (4.8, 0.0, 5.0))] * 4
    settings = {**load_config()["training"], "epochs": 3, "batch_size": 4}
    history = train(model, pairs, pairs, settings, seed=0)
    assert history[-1]["loss"] < history[0]["loss"]
    save_model(model, tmp_path)
    loaded = load_model(tmp_path, torch.device("cpu"))
    assert np.allclose(loaded.predict(PAIRS), model.predict(PAIRS), atol=0.01)
