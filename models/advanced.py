"""Main model: a similarity score computed from word, phrase and sentence alignments."""
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from models.utils import PairScorer, WordEncoder, mean_pool
from src.preprocessing import is_word

Pair = dict[str, Any]
CHANNELS = ("word", "phrase", "sentence")


@dataclass
class Alignment:
    """Soft alignment between the units (words or phrases) of two sentences."""

    similarity: torch.Tensor    # cosine of every unit pair, (batch, units_a, units_b)
    match_a: torch.Tensor       # how well each unit of A is matched in B, (batch, units_a)
    match_b: torch.Tensor
    weight_a: torch.Tensor      # importance of each unit, sums to 1 per sentence
    weight_b: torch.Tensor
    score: torch.Tensor         # weighted average of the matches, (batch,)


def soft_match(similarity: torch.Tensor, mask: torch.Tensor, temperature: float) -> torch.Tensor:
    """Expected similarity of each row to its softly aligned columns.

    Args:
        similarity: cosine matrix, shape (batch, rows, columns).
        mask: True for real columns, shape (batch, columns).
        temperature: low values approach a hard maximum over the columns.
    """
    logits = (similarity / temperature).masked_fill(~mask[:, None, :], -1e4)
    return (logits.softmax(-1) * similarity * mask[:, None, :]).sum(-1)


def align(units_a: torch.Tensor, units_b: torch.Tensor, weight_a: torch.Tensor,
          weight_b: torch.Tensor, temperature: float) -> Alignment:
    """Align unit vectors in both directions and average the matches by unit importance."""
    similarity = F.normalize(units_a, dim=-1) @ F.normalize(units_b, dim=-1).transpose(1, 2)
    match_a = soft_match(similarity, weight_b > 0, temperature)
    match_b = soft_match(similarity.transpose(1, 2), weight_a > 0, temperature)
    score = ((weight_a * match_a).sum(-1) + (weight_b * match_b).sum(-1)) / 2
    return Alignment(similarity, match_a, match_b, weight_a, weight_b, score)


class AlignmentModel(PairScorer):
    """Interpretable siamese model.

    One encoder is shared by both sentences. Its token vectors give three similarities (channels):

    * word: every word is softly aligned with the words of the other sentence;
    * phrase: the same, between phrase vectors;
    * sentence: cosine of the two mean-pooled sentence vectors.

    The score is ``sigmoid(bias + sum_c gain_c * channel_c)`` with positive gains, so a better
    alignment can never lower the score. The alignments shown to a user are therefore the
    quantities from which the score is computed.
    """

    def __init__(self, encoder: str, max_length: int = 128, temperature: float = 0.1,
                 channels: tuple[str, ...] | list[str] = CHANNELS, learned_weights: bool = True,
                 pretrained: bool = True) -> None:
        """Build the model; ``channels`` and ``learned_weights`` are the ablation switches."""
        super().__init__()
        unknown = set(channels) - set(CHANNELS)
        if unknown or not channels:
            raise ValueError(f"channels must be a non-empty subset of {CHANNELS}")
        self.options = {"encoder": encoder, "max_length": max_length, "temperature": temperature,
                        "channels": list(channels), "learned_weights": learned_weights}
        self.words = WordEncoder(encoder, max_length, pretrained)
        self.temperature = temperature
        self.channels = [name for name in CHANNELS if name in channels]
        self.importance = torch.nn.Linear(self.words.dim, 1)
        torch.nn.init.zeros_(self.importance.weight)    # start from uniform word weights
        torch.nn.init.zeros_(self.importance.bias)
        self.importance.requires_grad_(learned_weights)
        self.raw_gains = torch.nn.Parameter(torch.full((len(self.channels),), 1.85))
        self.bias = torch.nn.Parameter(torch.tensor(-1.0 * len(self.channels)))

    @property
    def gains(self) -> torch.Tensor:
        """Positive weight of each active channel in the final score."""
        return F.softplus(self.raw_gains)

    def word_weights(self, words: torch.Tensor, sentences: list[list[str]],
                     word_map: torch.Tensor) -> torch.Tensor:
        """Importance of each word, normalized per sentence; punctuation gets zero."""
        mask = torch.zeros(words.shape[:2])
        for row, sentence in enumerate(sentences):
            for column, word in enumerate(sentence):
                mask[row, column] = float(is_word(word))
        mask = mask.to(words.device) * (word_map.sum(-1) > 0)    # drop truncated words
        weights = F.softplus(self.importance(words).squeeze(-1)) * mask
        return weights / weights.sum(-1, keepdim=True).clamp(min=1e-9)

    @staticmethod
    def pool_phrases(words: torch.Tensor, weights: torch.Tensor,
                     phrases: list[list[list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Build phrase vectors and weights from the weighted words of each phrase."""
        member = torch.zeros(len(phrases), max(1, max(map(len, phrases))), words.shape[1])
        for row, groups in enumerate(phrases):
            for column, group in enumerate(groups):
                member[row, column, group] = 1.0
        member = member.to(words.device) * weights[:, None, :]
        phrase_weights = member.sum(-1)
        vectors = member @ words / phrase_weights[..., None].clamp(min=1e-9)
        return vectors, phrase_weights

    def analyze(self, pairs: list[Pair]) -> dict[str, Any]:
        """Run the model and return every intermediate quantity used by the explanations."""
        sentences = [p["words_a"] for p in pairs] + [p["words_b"] for p in pairs]
        hidden, mask, word_map = self.words(sentences)
        words = word_map @ hidden
        weights = self.word_weights(words, sentences, word_map)
        output: dict[str, Any] = {"hidden": hidden, "mask": mask, "word_map": word_map,
                                  "word_weights": weights}
        scores = {}
        if "word" in self.channels:
            output["word"] = align(*words.chunk(2), *weights.chunk(2), self.temperature)
            scores["word"] = output["word"].score
        if "phrase" in self.channels:
            phrases = [p["phrases_a"] for p in pairs] + [p["phrases_b"] for p in pairs]
            vectors, phrase_weights = self.pool_phrases(words, weights, phrases)
            output["phrase"] = align(*vectors.chunk(2), *phrase_weights.chunk(2),
                                     self.temperature)
            scores["phrase"] = output["phrase"].score
        if "sentence" in self.channels:
            output["sentence"] = mean_pool(hidden, mask).chunk(2)
            scores["sentence"] = torch.cosine_similarity(*output["sentence"])
        stacked = torch.stack([scores[name] for name in self.channels], dim=-1)
        output["channel_scores"] = stacked
        output["score"] = torch.sigmoid(self.bias + stacked @ self.gains)
        return output

    def forward(self, pairs: list[Pair]) -> torch.Tensor:
        """Return one similarity in [0, 1] per pair."""
        return self.analyze(pairs)["score"]
