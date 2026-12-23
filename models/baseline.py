"""Baselines: TF-IDF cosine, siamese sentence encoder, and a black-box cross-encoder."""
from typing import Any

import numpy as np
import torch
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression

from models.utils import PairScorer, WordEncoder, mean_pool

Pair = dict[str, Any]


class TfidfBaseline:
    """Cosine similarity of TF-IDF vectors, the simplest baseline."""

    def __init__(self) -> None:
        """Create a vectorizer that takes sentences already split into words."""
        self.vectorizer = TfidfVectorizer(analyzer=lambda words: [w.lower() for w in words])

    def fit(self, pairs: list[Pair]) -> "TfidfBaseline":
        """Learn the vocabulary and IDF weights from both sides of the training pairs."""
        self.vectorizer.fit([p["words_a"] for p in pairs] + [p["words_b"] for p in pairs])
        return self

    def predict(self, pairs: list[Pair]) -> np.ndarray:
        """Return the cosine similarity scaled to 0-5."""
        left = self.vectorizer.transform([p["words_a"] for p in pairs])
        right = self.vectorizer.transform([p["words_b"] for p in pairs])
        return 5 * np.asarray(left.multiply(right).sum(axis=1)).ravel()


class SiameseModel(PairScorer):
    """Shared encoder, mean pooling and cosine similarity (Reimers and Gurevych, 2019)."""

    def __init__(self, encoder: str, max_length: int = 128) -> None:
        """Load the shared encoder."""
        super().__init__()
        self.words = WordEncoder(encoder, max_length)

    def forward(self, pairs: list[Pair]) -> torch.Tensor:
        """Return the cosine similarity of the two sentence vectors."""
        hidden, mask, _ = self.words([p["words_a"] for p in pairs] + [p["words_b"] for p in pairs])
        left, right = mean_pool(hidden, mask).chunk(2)
        return torch.cosine_similarity(left, right)


class CrossEncoderReference:
    """Published cross-encoder already trained on STS-B: accurate, but it explains nothing."""

    def __init__(self, name: str, device: torch.device) -> None:
        """Load the published weights."""
        self.model = CrossEncoder(name, device=str(device))

    def predict(self, pairs: list[Pair]) -> np.ndarray:
        """Return similarity scores on the 0-5 scale."""
        texts = [(" ".join(p["words_a"]), " ".join(p["words_b"])) for p in pairs]
        return 5 * np.asarray(self.model.predict(texts, batch_size=64, show_progress_bar=False))


class Calibrated:
    """Linear map from the raw scores of an untrained model to the human scale.

    It cannot change Spearman or Pearson correlation; it only makes the RMSE meaningful.
    """

    def __init__(self, model: Any, train: list[Pair]) -> None:
        """Fit slope and intercept on the training pairs."""
        self.model = model
        gold = [p["score"] for p in train]
        self.line = LinearRegression().fit(model.predict(train)[:, None], gold)

    def predict(self, pairs: list[Pair]) -> np.ndarray:
        """Return calibrated scores, clipped to 0-5."""
        return self.line.predict(self.model.predict(pairs)[:, None]).clip(0, 5)
