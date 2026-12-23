"""Code shared by all models: configuration, seeding, the word encoder and prediction."""
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import AutoConfig, AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Read the YAML configuration; relative paths start at the repository root."""
    path = Path(path)
    with open(path if path.is_absolute() else ROOT / path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def set_seed(seed: int) -> None:
    """Fix every random number generator used in the project."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    """Return the best available device: CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average token vectors, ignoring padding.

    Args:
        hidden: token vectors, shape (batch, tokens, dim).
        mask: 1 for real tokens and 0 for padding, shape (batch, tokens).
    """
    weights = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp(min=1e-9)


def model_size(model: torch.nn.Module) -> dict[str, float]:
    """Return the number of parameters (millions) and their size in memory (MB)."""
    params = list(model.parameters())
    return {
        "parameters_m": sum(p.numel() for p in params) / 1e6,
        "size_mb": sum(p.numel() * p.element_size() for p in params) / 1e6,
    }


class WordEncoder(torch.nn.Module):
    """Transformer encoder that returns token vectors and a map from words to their tokens."""

    def __init__(self, name: str, max_length: int = 128, pretrained: bool = True) -> None:
        """Load the tokenizer and encoder; ``pretrained=False`` only builds the architecture."""
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        if pretrained:
            self.encoder = AutoModel.from_pretrained(name, dtype=torch.float32)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(name))
        self.max_length = max_length

    @property
    def dim(self) -> int:
        """Size of the token vectors."""
        return self.encoder.config.hidden_size

    def tokenize(self, sentences: list[list[str]]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Tokenize pre-split sentences.

        Returns:
            The encoder inputs, and a (batch, words, tokens) matrix whose row for a word averages
            the tokens of that word. Words cut off by ``max_length`` have an all-zero row.
        """
        batch = self.tokenizer(sentences, is_split_into_words=True, padding=True, truncation=True,
                               max_length=self.max_length, pad_to_multiple_of=8,
                               return_tensors="pt")
        width = max(1, max(len(words) for words in sentences))
        word_map = np.zeros((len(sentences), width, batch["input_ids"].shape[1]), np.float32)
        for row in range(len(sentences)):
            for column, word in enumerate(batch.word_ids(row)):
                if word is not None:
                    word_map[row, word, column] = 1.0
        word_map /= np.maximum(word_map.sum(-1, keepdims=True), 1.0)
        device = self.encoder.device
        return ({key: value.to(device) for key, value in batch.items()},
                torch.from_numpy(word_map).to(device))

    def forward(self, sentences: list[list[str]]) -> tuple[torch.Tensor, ...]:
        """Return token vectors, the attention mask and the word map of a batch of sentences."""
        inputs, word_map = self.tokenize(sentences)
        hidden = self.encoder(**inputs).last_hidden_state
        return hidden, inputs["attention_mask"], word_map


class PairScorer(torch.nn.Module):
    """Base class of the neural models: subclasses return a similarity in [0, 1] per pair."""

    def forward(self, pairs: list[dict[str, Any]]) -> torch.Tensor:
        """Return one similarity in [0, 1] per pair."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, pairs: list[dict[str, Any]], batch_size: int = 128) -> np.ndarray:
        """Return similarity scores on the 0-5 scale.

        Pairs are batched by length, which avoids most of the padding, and put back in order.
        """
        self.eval()
        order = sorted(range(len(pairs)),
                       key=lambda i: max(len(pairs[i]["words_a"]), len(pairs[i]["words_b"])))
        scores = np.zeros(len(pairs))
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            output = self([pairs[i] for i in index])
            scores[index] = output.float().cpu().numpy()
        return 5 * scores.clip(0, 1)
