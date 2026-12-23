"""Score and explain sentence pairs with the trained model.

Usage: python -m src.inference "A man is playing a guitar." "Someone plays an instrument."
"""
import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from models.advanced import AlignmentModel
from models.utils import ROOT, load_config, model_size
from src.explanations import explain_alignment, explain_occlusion
from src.preprocessing import has_negation, is_word, make_pair
from src.training import load_model

MODEL_FOLDER = ROOT / "models" / "weights"
MAX_WORDS = 60


class InvalidInput(ValueError):
    """Raised, with a message for the user, when a text cannot be scored."""


@dataclass
class Link:
    """Two aligned phrases."""

    a: list[int]
    b: list[int]
    similarity: float


@dataclass
class Result:
    """Score of one sentence pair with everything needed to explain it."""

    score: float
    pair: dict[str, Any]
    channels: dict[str, float]              # similarity at each level
    effects: tuple[np.ndarray, np.ndarray]  # signed effect of each word
    links: list[Link]                       # matching phrases
    unmatched: dict[str, list[list[int]]]   # phrases without a counterpart
    word_similarity: np.ndarray
    milliseconds: float
    warnings: list[str] = field(default_factory=list)

    def text(self, side: str, positions: list[int]) -> str:
        """Return the words at some positions of sentence "a" or "b" as text."""
        return " ".join(self.pair[f"words_{side}"][i] for i in positions)


def check_text(text: Any, name: str) -> tuple[str, list[str]]:
    """Validate one input text and return it with possible warnings.

    Raises:
        InvalidInput: if the text is missing, contains no words, or is too long.
    """
    if not isinstance(text, str) or not text.strip():
        raise InvalidInput(f"{name} is empty. Please enter a sentence.")
    words = [w for w in text.split() if is_word(w)]
    if not words:
        raise InvalidInput(f"{name} contains no words, only symbols.")
    if len(words) > MAX_WORDS:
        raise InvalidInput(f"{name} has {len(words)} words; the limit is {MAX_WORDS}. "
                           "The model was trained on single sentences.")
    letters = [c for c in text if c.isalpha()]
    foreign = sum(ord(c) > 0x24F for c in letters)
    if foreign > len(letters) / 2:
        return text, [f"{name} does not look like English; the model only learned English."]
    return text, []


class SimilarityExplainer:
    """The trained model with its input checks and explanations."""

    def __init__(self, folder: Path = MODEL_FOLDER, device: str | None = None) -> None:
        """Load the model; the CPU is fast enough for single pairs."""
        self.model: AlignmentModel = load_model(folder, torch.device(device or "cpu"))
        self.threshold = load_config()["explanation"]["phrase_threshold"]
        self.size = model_size(self.model)
        self.size["file_mb"] = (folder / "model.safetensors").stat().st_size / 1e6

    def score_many(self, texts: list[tuple[Any, Any]]) -> list[float | str]:
        """Score many pairs; an invalid pair gives its error message instead of a score."""
        results: list[float | str] = []
        valid = []
        for row, (text_a, text_b) in enumerate(texts):
            try:
                valid.append((row, make_pair(check_text(text_a, "Sentence 1")[0],
                                             check_text(text_b, "Sentence 2")[0])))
                results.append(0.0)
            except InvalidInput as error:
                results.append(str(error))
        if valid:
            for (row, _), score in zip(valid, self.model.predict([p for _, p in valid])):
                results[row] = float(score)
        return results

    @torch.no_grad()
    def explain(self, text_a: str, text_b: str, method: str = "alignment") -> Result:
        """Score one pair and explain the score.

        Args:
            method: "alignment" reads the effects from the model itself in one pass;
                "occlusion" removes the words one by one, which is slower.
        """
        text_a, warnings_a = check_text(text_a, "Sentence 1")
        text_b, warnings_b = check_text(text_b, "Sentence 2")
        started = time.perf_counter()
        pair = make_pair(text_a, text_b)
        warnings = warnings_a + warnings_b
        if has_negation(pair["words_a"]) != has_negation(pair["words_b"]):
            warnings.append("Only one sentence is negated. The model often gives such pairs a "
                            "score that is too high.")
        output = self.model.analyze([pair])
        method_function = explain_occlusion if method == "occlusion" else explain_alignment
        effects = method_function(self.model, [pair])[0]
        links, unmatched = self.link_phrases(pair, output["phrase"].similarity[0].numpy())
        elapsed = 1000 * (time.perf_counter() - started)
        return Result(score=5 * float(output["score"][0]), pair=pair,
                      channels=dict(zip(self.model.channels,
                                        output["channel_scores"][0].tolist())),
                      effects=effects, links=links, unmatched=unmatched,
                      word_similarity=output["word"].similarity[0].numpy(),
                      milliseconds=elapsed, warnings=warnings)

    def link_phrases(self, pair: dict[str, Any], similarity: np.ndarray
                     ) -> tuple[list[Link], dict[str, list[list[int]]]]:
        """Link phrases that are each other's best match and similar enough."""
        groups_a, groups_b = pair["phrases_a"], pair["phrases_b"]
        similarity = similarity[:len(groups_a), :len(groups_b)]
        links, used_a, used_b = [], set(), set()
        for row in range(len(groups_a)):
            column = int(similarity[row].argmax())
            value = float(similarity[row, column])
            if int(similarity[:, column].argmax()) == row and value >= self.threshold:
                links.append(Link(groups_a[row], groups_b[column], value))
                used_a.add(row)
                used_b.add(column)
        return links, {"a": [g for i, g in enumerate(groups_a) if i not in used_a],
                       "b": [g for i, g in enumerate(groups_b) if i not in used_b]}


def verdict(score: float) -> str:
    """Describe a score with the wording of the STS annotation guidelines, shortened."""
    levels = ["on different topics", "not equivalent, but on the same topic",
              "not equivalent, but share some details", "roughly equivalent",
              "mostly equivalent", "equivalent in meaning"]
    return levels[int(np.clip(round(score), 0, 5))]


def main() -> None:
    """Explain one pair from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentence_1")
    parser.add_argument("sentence_2")
    args = parser.parse_args()
    try:
        result = SimilarityExplainer().explain(args.sentence_1, args.sentence_2)
    except InvalidInput as error:
        parser.error(str(error))
    print(f"score {result.score:.2f} / 5: {verdict(result.score)}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    print("levels: " + ", ".join(f"{k} {v:.2f}" for k, v in result.channels.items()))
    for link in result.links:
        print(f'  match {link.similarity:.2f}: "{result.text("a", link.a)}" <-> '
              f'"{result.text("b", link.b)}"')
    for number, side in enumerate("ab", start=1):
        for group in result.unmatched[side]:
            print(f'  only in sentence {number}: "{result.text(side, group)}"')


if __name__ == "__main__":
    main()
