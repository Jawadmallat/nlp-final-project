"""Tests for the rules that sort errors into categories."""
import pytest

from src.error_analysis import categorize
from src.preprocessing import tokenize


@pytest.mark.parametrize("text_a, text_b, error, expected", [
    ("The boy is playing.", "The boy is not playing.", 2, "negation"),
    ("Stocks close 0.39% higher", "Stocks close 2.47% higher", 2, "number_or_date"),
    ("The dog chases the cat.", "The cat chases the dog.", 2, "reordered"),
    ("A parrot is talking.", "A parrot is talking into a microphone.", 2, "extra_detail"),
    ("A player bounces a ball.", "A player catches a ball.", 2, "different_action"),
    ("A skateboarder jumps off the stairs.", "A dog jumps off the stairs.", 2,
     "different_entity"),
    ("The gate is blue.", "The gate is yellow.", 2, "different_attribute"),
    ("Iran moderate wins presidency", "Iran threatens oil price war", 2, "same_topic"),
    ("This is acceptable.", "Yes, that seems fine to me.", -2, "hidden_paraphrase"),
    ("A man puts on eye shadow.", "A man puts makeup on his eye.", -2, "partial_match"),
])
def test_categories(text_a: str, text_b: str, error: float, expected: str) -> None:
    """Each rule assigns the expected category to a typical pair."""
    pair = {"words_a": tokenize(text_a), "words_b": tokenize(text_b)}
    assert categorize(pair, error) == expected
