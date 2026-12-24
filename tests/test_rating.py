"""Test for the summary of the blind ratings."""
import json
from pathlib import Path

import pytest

from src import rating_app


def test_summary_groups_ratings_by_method(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Ratings are averaged separately for each method."""
    monkeypatch.setattr(rating_app, "ANSWERS", tmp_path / "answers.json")
    monkeypatch.setattr(rating_app, "SUMMARY", tmp_path / "summary.json")
    assert rating_app.summarize()["rated"] == 0
    rating_app.ANSWERS.write_text(json.dumps({"x|lime": 4, "y|lime": 2, "x|random": 1}))
    summary = rating_app.summarize()
    assert summary["rated"] == 3 and summary["methods"]["lime"]["mean"] == 3


def test_summary_compares_methods_once_everything_is_rated(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The Friedman test needs all ratings, and is significant for a perfectly stable ranking."""
    monkeypatch.setattr(rating_app, "ANSWERS", tmp_path / "answers.json")
    monkeypatch.setattr(rating_app, "SUMMARY", tmp_path / "summary.json")
    answers = {f"{pair}|{method}": rank for pair in range(rating_app.PAIRS)
               for rank, method in enumerate(rating_app.METHODS, start=1)}
    rating_app.ANSWERS.write_text(json.dumps(answers))
    assert rating_app.summarize()["friedman_p"] < 0.001
    answers.popitem()
    rating_app.ANSWERS.write_text(json.dumps(answers))
    assert "friedman_p" not in rating_app.summarize()
