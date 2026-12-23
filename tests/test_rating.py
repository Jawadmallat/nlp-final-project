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
