"""Tests for input checks, explanations of single pairs, and the drawings."""
from pathlib import Path

import pytest

from models.advanced import AlignmentModel
from models.utils import load_config, set_seed
from src.inference import MAX_WORDS, InvalidInput, SimilarityExplainer, check_text, verdict
from src.training import save_model
from src.visualization import alignment_svg, highlighted_pair


@pytest.fixture(scope="module")
def explainer(tmp_path_factory: pytest.TempPathFactory) -> SimilarityExplainer:
    """Explainer around a saved, untrained alignment model."""
    set_seed(0)
    folder: Path = tmp_path_factory.mktemp("model")
    save_model(AlignmentModel(load_config()["model"]["encoder"]), folder)
    return SimilarityExplainer(folder)


@pytest.mark.parametrize("text", ["", "   ", "?!", None, 3.5, "word " * (MAX_WORDS + 1)])
def test_invalid_texts_are_rejected(text: object) -> None:
    """Empty, symbol-only and overlong texts raise InvalidInput."""
    with pytest.raises(InvalidInput):
        check_text(text, "Sentence 1")


def test_other_scripts_give_a_warning() -> None:
    """Text in another script is scored, but with a warning."""
    assert check_text("Привет мир", "Sentence 1")[1]
    assert not check_text("Un café très agréable", "Sentence 1")[1]


def test_explain_covers_every_phrase_once(explainer: SimilarityExplainer) -> None:
    """Each phrase is either linked or listed as unmatched."""
    result = explainer.explain("A man is slicing a tomato.", "Someone cuts a tomato.")
    assert 0 <= result.score <= 5
    covered = [link.a for link in result.links] + result.unmatched["a"]
    assert sorted(covered) == sorted(result.pair["phrases_a"])


def test_score_many_reports_problems_per_row(explainer: SimilarityExplainer) -> None:
    """One invalid row does not stop the other rows."""
    results = explainer.score_many([("A dog runs.", "A dog runs."), ("", "A dog.")])
    assert isinstance(results[0], float) and "empty" in results[1]


def test_drawings_escape_user_text(explainer: SimilarityExplainer) -> None:
    """User text cannot inject HTML into the page."""
    result = explainer.explain("a <script> tag", "a <script> tag")
    result.pair["words_a"][2] = "<b>script</b>"
    for drawing in (highlighted_pair(result), alignment_svg(result)):
        assert "<b>" not in drawing and "&lt;b&gt;" in drawing


def test_verdict_covers_the_scale() -> None:
    """Every score from 0 to 5 has a description."""
    assert verdict(0) != verdict(5) and verdict(7) == verdict(5)


def test_negation_in_one_sentence_gives_a_warning(explainer: SimilarityExplainer) -> None:
    """The known weakness is announced only when it applies."""
    result = explainer.explain("The boy is playing.", "The boy isn't playing.")
    assert any("negated" in warning for warning in result.warnings)
    assert not explainer.explain("The boy is playing.", "A boy plays.").warnings
