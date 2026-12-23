"""Tests for the similarity metrics, the statistics and the alignment metric."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from models.utils import ROOT
from src.evaluation import (bootstrap_metric, bootstrap_p_value, holm, interval, pearson, rmse,
                            spearman)
from src.explanation_eval import (alignment_counts, alignment_f1, highlight_auc,
                                  mark_content_words, mutual_links)

OFFICIAL_SCORER = ROOT / "data" / "raw" / "ists" / "test" / "test_goldStandard" / "evalF1.pl"


def test_correlations_match_scipy_with_ties() -> None:
    """Pearson and Spearman equal SciPy's values, also with tied scores."""
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 5, 200).astype(float), rng.normal(size=200)
    assert pearson(x, y) == pytest.approx(stats.pearsonr(x, y)[0])
    assert spearman(x, y) == pytest.approx(stats.spearmanr(x, y)[0])


def test_constant_predictions_have_zero_correlation() -> None:
    """A constant prediction gives 0 instead of a division by zero."""
    assert spearman(np.ones(5), np.arange(5.0)) == 0


def test_rmse() -> None:
    """RMSE of a case worked out by hand."""
    assert rmse(np.array([1.0, 3.0]), np.array([0.0, 0.0])) == pytest.approx(np.sqrt(5))


def test_bootstrap_interval_contains_the_estimate_and_is_repeatable() -> None:
    """The interval surrounds the estimate, and the seed fixes it."""
    rng = np.random.default_rng(1)
    gold = rng.normal(size=300)
    predicted = gold + rng.normal(size=300)
    first = bootstrap_metric(spearman, predicted, gold, 1000, seed=3)
    low, high = interval(first)
    assert low < spearman(predicted, gold) < high
    assert np.array_equal(first, bootstrap_metric(spearman, predicted, gold, 1000, seed=3))


def test_p_value_separates_real_and_absent_differences() -> None:
    """A clear shift is significant; symmetric noise is not."""
    rng = np.random.default_rng(2)
    assert bootstrap_p_value(rng.normal(5, 1, 2000)) < 0.01
    assert bootstrap_p_value(rng.normal(0, 1, 2000)) > 0.5


def test_holm_correction() -> None:
    """Holm's correction of p-values worked out by hand."""
    corrected = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert corrected == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_mutual_links_need_agreement_and_threshold() -> None:
    """Units are linked only if both prefer each other and are similar."""
    similarity = np.array([[0.9, 0.2], [0.8, 0.3]])
    assert mutual_links(similarity, [[0], [1]], [[0], [1, 2]], 0.5) == {(0, 0)}


def test_alignment_f1_of_a_perfect_and_an_empty_system() -> None:
    """Perfect links score 1, no links score 0."""
    gold = {(0, 0), (0, 1), (2, 2)}
    assert alignment_f1(alignment_counts(gold, gold)) == pytest.approx(1)
    assert alignment_f1(alignment_counts(set(), gold)) == 0


def test_highlight_auc_uses_the_label() -> None:
    """High values should mark entailment, low values contradiction."""
    pair = {"words_a": ["cat"], "words_b": ["dog", "."], "label": "contradiction",
            "highlights_a": [[1], [1], [0]], "highlights_b": [[0, 0]] * 3}
    explanation = (np.array([-1.0]), np.array([0.5, 0.0]))
    assert highlight_auc(pair, explanation) == 1
    assert highlight_auc({**pair, "label": "entailment"}, explanation) == 0


def write_wa(path: Path, pairs: list[set[tuple[int, int]]], size: int) -> None:
    """Write word links in the iSTS format, one alignment per link."""
    lines = []
    for number, links in enumerate(pairs, start=1):
        text = " ".join(f"w{i}" for i in range(size))
        tokens = "\n".join(f"{i + 1} w{i} : " for i in range(size))
        rows = [f"{i + 1} <==> {j + 1} // EQUI // 5 // x <==> y" for i, j in sorted(links)]
        lines += [f'<sentence id="{number}" status="">', f"// {text}", f"// {text}", "<source>",
                  tokens, "</source>", "<translation>", tokens, "</translation>", "<alignment>",
                  *rows, "</alignment>", "</sentence>", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


@pytest.mark.skipif(not OFFICIAL_SCORER.exists() or not shutil.which("perl"),
                    reason="needs the downloaded iSTS data and Perl")
def test_alignment_f1_matches_the_official_scorer(tmp_path: Path) -> None:
    """The F1 equals the output of the official iSTS Perl script."""
    rng = np.random.default_rng(4)
    size = 6
    gold, system = [[{(i, j) for i in range(size) for j in range(size) if rng.random() < rate}
                     for _ in range(20)] for rate in (0.25, 0.2)]
    write_wa(tmp_path / "gold.wa", gold, size)
    write_wa(tmp_path / "system.wa", system, size)
    output = subprocess.run(["perl", str(OFFICIAL_SCORER), str(tmp_path / "gold.wa"),
                             str(tmp_path / "system.wa")], capture_output=True, text=True).stdout
    official = float(output.split("F1 Ali")[1].split()[0])
    counts = sum(alignment_counts(s, g) for s, g in zip(system, gold))
    assert float(alignment_f1(counts)) == pytest.approx(official, abs=1e-4)


def test_content_word_control_ignores_stop_words() -> None:
    """The control marks content words and nothing else."""
    marked = mark_content_words([{"words_a": ["The", "dog", "is", "asleep"], "words_b": ["it"]}])
    assert marked[0][0].tolist() == [0, 1, 0, 1]
    assert marked[0][1].tolist() == [0]
