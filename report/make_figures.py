"""Draw the figures of the report from results/ and the demo model.

Usage: python report/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIGURES = ROOT / "report" / "figures"
BLUE, ORANGE = "#1f5fa8", "#c95410"


def read(name: str) -> dict:
    """Load one results file."""
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def example() -> None:
    """Phrase alignment of one pair, drawn by the same code as the demo."""
    from src.inference import SimilarityExplainer
    from src.visualization import alignment_svg

    result = SimilarityExplainer().explain("A man is slicing a tomato.",
                                           "Someone is cutting a tomato into pieces.")
    (FIGURES / "example.svg").write_text(alignment_svg(result), encoding="utf-8")


def errors() -> None:
    """Mean error by human score, and the largest errors against word overlap."""
    summary = read("error_summary")
    table = pd.read_csv(ROOT / "results" / "errors.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.6, 2.4), width_ratios=[1, 1.25])
    bins = summary["mean_error_by_human_score"]
    left.bar(list(bins), list(bins.values()),
             color=[ORANGE if value > 0 else BLUE for value in bins.values()])
    left.axhline(0, color="black", linewidth=0.8)
    left.set(xlabel="human score", ylabel="mean error (points)")
    right.scatter(table["word_overlap"], table["error"], s=11,
                  color=[ORANGE if value > 0 else BLUE for value in table["error"]])
    right.axhline(0, color="black", linewidth=0.8)
    right.set(xlabel="word overlap (Jaccard)", ylabel="error (points)")
    save(fig, "errors.svg")


def save(fig: plt.Figure, name: str) -> None:
    """Remove the frame lines that carry no information and save the figure."""
    for axis in fig.axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES / name, metadata={"Date": None})
    plt.close(fig)


def draw_all() -> None:
    """Draw every figure of the report into report/figures."""
    plt.rcParams.update({"font.size": 9, "svg.hashsalt": "report", "font.family": "sans-serif"})
    FIGURES.mkdir(parents=True, exist_ok=True)
    example()
    errors()


if __name__ == "__main__":
    draw_all()
