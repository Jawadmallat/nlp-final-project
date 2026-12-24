"""Blind rating of explanations by one person. The method behind each item is hidden.

Usage:
    python -m src.rating_app              # prepare the items (once, after training)
    streamlit run src/rating_app.py       # rate them; answers are saved after every click
    python report/build.py                # adds the ratings to the report
"""
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import friedmanchisquare

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))    # Streamlit starts this file from outside the package

ITEMS = ROOT / "data" / "processed" / "rating_items.json"
ANSWERS = ROOT / "results" / "human_ratings.json"
SUMMARY = ROOT / "results" / "human_rating_summary.json"
METHODS = ("alignment", "occlusion", "lime", "random")
PAIRS = 10
SCALE = {1: "1: makes no sense", 2: "2", 3: "3: partly", 4: "4", 5: "5: fully convincing"}


def prepare() -> None:
    """Explain a few STS-B test pairs with every method and shuffle the results."""
    from models.utils import get_device, load_config
    from src.explanation_eval import explain_all
    from src.preprocessing import is_word, load_pairs
    from src.training import load_model

    config = load_config()
    rng = random.Random(config["seed"] + 1)
    usable = [p for p in load_pairs("stsb_test")
              if all(5 <= sum(map(is_word, p[k])) <= 14 for k in ("words_a", "words_b"))]
    bins: list[list[dict]] = [[] for _ in range(5)]    # two pairs per point of the score scale
    for pair in usable:
        bins[min(4, int(pair["score"]))].append(pair)
    pairs = [pair for group in bins for pair in rng.sample(group, PAIRS // 5)]
    model = load_model(ROOT / "checkpoints" / f"alignment_seed{config['seed']}", get_device())
    explanations, _ = explain_all(model, pairs, config)
    scores = model.predict(pairs)
    items = [{"item": f"{pair['id']}|{method}", "words_a": pair["words_a"],
              "words_b": pair["words_b"], "score": float(score),
              "effects": [side.tolist() for side in explanations[method][row]]}
             for row, (pair, score) in enumerate(zip(pairs, scores)) for method in METHODS]
    rng.shuffle(items)
    ITEMS.write_text(json.dumps(items), encoding="utf-8")
    print(f"{len(items)} items written to {ITEMS}")


def summarize() -> dict[str, Any]:
    """Average the ratings per method; ``rated`` is 0 as long as nobody has rated anything."""
    answers = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    grouped = {method: [value for item, value in answers.items() if item.endswith(f"|{method}")]
               for method in METHODS}
    summary = {"rated": len(answers), "items": PAIRS * len(METHODS),
               "methods": {method: {"n": len(values), "mean": float(np.mean(values)),
                                    "std": float(np.std(values))}
                           for method, values in grouped.items() if values}}
    if len(answers) == summary["items"]:    # Friedman test: same pairs for every method
        pairs = sorted({item.rsplit("|", 1)[0] for item in answers})
        ratings = [[answers[f"{pair}|{method}"] for pair in pairs] for method in METHODS]
        summary["friedman_p"] = float(friedmanchisquare(*ratings).pvalue)
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def rate() -> None:
    """Show one item at a time and save each answer at once."""
    import streamlit as st

    from src.visualization import highlighted_sentence

    st.set_page_config(page_title="Rate explanations")
    items = json.loads(ITEMS.read_text(encoding="utf-8"))
    answers = json.loads(ANSWERS.read_text(encoding="utf-8")) if ANSWERS.exists() else {}
    remaining = [item for item in items if item["item"] not in answers]
    st.progress(1 - len(remaining) / len(items), f"{len(items) - len(remaining)} of {len(items)}")
    if not remaining:
        st.success("All items are rated. Thank you! You can close this page.")
        return
    item = remaining[0]
    st.write(f"The model gave these sentences a similarity of **{item['score']:.1f} out of 5**.")
    effects = [np.array(values) for values in item["effects"]]
    largest = max(float(np.abs(values).max(initial=0)) for values in effects)
    for words, values in zip((item["words_a"], item["words_b"]), effects):
        st.markdown(highlighted_sentence(words, values, largest), unsafe_allow_html=True)
    st.caption("Blue, solid line: said to raise the score. Orange, dashed line: said to lower it.")
    st.write("**Do the marked words show why these sentences are similar or different?**")
    for column, (value, label) in zip(st.columns(5), SCALE.items()):
        if column.button(label, key=f"{item['item']}-{value}", width="stretch"):
            answers[item["item"]] = value
            ANSWERS.write_text(json.dumps(answers, indent=2) + "\n", encoding="utf-8")
            st.rerun()


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx

    if get_script_run_ctx(suppress_warning=True) is None:
        prepare()
    else:
        rate()
