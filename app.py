"""Streamlit demo: score two sentences and see why they are similar or different.

Usage: streamlit run app.py
"""
import json
from typing import Any

import pandas as pd
import streamlit as st

from models.utils import ROOT
from src.inference import InvalidInput, Result, SimilarityExplainer, verdict
from src.preprocessing import is_word
from src.visualization import alignment_svg, highlighted_pair

MAX_ROWS = 500
EXAMPLES = {
    "Paraphrase": ("A man is slicing a tomato.", "Someone is cutting a tomato into pieces."),
    "One detail differs": ("A woman is playing the violin.", "A woman is playing the flute."),
    "Unrelated": ("The cat sleeps on the sofa.", "Oil prices rose sharply on Monday."),
    "News headline": ("Three dead after explosion at chemical plant in Texas",
                      "Texas chemical plant blast kills three workers"),
    "Known weakness: negation": ("The boy is playing outside.",
                                 "The boy is not playing outside."),
    "Known weakness: swapped roles": ("The dog is chasing the cat.",
                                      "The cat is chasing the dog."),
}


@st.cache_resource(show_spinner="Loading the model…")
def load_explainer() -> SimilarityExplainer:
    """Load the model once for all visitors."""
    return SimilarityExplainer()


def use_example() -> None:
    """Copy the chosen example into the two text boxes."""
    choice = st.session_state.example
    if choice:
        st.session_state.text_a, st.session_state.text_b = EXAMPLES[choice]


def show_score(result: Result) -> None:
    """Show the score with its meaning and the similarity at each level."""
    left, right = st.columns([1, 2], gap="large")
    with left:
        st.metric("Similarity", f"{result.score:.1f} / 5")
        st.progress(min(1.0, result.score / 5))
        st.write(f"The model rates them as **{verdict(result.score)}**.")
    with right:
        st.markdown("**Similarity at each level** (1 = identical)")
        names = {"word": "Words", "phrase": "Phrases", "sentence": "Whole sentence"}
        for column, (name, value) in zip(st.columns(3), result.channels.items()):
            column.metric(names[name], f"{value:.2f}")
        st.caption("The model combines these three numbers, and nothing else, into the score.")


def show_explanation(result: Result) -> None:
    """Show which words and phrases match, which differ, and the full word matrix."""
    st.subheader("Which words raise or lower the score")
    st.radio("Measure the effect of a word", ["alignment", "occlusion"], horizontal=True,
             key="method", format_func={
                 "alignment": "From the model's own alignments (fast)",
                 "occlusion": "By removing each word in turn (slower)"}.get)
    st.markdown(highlighted_pair(result), unsafe_allow_html=True)
    st.caption("Blue, solid line: matches better than the average word, so it raises the score. "
               "Orange, dashed line: matches worse than average, so it lowers the score. "
               "Point at a word to see its value.")
    st.subheader("Which phrases correspond")
    st.markdown(alignment_svg(result), unsafe_allow_html=True)
    st.caption("Lines join phrases that are each other's best match; the number is their "
               "similarity, and a thin line is a weak match. Dashed orange phrases have no "
               "counterpart.")
    for number, side in enumerate("ab", start=1):
        if result.unmatched[side]:
            texts = ", ".join(f"“{result.text(side, g)}”" for g in result.unmatched[side])
            st.text(f"Only in sentence {number}: {texts}")
    with st.expander("Similarity of every word pair"):
        rows = [i for i, w in enumerate(result.pair["words_a"]) if is_word(w)]
        columns = [i for i, w in enumerate(result.pair["words_b"]) if is_word(w)]
        # Numbering keeps repeated words apart, because a table needs unique labels.
        table = pd.DataFrame(result.word_similarity[rows][:, columns],
                             index=[f"{i + 1}. {result.pair['words_a'][i]}" for i in rows],
                             columns=[f"{i + 1}. {result.pair['words_b'][i]}" for i in columns])
        st.dataframe(table.style.format("{:.2f}").background_gradient("Blues", vmin=0, vmax=1))


def compare_tab(explainer: SimilarityExplainer) -> None:
    """Interactive comparison of two sentences."""
    st.pills("Examples", list(EXAMPLES), key="example", on_change=use_example)
    left, right = st.columns(2)
    text_a = left.text_area("Sentence 1", key="text_a", height=72)
    text_b = right.text_area("Sentence 2", key="text_b", height=72)
    # The choice is drawn below the score, next to the explanation it changes.
    method = st.session_state.get("method", "alignment")
    if not text_a.strip() and not text_b.strip():
        st.info("Enter two sentences or choose an example.")
        return
    try:
        result = explainer.explain(text_a, text_b, method)
    except InvalidInput as error:
        st.error(str(error))
        return
    for warning in result.warnings:
        st.warning(warning)
    show_score(result)
    show_explanation(result)
    st.divider()
    for column, (label, value) in zip(st.columns(3), {
            "Time for this pair": f"{result.milliseconds:.0f} ms",
            "Model parameters": f"{explainer.size['parameters_m']:.1f} M",
            "Model file": f"{explainer.size['file_mb']:.0f} MB"}.items()):
        column.metric(label, value)


def file_tab(explainer: SimilarityExplainer) -> None:
    """Score all sentence pairs of an uploaded CSV file."""
    st.write("Upload a CSV file with the columns `sentence1` and `sentence2` "
             f"(at most {MAX_ROWS} rows).")
    upload = st.file_uploader("CSV file", type="csv")
    if upload is None:
        return
    try:
        table = pd.read_csv(upload, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError):
        st.error("This file could not be read as CSV. Please check that it is a UTF-8 CSV file.")
        return
    if not {"sentence1", "sentence2"} <= set(table.columns):
        st.error("The columns `sentence1` and `sentence2` are missing. "
                 f"Found: {', '.join(map(str, table.columns))}.")
        return
    if table.empty or len(table) > MAX_ROWS:
        st.error(f"The file has {len(table)} rows; it must have between 1 and {MAX_ROWS}.")
        return
    results = explainer.score_many(list(zip(table["sentence1"], table["sentence2"])))
    table["score"] = [round(r, 2) if isinstance(r, float) else None for r in results]
    table["problem"] = [r if isinstance(r, str) else "" for r in results]
    invalid = int((table["problem"] != "").sum())
    if invalid:
        st.warning(f"{invalid} of {len(table)} rows could not be scored; see `problem`.")
    st.dataframe(table, hide_index=True)
    st.download_button("Download the scores", table.to_csv(index=False), "scores.csv", "text/csv")


def read_results(name: str) -> dict[str, Any] | None:
    """Load a results file, or None when it does not exist."""
    path = ROOT / "results" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def about_tab() -> None:
    """Show the measured quality of the model and its limits."""
    similarity = read_results("similarity.json")
    if similarity:
        st.subheader("Accuracy on the STS Benchmark test set")
        names = {"tfidf": "TF-IDF (baseline)", "untuned_siamese": "MiniLM, not fine-tuned",
                 "siamese": "Siamese MiniLM, fine-tuned", "alignment": "This model",
                 "cross_encoder": "Cross-encoder (black box)"}
        st.dataframe(pd.DataFrame(
            [{"Model": label,
              "Spearman": f'{similarity[key]["stsb_test"]["spearman"]["mean"]:.3f}',
              "Pearson": f'{similarity[key]["stsb_test"]["pearson"]["mean"]:.3f}',
              "RMSE": f'{similarity[key]["stsb_test"]["rmse"]["mean"]:.2f}'}
             for key, label in names.items() if key in similarity]), hide_index=True)
        st.caption("Averages over the training seeds; the demo runs one of these models.")
    st.subheader("Limits")
    st.markdown(
        "- The model was trained on short English news, captions and forum sentences.\n"
        "- It often gives high scores to sentences that share their words but differ in "
        "meaning, such as negations or swapped roles.\n"
        "- The colours show what influenced this model. They are not proof that two texts "
        "mean the same, and should not be the only basis for a decision such as a "
        "plagiarism accusation.")


def main() -> None:
    """Build the page."""
    st.set_page_config(page_title="Explainable sentence similarity", layout="wide")
    st.html("<style>.block-container {padding-top: 2.5rem}</style>")
    st.header("How similar are two sentences, and why?")
    try:
        explainer = load_explainer()
    except FileNotFoundError as error:
        st.error(f"The model could not be loaded: {error}")
        st.stop()
    compare, file, about = st.tabs(["Compare two sentences", "Score a file", "About the model"])
    with compare:
        compare_tab(explainer)
    with file:
        file_tab(explainer)
    with about:
        about_tab()


if __name__ == "__main__":
    main()
