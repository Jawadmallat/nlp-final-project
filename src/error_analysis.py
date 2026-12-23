"""Sort the largest errors of the main model into categories with explicit rules.

The rules were written while reading errors on the dev split and are applied unchanged to test.

Usage: python -m src.error_analysis [--split stsb_test]
"""
import argparse
import json
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from spacy.tokens import Doc

from models.utils import ROOT, load_config
from src.experiments import MAIN, load_predictions
from src.explanations import explain_alignment, in_batches
from src.preprocessing import has_negation, is_word, load_pairs, load_parser, make_phrases
from src.training import load_model

Pair = dict[str, Any]
LARGEST = 150
NUMBER_WORDS = {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "dozen", "dozens", "hundred", "hundreds", "thousand",
                "thousands", "million", "billion"}
DATE_WORDS = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
              "january", "february", "march", "april", "june", "july", "august", "september",
              "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
              "sep", "sept", "oct", "nov", "dec"}
CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}
CATEGORIES = {
    "negation": "Overestimated: only one sentence is negated",
    "number_or_date": "Overestimated: numbers or dates differ",
    "reordered": "Overestimated: same content words, different arrangement",
    "extra_detail": "Overestimated: one sentence adds information",
    "different_action": "Overestimated: similar sentences, different action",
    "different_entity": "Overestimated: similar sentences, different person, object or name",
    "different_attribute": "Overestimated: similar sentences, different attribute",
    "same_topic": "Overestimated: same topic, different statement",
    "hidden_paraphrase": "Underestimated: same meaning in different words",
    "partial_match": "Underestimated: shared words, but the model saw too many differences",
}


def numbers(words: list[str]) -> set[str]:
    """Return the numbers, number words and date words of a sentence."""
    return {w.lower() for w in words if any(c.isdigit() for c in w)
            or w.lower() in NUMBER_WORDS | DATE_WORDS}


def word_overlap(pair: Pair) -> float:
    """Jaccard overlap of the lower-cased words of both sentences."""
    a, b = ({w.lower() for w in pair[key] if is_word(w)} for key in ("words_a", "words_b"))
    return len(a & b) / len(a | b)


def content_words(words: list[str]) -> dict[str, str]:
    """Map each content word (stemmed by a simple plural/verb-ending rule) to its word class."""
    parser = load_parser()
    result = {}
    for token in parser(Doc(parser.vocab, words=words)):
        if token.pos_ in CONTENT:
            stem = token.lower_
            for ending in ("ing", "ed", "es", "s"):
                if stem.endswith(ending) and len(stem) - len(ending) >= 3:
                    stem = stem[:-len(ending)]
                    break
            result[stem] = token.pos_
    return result


def categorize(pair: Pair, error: float) -> str:
    """Return the first category whose rule fits; ``error`` is predicted minus human score."""
    if error < 0:
        return "hidden_paraphrase" if word_overlap(pair) < 0.25 else "partial_match"
    if has_negation(pair["words_a"]) != has_negation(pair["words_b"]):
        return "negation"
    if numbers(pair["words_a"]) != numbers(pair["words_b"]):
        return "number_or_date"
    left, right = content_words(pair["words_a"]), content_words(pair["words_b"])
    only_left, only_right = left.keys() - right.keys(), right.keys() - left.keys()
    if not only_left and not only_right:
        return "reordered"
    if not only_left or not only_right:
        return "extra_detail"
    if word_overlap(pair) < 0.25:
        return "same_topic"
    classes = [{left[w] for w in only_left}, {right[w] for w in only_right}]
    for name, wanted in (("different_action", {"VERB"}),
                         ("different_entity", {"NOUN", "PROPN"}),
                         ("different_attribute", {"ADJ", "ADV"})):
        if all(found & wanted for found in classes):
            return name
    return "different_entity" if any({"NOUN", "PROPN"} & found for found in classes) \
        else "different_attribute"


def analyze(split: str, config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Categorize the largest errors of a split and compare them with all pairs."""
    pairs = load_pairs(split)
    gold = np.array([p["score"] for p in pairs])
    predictions = load_predictions(MAIN, split)
    predicted = predictions.mean(0)
    error = predicted - gold
    order = np.argsort(-np.abs(error))[:LARGEST]
    table = pd.DataFrame([
        {"id": pairs[i]["id"], "genre": pairs[i]["genre"], "human": gold[i],
         "predicted": round(float(predicted[i]), 2), "error": round(float(error[i]), 2),
         "word_overlap": round(word_overlap(pairs[i]), 2),
         "category": categorize(pairs[i], error[i])} for i in order])
    everything = Counter(categorize(p, e) for p, e in zip(pairs, error))
    groups = table.groupby("category")
    overlap = np.array([word_overlap(p) for p in pairs])
    genres = np.array([p["genre"] for p in pairs])
    bins = np.digitize(gold, [1, 2, 3, 4])
    summary = {
        "split": split, "pairs": len(pairs), "analyzed_errors": len(table),
        "smallest_analyzed_error": float(np.abs(error[order]).min()),
        "errors_of_at_least_one_point": int((np.abs(error) >= 1).sum()),
        "overestimated": int((table["error"] > 0).sum()),
        "underestimated": int((table["error"] < 0).sum()),
        "categories": {name: {"description": text, "count": int((table["category"] == name).sum()),
                              "share_of_errors": float((table["category"] == name).mean()),
                              "mean_error": (float(groups["error"].mean()[name])
                                             if name in groups.groups else None),
                              "pairs_in_split": everything[name],
                              "error_rate": (float((table["category"] == name).sum())
                                             / max(1, everything[name]))}
                       for name, text in CATEGORIES.items()},
        "by_genre": {g: {"errors": int((table["genre"] == g).sum()),
                         "pairs": int((genres == g).sum()),
                         "mean_error": float(error[genres == g].mean())}
                     for g in np.unique(genres)},
        "mean_error_by_human_score": {f"{b}-{b + 1}": float(error[bins == b].mean())
                                      for b in range(5)},
        "correlation_of_error_with_word_overlap": float(np.corrcoef(error, overlap)[0, 1]),
        "mean_seed_disagreement": float(predictions.std(0).mean()),
    }
    return table, summary


def example_scores(table: pd.DataFrame, pairs: list[Pair]) -> dict[str, dict[str, float]]:
    """Look up the errors shown in the report; each is identified by a word of the pair."""
    first_words = {"never": "you should do it", "lower": "kl shares higher",
                   "rejects": "saudi arabia gets", "ghana": "world cup live",
                   "sauce": "you don't need any visa", "experiment": "you may have to experiment",
                   "taste": "it's also a matter of taste"}
    texts = {p["id"]: " ".join(p["words_a"]).lower() for p in pairs}
    everything = {p["id"]: {w.lower() for k in ("words_a", "words_b") for w in p[k]}
                  for p in pairs}
    result = {}
    for word, start in first_words.items():
        found = [row for row in table.itertuples()
                 if texts[row.id].startswith(start) and word in everything[row.id]]
        if len(found) == 1:
            result[word] = {"id": found[0].id, "human": found[0].human,
                            "predicted": found[0].predicted}
    return result


def negation_study(config: dict[str, Any]) -> dict[str, Any]:
    """Check how the main model treats negation, and whether its explanation shows it.

    * probe: every dev caption containing "is" is compared with itself and with a copy in which
      "is" becomes "is not", so negation is the only difference;
    * test pairs in which only one sentence is negated: how often the negation word gets a
      negative effect, and how often it is the word that lowers the score most.
    """
    sentences = [p["words_a"] for p in load_pairs("stsb_dev")
                 if p["genre"] == "main-captions" and p["words_a"].count("is") == 1
                 and not has_negation(p["words_a"])]
    negated = [words[:words.index("is") + 1] + ["not"] + words[words.index("is") + 1:]
               for words in sentences]
    phrases, negated_phrases = make_phrases(sentences), make_phrases(negated)
    same = [{"words_a": a, "words_b": a, "phrases_a": p, "phrases_b": p}
            for a, p in zip(sentences, phrases)]
    probe = [{"words_a": a, "words_b": b, "phrases_a": p, "phrases_b": q}
             for a, b, p, q in zip(sentences, negated, phrases, negated_phrases)]
    pairs = [p for p in load_pairs("stsb_test")
             if has_negation(p["words_a"]) != has_negation(p["words_b"])]
    scores_same, scores_probe, negative, lowest = [], [], [], []
    for seed in config["seeds"]:
        model = load_model(ROOT / "checkpoints" / f"alignment_seed{seed}")
        scores_same.append(model.predict(same).mean())
        scores_probe.append(model.predict(probe).mean())
        for pair, sides in zip(pairs, in_batches(explain_alignment, model, pairs)):
            side = 0 if has_negation(pair["words_a"]) else 1
            words = pair["words_a" if side == 0 else "words_b"]
            effect = min(sides[side][i] for i, w in enumerate(words) if has_negation([w]))
            negative.append(effect < 0)
            lowest.append(effect <= min(values.min() for values in sides))
    return {"probe_sentences": len(sentences), "probe_score_identical": float(np.mean(scores_same)),
            "probe_score_negated": float(np.mean(scores_probe)), "test_pairs": len(pairs),
            "negation_word_lowers_score": float(np.mean(negative)),
            "negation_word_is_lowest": float(np.mean(lowest))}


def main() -> None:
    """Write the categorized errors (without the texts) and the summary to results/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="stsb_test", choices=["stsb_dev", "stsb_test"])
    args = parser.parse_args()
    config = load_config()
    table, summary = analyze(args.split, config)
    summary["negation"] = negation_study(config)
    summary["examples"] = example_scores(table, load_pairs(args.split))
    suffix = "" if args.split == "stsb_test" else "_dev"
    table.to_csv(ROOT / "results" / f"errors{suffix}.csv", index=False)
    with open(ROOT / "results" / f"error_summary{suffix}.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
