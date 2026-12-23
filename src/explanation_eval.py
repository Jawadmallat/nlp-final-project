"""Evaluate explanations: are they faithful to the model, and do they agree with humans?

Usage:
    python -m src.explanation_eval faithfulness    # deletion tests on STS-B test pairs
    python -m src.explanation_eval highlights      # agreement with e-SNLI word highlights
    python -m src.explanation_eval alignments      # agreement with iSTS chunk alignments
"""
import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from spacy.lang.en.stop_words import STOP_WORDS

from models.advanced import AlignmentModel
from models.utils import ROOT, get_device, load_config
from src.evaluation import bootstrap_p_value, holm, interval
from src.explanations import (Explanation, explain_alignment, explain_attention, explain_lime,
                              explain_occlusion, explain_random, in_batches, remove_positions,
                              word_positions)
from src.preprocessing import is_word, load_pairs
from src.training import load_model

Pair = dict[str, Any]
Links = set[tuple[int, int]]
RESULTS = ROOT / "results"
MAIN_METHOD = "alignment"


def explain_all(model: AlignmentModel, pairs: list[Pair], config: dict[str, Any]
                ) -> tuple[dict[str, list[Explanation]], dict[str, float]]:
    """Run every method, and the alignment explanation at each level on its own.

    Returns:
        The explanations per method, and the time per pair in milliseconds.
    """
    methods: dict[str, Callable[[], list[Explanation]]] = {
        MAIN_METHOD: lambda: in_batches(explain_alignment, model, pairs),
        "alignment_word": lambda: in_batches(explain_alignment, model, pairs, channels=("word",)),
        "alignment_phrase": lambda: in_batches(explain_alignment, model, pairs,
                                               channels=("phrase",)),
        "alignment_sentence": lambda: in_batches(explain_alignment, model, pairs,
                                                 channels=("sentence",)),
        "occlusion": lambda: in_batches(explain_occlusion, model, pairs),
        "lime": lambda: in_batches(explain_lime, model, pairs, seed=config["seed"],
                                   samples=config["evaluation"]["lime_samples"]),
        "attention": lambda: in_batches(explain_attention, model, pairs),
        "random": lambda: explain_random(pairs, config["seed"]),
    }
    results, times = {}, {}
    for name, method in methods.items():
        started = time.perf_counter()
        results[name] = method()
        times[name] = 1000 * (time.perf_counter() - started) / len(pairs)
    return results, times


def deletion_scores(model: AlignmentModel, pairs: list[Pair], explanations: list[Explanation],
                    fractions: list[float]) -> dict[str, np.ndarray]:
    """Measure how the score reacts when the explained words are really removed.

    All values are per pair, in points of the 0-5 scale, averaged over ``fractions``:

    * gap: score without the most negative words minus score without the most positive words.
      Higher is better; a random explanation gives about 0.
    * comprehensiveness: absolute change when the most important words are removed (higher is
      better), after DeYoung et al. (2020).
    * sufficiency: absolute change when only those words are kept (lower is better).
    """
    changed = []
    for pair, sides in zip(pairs, explanations):
        places = word_positions(pair)
        values = np.array([sides[side][i] for side, i in places])
        rising = [places[i] for i in np.argsort(values, kind="stable")]
        important = [places[i] for i in np.argsort(-np.abs(values), kind="stable")]
        for fraction in fractions:
            count = max(1, round(fraction * len(places)))
            changed += [remove_positions(pair, rising[:count]),
                        remove_positions(pair, rising[-count:]),
                        remove_positions(pair, important[:count]),
                        remove_positions(pair, important[count:])]
    base = model.predict(pairs)[:, None]
    scores = model.predict(changed).reshape(len(pairs), len(fractions), 4)
    return {"gap": (scores[..., 0] - scores[..., 1]).mean(1),
            "comprehensiveness": np.abs(base - scores[..., 2]).mean(1),
            "sufficiency": np.abs(base - scores[..., 3]).mean(1)}


def paired_summary(values: dict[str, np.ndarray], reference: str, samples: int,
                   seed: int) -> dict[str, dict[str, Any]]:
    """Mean, 95% interval and Holm-corrected paired test against a reference method."""
    size = len(values[reference])
    index = np.random.default_rng(seed).integers(0, size, (samples, size))
    means = {name: row[index].mean(1) for name, row in values.items()}
    p_values = holm({name: bootstrap_p_value(row - means[reference])
                     for name, row in means.items() if name != reference})
    return {name: {"mean": float(values[name].mean()), "ci95": interval(row),
                   **({"p_holm": p_values[name]} if name != reference else {})}
            for name, row in means.items()}


def main_models(config: dict[str, Any]) -> list[AlignmentModel]:
    """Load the trained main model of every seed."""
    return [load_model(ROOT / "checkpoints" / f"alignment_seed{seed}", get_device())
            for seed in config["seeds"]]


def faithfulness(config: dict[str, Any]) -> dict[str, Any]:
    """Deletion tests on random STS-B test pairs, averaged over the training seeds."""
    settings = config["evaluation"]
    candidates = [p for p in load_pairs("stsb_test")
                  if sum(map(is_word, p["words_a"])) >= 3 and sum(map(is_word, p["words_b"])) >= 3]
    pairs = random.Random(config["seed"]).sample(candidates, settings["faithfulness_pairs"])
    collected: dict[str, dict[str, list[np.ndarray]]] = {}
    times: dict[str, list[float]] = {}
    for model in main_models(config):
        explanations, elapsed = explain_all(model, pairs, config)
        for name, explanation in explanations.items():
            scores = deletion_scores(model, pairs, explanation, settings["deletion_fractions"])
            for metric, values in scores.items():
                collected.setdefault(metric, {}).setdefault(name, []).append(values)
            times.setdefault(name, []).append(elapsed[name])
    result: dict[str, Any] = {"pairs": len(pairs), "seeds": config["seeds"],
                              "lime_samples": settings["lime_samples"],
                              "milliseconds_per_pair": {n: float(np.median(t))
                                                        for n, t in times.items()}}
    for metric, by_method in collected.items():
        averaged = {name: np.mean(rows, axis=0) for name, rows in by_method.items()}
        result[metric] = paired_summary(averaged, MAIN_METHOD, settings["bootstrap_samples"],
                                        config["seed"])
    return result


def highlight_auc(pair: Pair, explanation: Explanation) -> float | None:
    """ROC AUC of an explanation against the words highlighted by most annotators.

    In entailment pairs, highlighted words should support similarity (high values); in
    contradiction pairs they should be the differing words (low values). Returns None when all
    words, or none, are highlighted, because the AUC is then undefined.
    """
    places = word_positions(pair)
    votes = [np.sum(pair["highlights_a"], axis=0), np.sum(pair["highlights_b"], axis=0)]
    truth = [int(votes[side][i] >= 2) for side, i in places]
    if len(set(truth)) < 2:
        return None
    sign = 1 if pair["label"] == "entailment" else -1
    return float(roc_auc_score(truth, [sign * explanation[side][i] for side, i in places]))


def mark_content_words(pairs: list[Pair]) -> list[Explanation]:
    """Control without any model: 1 for every word that is not a stop word, else 0."""
    return [(np.array([float(w.lower() not in STOP_WORDS) for w in pair["words_a"]]),
             np.array([float(w.lower() not in STOP_WORDS) for w in pair["words_b"]]))
            for pair in pairs]


def highlights(config: dict[str, Any]) -> dict[str, Any]:
    """Agreement with e-SNLI highlights, overall and per label, averaged over the seeds."""
    pairs = load_pairs("esnli_test")
    collected: dict[str, list[list[float | None]]] = {}
    for model in main_models(config):
        for name, explanations in explain_all(model, pairs, config)[0].items():
            collected.setdefault(name, []).append(
                [highlight_auc(p, e) for p, e in zip(pairs, explanations)])
    collected["content_words"] = [[highlight_auc(p, e)
                                   for p, e in zip(pairs, mark_content_words(pairs))]]
    # These two have no sign, so they are scored as "higher = highlighted" for both labels.
    contradiction = np.array([p["label"] == "contradiction" for p in pairs])
    valid = np.array([value is not None for value in collected[MAIN_METHOD][0]])
    averaged = {name: np.mean(np.array(rows, dtype=float), axis=0)
                for name, rows in collected.items()}
    for name in ("attention", "content_words"):
        averaged[name] = np.where(contradiction, 1 - averaged[name], averaged[name])
    result: dict[str, Any] = {"pairs": int(valid.sum())}
    for label, mask in (("all", valid), ("entailment", valid & ~contradiction),
                        ("contradiction", valid & contradiction)):
        result[label] = paired_summary({n: v[mask] for n, v in averaged.items()}, MAIN_METHOD,
                                       config["evaluation"]["bootstrap_samples"], config["seed"])
    return result


def mutual_links(similarity: np.ndarray, groups_a: list[list[int]], groups_b: list[list[int]],
                 threshold: float) -> Links:
    """Link two units when each is the best match of the other and they are similar enough."""
    links: Links = set()
    if not groups_a or not groups_b:
        return links
    best_b, best_a = similarity.argmax(1), similarity.argmax(0)
    for row, column in enumerate(best_b):
        if best_a[column] == row and similarity[row, column] >= threshold:
            links |= {(i, j) for i in groups_a[row] for j in groups_b[column]}
    return links


def link_weights(links: Links) -> dict[tuple[int, int], float]:
    """Weight a link by 1 / max(number of links of its two words), as in iSTS (Melamed, 1998)."""
    left: dict[int, int] = {}
    right: dict[int, int] = {}
    for i, j in links:
        left[i] = left.get(i, 0) + 1
        right[j] = right.get(j, 0) + 1
    return {(i, j): 1 / max(left[i], right[j]) for i, j in links}


def alignment_counts(system: Links, gold: Links) -> np.ndarray:
    """Return [system overlap, system total, gold overlap, gold total] for one pair."""
    system_weights, gold_weights = link_weights(system), link_weights(gold)
    return np.array([sum(w for link, w in system_weights.items() if link in gold),
                     sum(system_weights.values()),
                     sum(w for link, w in gold_weights.items() if link in system),
                     sum(gold_weights.values())])


def precision_recall(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Precision and recall from summed counts (last axis)."""
    return (counts[..., 0] / np.maximum(counts[..., 1], 1e-9),
            counts[..., 2] / np.maximum(counts[..., 3], 1e-9))


def alignment_f1(counts: np.ndarray) -> np.ndarray:
    """F1 from summed counts (last axis); the same formula as the official "F1 Ali"."""
    precision, recall = precision_recall(counts)
    return 2 * precision * recall / np.maximum(precision + recall, 1e-9)


def gold_links(pair: Pair) -> Links:
    """Expand the human chunk alignments to word links, without punctuation."""
    return {(i, j) for item in pair["alignments"] for i in item["a"] for j in item["b"]
            if is_word(pair["words_a"][i]) and is_word(pair["words_b"][j])}


def unit_similarities(model: AlignmentModel, pairs: list[Pair]) -> list[dict[str, Any]]:
    """Collect similarity matrices and word groups at every level for each pair."""
    with_gold = [{**p, "phrases_a": [[i for i in g if is_word(p["words_a"][i])]
                                     for g in p["gold_phrases_a"]],
                  "phrases_b": [[i for i in g if is_word(p["words_b"][i])]
                                for g in p["gold_phrases_b"]]} for p in pairs]
    with_gold = [{**p, "phrases_a": [g for g in p["phrases_a"] if g],
                  "phrases_b": [g for g in p["phrases_b"] if g]} for p in with_gold]
    result = []
    for start in range(0, len(pairs), 64):
        own, gold = pairs[start:start + 64], with_gold[start:start + 64]
        parts, gold_parts = model.analyze(own), model.analyze(gold)
        words = parts["word"].similarity.detach().cpu().numpy()
        phrases = parts["phrase"].similarity.detach().cpu().numpy()
        gold_phrases = gold_parts["phrase"].similarity.detach().cpu().numpy()
        for row, (pair, pair_gold) in enumerate(zip(own, gold)):
            left = [[i] for i, w in enumerate(pair["words_a"]) if is_word(w)]
            right = [[i] for i, w in enumerate(pair["words_b"]) if is_word(w)]
            grid = np.ix_([g[0] for g in left], [g[0] for g in right])
            entry = {"word": (words[row][grid], left, right)}
            for name, source, matrix in (("phrase", pair, phrases),
                                         ("phrase_gold_chunks", pair_gold, gold_phrases)):
                a, b = source["phrases_a"], source["phrases_b"]
                entry[name] = (matrix[row][:len(a), :len(b)], a, b)
            result.append(entry)
    return result


def chunk_score_correlation(pairs: list[Pair], units: list[dict[str, Any]]) -> float:
    """Spearman between human chunk scores and the model's similarity of the same chunks."""
    human, system = [], []
    for pair, entry in zip(pairs, units):
        matrix, groups_a, groups_b = entry["phrase_gold_chunks"]
        for item in pair["alignments"]:
            a = [i for i in item["a"] if is_word(pair["words_a"][i])]
            b = [i for i in item["b"] if is_word(pair["words_b"][i])]
            if a in groups_a and b in groups_b and item["score"] is not None:
                human.append(item["score"])
                system.append(matrix[groups_a.index(a), groups_b.index(b)])
    return float(spearmanr(human, system)[0])


def alignments(config: dict[str, Any]) -> dict[str, Any]:
    """Compare the model's alignments at each level with the human alignments of iSTS.

    The similarity threshold of each level is chosen on the filtered iSTS train pairs.
    """
    train_pairs, test_pairs = load_pairs("ists_train"), load_pairs("ists_test")
    train_gold, test_gold = map(lambda ps: [gold_links(p) for p in ps], (train_pairs, test_pairs))
    grid = np.arange(0.0, 0.95, 0.05)
    counts: dict[str, list[np.ndarray]] = {}
    details: dict[str, Any] = {"thresholds": {}, "chunk_score_spearman": {}}

    def exact(pair: Pair) -> Links:
        """Baseline: link equal words."""
        return {(i, j) for i, a in enumerate(pair["words_a"]) for j, b in
                enumerate(pair["words_b"]) if is_word(a) and a.lower() == b.lower()}

    def everything(pair: Pair) -> Links:
        """Sentence level: the whole sentences are one unit, so every word links to every word."""
        return {(i, j) for i, a in enumerate(pair["words_a"]) for j, b in
                enumerate(pair["words_b"]) if is_word(a) and is_word(b)}

    for name, rule in (("exact_match", exact), ("sentence", everything)):
        counts[name] = [np.array([alignment_counts(rule(p), g)
                                  for p, g in zip(test_pairs, test_gold)])]
    untuned = AlignmentModel(config["model"]["encoder"]).to(get_device()).eval()
    for prefix, models in (("", main_models(config)), ("untuned_", [untuned])):
        correlations = []
        for model in models:
            train_units = unit_similarities(model, train_pairs)
            test_units = unit_similarities(model, test_pairs)
            correlations.append(chunk_score_correlation(test_pairs, test_units))
            for level in ("word", "phrase", "phrase_gold_chunks"):
                scores = [float(alignment_f1(sum(
                    alignment_counts(mutual_links(*unit[level], threshold), gold)
                    for unit, gold in zip(train_units, train_gold)))) for threshold in grid]
                threshold = float(grid[int(np.argmax(scores))])
                details["thresholds"].setdefault(prefix + level, []).append(round(threshold, 2))
                counts.setdefault(prefix + level, []).append(np.array(
                    [alignment_counts(mutual_links(*unit[level], threshold), gold)
                     for unit, gold in zip(test_units, test_gold)]))
        encoder = "untuned" if prefix else "tuned"
        details["chunk_score_spearman"][encoder] = float(np.mean(correlations))
    samples, size = config["evaluation"]["bootstrap_samples"], len(test_pairs)
    index = np.random.default_rng(config["seed"]).integers(0, size, (samples, size))
    sources = np.array([p["source"] for p in test_pairs])
    resampled = {name: np.mean([alignment_f1(np.stack([run[index[i:i + 500]].sum(1)
                                                       for i in range(0, samples, 500)])
                                             .reshape(samples, 4)) for run in runs], axis=0)
                 for name, runs in counts.items()}
    p_values = holm({n: bootstrap_p_value(v - resampled["word"])
                     for n, v in resampled.items() if n != "word"})
    details["f1"] = {
        name: {"mean": float(np.mean([alignment_f1(run.sum(0)) for run in runs])),
               "ci95": interval(resampled[name]),
               "precision": float(np.mean([precision_recall(r.sum(0))[0] for r in runs])),
               "recall": float(np.mean([precision_recall(r.sum(0))[1] for r in runs])),
               **({"p_holm_vs_word": p_values[name]} if name in p_values else {}),
               "by_source": {s: float(np.mean([alignment_f1(run[sources == s].sum(0))
                                               for run in runs])) for s in np.unique(sources)}}
        for name, runs in counts.items()}
    gaps = {level: resampled[level] - resampled[f"untuned_{level}"]
            for level in ("word", "phrase", "phrase_gold_chunks")}
    corrected = holm({level: bootstrap_p_value(gap) for level, gap in gaps.items()})
    details["tuned_minus_untuned"] = {
        level: {"difference": (details["f1"][level]["mean"]
                               - details["f1"][f"untuned_{level}"]["mean"]),
                "ci95": interval(gap), "p_holm": corrected[level]}
        for level, gap in gaps.items()}
    details["pairs"] = size
    return details


def main() -> None:
    """Run one part of the explanation evaluation and save its results."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stages = {"faithfulness": faithfulness, "highlights": highlights, "alignments": alignments}
    parser.add_argument("stage", choices=stages)
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    result = stages[args.stage](load_config(args.config))
    path: Path = RESULTS / f"explanation_{args.stage}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
