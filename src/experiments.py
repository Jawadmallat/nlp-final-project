"""Run the similarity experiments. Every finished run is saved, so a stage can be resumed.

Usage:
    python -m src.experiments baselines     # untrained baselines on dev
    python -m src.experiments tune          # hyperparameter search on dev only
    python -m src.experiments run           # all variants and seeds, including the test sets
    python -m src.experiments summarize     # confidence intervals and significance tests
"""
import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from models.baseline import Calibrated, CrossEncoderReference, SiameseModel, TfidfBaseline
from models.utils import ROOT, get_device, load_config, model_size, set_seed
from src.evaluation import (METRICS, bootstrap_metric, bootstrap_p_value, holm, interval,
                            score_metrics)
from src.preprocessing import load_pairs
from src.training import build_model, save_model, train

RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
DATASETS = ("stsb_dev", "stsb_test", "sick_test", "paws_test")
MAIN = "alignment"
UNTRAINED = ("tfidf", "untuned_siamese", "cross_encoder")
# name -> (kind of model, changed model options)
VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    MAIN: ("alignment", {}),
    "siamese": ("siamese", {}),
    "no_word": ("alignment", {"channels": ["phrase", "sentence"]}),
    "no_phrase": ("alignment", {"channels": ["word", "sentence"]}),
    "no_sentence": ("alignment", {"channels": ["word", "phrase"]}),
    "word_only": ("alignment", {"channels": ["word"]}),
    "phrase_only": ("alignment", {"channels": ["phrase"]}),
    "uniform_weights": ("alignment", {"learned_weights": False}),
    "plain_encoder": ("alignment", {"encoder": "plain_encoder"}),
    "large_encoder": ("alignment", {"encoder": "large_encoder"}),
}


def write_json(path: Path, content: Any) -> None:
    """Save results as readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    """Load a JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def gold_scores(pairs: list[dict[str, Any]]) -> np.ndarray:
    """Human scores of a dataset as an array."""
    return np.array([p["score"] for p in pairs])


def untrained_models(config: dict[str, Any]) -> dict[str, Any]:
    """Build the baselines that are not fine-tuned here."""
    train_pairs = load_pairs("stsb_train")
    siamese = SiameseModel(config["model"]["encoder"]).to(get_device())
    return {"tfidf": Calibrated(TfidfBaseline().fit(train_pairs), train_pairs),
            "untuned_siamese": Calibrated(siamese, train_pairs),
            "cross_encoder": CrossEncoderReference(config["model"]["cross_encoder"],
                                                   get_device())}


def baselines(config: dict[str, Any]) -> None:
    """Save the dev scores of the untrained baselines."""
    dev = load_pairs("stsb_dev")
    scores = {name: score_metrics(model.predict(dev), gold_scores(dev))
              for name, model in untrained_models(config).items()}
    write_json(RESULTS / "dev_baselines.json", scores)
    print(json.dumps(scores, indent=2))


def tune(config: dict[str, Any], only: list[str]) -> None:
    """Search the learning rate (both models) and the temperature (alignment model) on dev."""
    train_pairs, dev = load_pairs("stsb_train"), load_pairs("stsb_dev")
    space = config["tuning"]
    trials = [("siamese", rate, None) for rate in space["learning_rate"]]
    trials += [("alignment", *point) for point in
               itertools.product(space["learning_rate"], space["temperature"])]
    for kind, rate, temperature in trials:
        path = RESULTS / "tuning" / f"{kind}_lr{rate:g}_t{temperature}.json"
        if path.exists() or (only and kind not in only):
            continue
        set_seed(config["seed"])
        options = {} if temperature is None else {"temperature": temperature}
        model = build_model(config, kind, **options)
        settings = {**config["training"], "learning_rate": rate}
        history = train(model, train_pairs, dev, settings, config["seed"])
        best = max(history, key=lambda record: record["spearman"])
        write_json(path, {"model": kind, "learning_rate": rate, "temperature": temperature,
                          "best": best, "history": history})
        print(path.stem, round(best["spearman"], 4), "epoch", best["epoch"], flush=True)


def tuned_config(config: dict[str, Any], kind: str) -> dict[str, Any]:
    """Return the configuration with the hyperparameters that were best on dev."""
    trials = [read_json(p) for p in sorted((RESULTS / "tuning").glob(f"{kind}_*.json"))]
    if not trials:
        raise FileNotFoundError("run `python -m src.experiments tune` first")
    best = max(trials, key=lambda trial: trial["best"]["spearman"])
    model = dict(config["model"])
    if best["temperature"] is not None:
        model["temperature"] = best["temperature"]
    return {**config, "model": model,
            "training": {**config["training"], "learning_rate": best["learning_rate"]}}


def save_run(name: str, model: Any, details: dict[str, Any]) -> None:
    """Predict every dataset with a finished model and save scores and details."""
    scores = {data: model.predict(load_pairs(data)).astype(np.float32) for data in DATASETS}
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / f"{name}.npz", **scores)
    write_json(RUNS / f"{name}.json", details)    # written last: marks the run as complete
    print("finished", name, flush=True)


def run(config: dict[str, Any], only: list[str]) -> None:
    """Train every variant with every seed and store its predictions on all datasets."""
    def wanted(name: str, run_name: str) -> bool:
        """Return True if this run was requested and is not finished yet."""
        return (not only or name in only) and not (RUNS / f"{run_name}.json").exists()

    if any(wanted(name, name) for name in UNTRAINED):
        for name, model in untrained_models(config).items():
            save_run(name, model, {"variant": name})
    train_pairs, dev = load_pairs("stsb_train"), load_pairs("stsb_dev")
    for name, (kind, overrides) in VARIANTS.items():
        tuned = tuned_config(config, kind)
        # Encoders are written in the configuration under the name used above.
        options = {key: config["model"][value] if key == "encoder" else value
                   for key, value in overrides.items()}
        for seed in config["seeds"]:
            run_name = f"{name}_seed{seed}"
            if not wanted(name, run_name):
                continue
            set_seed(seed)
            model = build_model(tuned, kind, **options)
            history = train(model, train_pairs, dev, tuned["training"], seed)
            details = {"variant": name, "seed": seed, "history": history, **model_size(model)}
            if kind == "alignment":
                details["gains"] = dict(zip(model.channels, model.gains.tolist()))
                details["bias"] = model.bias.item()
            if name == MAIN:
                save_model(model, ROOT / "checkpoints" / run_name)
            save_run(run_name, model, details)


def load_predictions(name: str, dataset: str) -> np.ndarray:
    """Load the predictions of all seeds of a variant, shape (seeds, pairs)."""
    files = sorted(RUNS.glob(f"{name}_seed*.npz")) or [RUNS / f"{name}.npz"]
    return np.stack([np.load(path)[dataset] for path in files]).astype(np.float64)


def resample(name: str, metric: str, samples: int, seed: int) -> np.ndarray:
    """Bootstrap one metric of one model on the STS-B test pairs."""
    return bootstrap_metric(METRICS[metric], load_predictions(name, "stsb_test"),
                            gold_scores(load_pairs("stsb_test")), samples, seed)


def summarize(config: dict[str, Any]) -> None:
    """Compute metrics, bootstrap intervals and paired tests against the main model."""
    samples, seed = config["evaluation"]["bootstrap_samples"], config["seed"]
    names = [n for n in (*UNTRAINED, *VARIANTS) if list(RUNS.glob(f"{n}*.npz"))]
    test = load_pairs("stsb_test")
    clean = np.array([not p["overlap"] for p in test])
    genres = np.array([p["genre"] for p in test])
    gold = {"stsb_dev": gold_scores(load_pairs("stsb_dev")), "stsb_test": gold_scores(test),
            "sick_test": gold_scores(load_pairs("sick_test"))}
    paraphrase = np.array([p["label"] for p in load_pairs("paws_test")])
    summary: dict[str, Any] = {}
    keys = [(name, metric) for name in names for metric in ("spearman", "pearson")]
    with ProcessPoolExecutor(max_workers=6) as pool:    # the models are independent
        resampled = dict(zip(keys, pool.map(resample, *zip(*keys), repeat(samples),
                                            repeat(seed))))
    for name in names:
        entry: dict[str, Any] = {}
        for data, target in gold.items():
            predicted = load_predictions(name, data)
            per_seed = [score_metrics(row, target) for row in predicted]
            entry[data] = {metric: {"mean": float(np.mean([s[metric] for s in per_seed])),
                                    "std": float(np.std([s[metric] for s in per_seed]))}
                           for metric in METRICS}
        predicted = load_predictions(name, "stsb_test")
        for metric in ("spearman", "pearson"):
            entry["stsb_test"][metric]["ci95"] = interval(resampled[name, metric])
        entry["stsb_test_without_overlap"] = float(np.mean(
            [METRICS["spearman"](row[clean], gold["stsb_test"][clean]) for row in predicted]))
        entry["stsb_test_by_genre"] = {
            genre: float(np.mean([METRICS["spearman"](row[genres == genre],
                                                      gold["stsb_test"][genres == genre])
                                  for row in predicted])) for genre in np.unique(genres)}
        entry["paws_auc"] = float(np.mean([roc_auc_score(paraphrase, row)
                                           for row in load_predictions(name, "paws_test")]))
        summary[name] = entry
    others = [name for name in names if name != MAIN]
    for metric in ("spearman", "pearson"):
        gaps = {name: resampled[name, metric] - resampled[MAIN, metric] for name in others}
        corrected = holm({name: bootstrap_p_value(gap) for name, gap in gaps.items()})
        for name, gap in gaps.items():
            summary[name][f"{metric}_vs_{MAIN}"] = {
                "difference": (summary[name]["stsb_test"][metric]["mean"]
                               - summary[MAIN]["stsb_test"][metric]["mean"]),
                "ci95": interval(gap), "p_holm": corrected[name]}
    write_json(RESULTS / "similarity.json", summary)
    trials = [read_json(path) for path in sorted((RESULTS / "tuning").glob("*.json"))]
    write_json(RESULTS / "tuning_summary.json", [
        {"model": t["model"], "learning_rate": t["learning_rate"], "temperature": t["temperature"],
         "best_epoch": t["best"]["epoch"], "dev_spearman": t["best"]["spearman"]}
        for t in trials])
    for name, entry in summary.items():
        versus = entry.get(f"spearman_vs_{MAIN}", {})
        print(f"{name:16s} rho={entry['stsb_test']['spearman']['mean']:.4f} "
              f"r={entry['stsb_test']['pearson']['mean']:.4f} "
              f"rmse={entry['stsb_test']['rmse']['mean']:.3f} "
              f"sick={entry['sick_test']['spearman']['mean']:.4f} paws={entry['paws_auc']:.3f} "
              f"diff={versus.get('difference', 0):+.4f} p={versus.get('p_holm', 1):.4f}")


def main() -> None:
    """Run one experiment stage from the command line."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["baselines", "tune", "run", "summarize"])
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--only", nargs="*", default=[], help="restrict to these variants")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage in ("tune", "run"):
        {"tune": tune, "run": run}[args.stage](config, args.only)
    else:
        {"baselines": baselines, "summarize": summarize}[args.stage](config)


if __name__ == "__main__":
    main()
