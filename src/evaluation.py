"""Similarity metrics, bootstrap confidence intervals and significance tests."""
from typing import Callable

import numpy as np
from scipy.stats import rankdata

Metric = Callable[[np.ndarray, np.ndarray], np.ndarray]


def pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation along the last axis (0 when one input is constant)."""
    x = x - x.mean(-1, keepdims=True)
    y = y - y.mean(-1, keepdims=True)
    norm = np.sqrt((x ** 2).sum(-1) * (y ** 2).sum(-1))
    return np.divide((x * y).sum(-1), norm, out=np.zeros_like(norm), where=norm > 0)


def spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman correlation along the last axis: Pearson correlation of the (tied) ranks."""
    return pearson(rankdata(x, axis=-1), rankdata(y, axis=-1))


def rmse(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Root mean squared error along the last axis."""
    return np.sqrt(((x - y) ** 2).mean(-1))


METRICS: dict[str, Metric] = {"spearman": spearman, "pearson": pearson, "rmse": rmse}


def score_metrics(predicted: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    """Return all similarity metrics of one set of predictions."""
    return {name: float(metric(predicted, gold)) for name, metric in METRICS.items()}


def bootstrap_metric(metric: Metric, predicted: np.ndarray, gold: np.ndarray, samples: int,
                     seed: int) -> np.ndarray:
    """Metric on resampled pairs; the same seed gives the same resamples, hence paired tests.

    ``predicted`` may have shape (seeds, pairs): the metric is then averaged over the seeds
    inside each resample.
    """
    rng = np.random.default_rng(seed)
    predicted = np.atleast_2d(predicted)
    values = []
    for start in range(0, samples, 500):
        index = rng.integers(0, len(gold), (min(500, samples - start), len(gold)))
        values.append(np.mean([metric(row[index], gold[index]) for row in predicted], axis=0))
    return np.concatenate(values)


def interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile confidence interval of bootstrap values."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_p_value(differences: np.ndarray) -> float:
    """Two-sided p-value for "the difference is zero" from paired bootstrap differences."""
    count = min((differences <= 0).sum(), (differences >= 0).sum())
    return float(min(1.0, 2 * (count + 1) / (len(differences) + 1)))


def holm(p_values: dict[str, float]) -> dict[str, float]:
    """Holm correction for several comparisons made in the same table."""
    adjusted, running = {}, 0.0
    for rank, (name, value) in enumerate(sorted(p_values.items(), key=lambda item: item[1])):
        running = max(running, min(1.0, value * (len(p_values) - rank)))
        adjusted[name] = running
    return adjusted
