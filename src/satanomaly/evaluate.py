"""Metrics of the benchmark paper, with uncertainty."""
import numpy as np
from sklearn import metrics


def score(y, probability, threshold):
    predicted = probability >= threshold
    return {
        "auc_pr": metrics.average_precision_score(y, probability),
        "auc_roc": metrics.roc_auc_score(y, probability),
        "accuracy": metrics.accuracy_score(y, predicted),
        "f1": metrics.f1_score(y, predicted),
        "precision": metrics.precision_score(y, predicted, zero_division=0),
        "recall": metrics.recall_score(y, predicted),
        "mcc": metrics.matthews_corrcoef(y, predicted),
    }


def bootstrap_interval(y, probability, threshold, samples=1000, seed=0):
    """95 % interval of each metric under resampling of the test segments."""
    rng = np.random.default_rng(seed)
    y, probability = np.asarray(y), np.asarray(probability)
    draws = []
    while len(draws) < samples:
        index = rng.integers(0, len(y), len(y))
        if 0 < y[index].sum() < len(index):
            draws.append(score(y[index], probability[index], threshold))
    return {key: tuple(np.quantile([d[key] for d in draws], [0.025, 0.975]))
            for key in draws[0]}
