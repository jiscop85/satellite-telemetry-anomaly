"""Candidate detectors and how one is chosen, using training data only."""
import numpy as np
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

from .features import ChannelNormalizer


def candidates(seed=0):
    trees = ExtraTreesClassifier(
        n_estimators=600, max_features=0.3, random_state=seed, n_jobs=-1)
    forest = RandomForestClassifier(
        n_estimators=600, max_features=0.2, random_state=seed, n_jobs=-1)
    boost = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
        l2_regularization=1.0, early_stopping=False, random_state=seed)

    def scaled(model):
        return make_pipeline(QuantileTransformer(
            n_quantiles=200, output_distribution="normal", random_state=seed), model)

    svm = scaled(SVC(C=8.0, gamma="scale", probability=True, random_state=seed))
    mlp = scaled(MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=1500, random_state=seed))
    return {
        "logistic regression": scaled(LogisticRegression(max_iter=5000)),
        "extra trees": trees,
        "random forest": forest,
        "gradient boosting": boost,
        "SVM (RBF)": svm,
        "neural network": mlp,
        "ensemble: trees + boosting + SVM": VotingClassifier(
            [("et", trees), ("hgb", boost), ("svm", svm)], voting="soft"),
        "ensemble: trees + boosting + network": VotingClassifier(
            [("et", trees), ("hgb", boost), ("mlp", mlp)], voting="soft"),
    }


def build(estimator):
    return make_pipeline(ChannelNormalizer(), estimator)


def out_of_fold(estimator, X, y, folds=5, repeats=3):
    """Cross-validated probabilities, averaged over several shuffles."""
    total = np.zeros(len(y))
    for repeat in range(repeats):
        split = StratifiedKFold(folds, shuffle=True, random_state=repeat)
        for train, test in split.split(X, y):
            model = build(estimator).fit(X.iloc[train], y[train])
            total[test] += model.predict_proba(X.iloc[test])[:, 1]
    return total / repeats


def best_threshold(y, probability):
    grid = np.linspace(0.1, 0.9, 81)
    scores = np.array([f1_score(y, probability >= t) for t in grid])
    # Middle of the best plateau is less fragile than its edge.
    best = grid[scores >= scores.max() - 1e-12]
    return float(best[len(best) // 2])


def select(X, y, names=None):
    """Cross-validate every candidate; return the table and the winner."""
    table = {}
    for name, estimator in candidates().items():
        if names and name not in names:
            continue
        probability = out_of_fold(estimator, X, y)
        threshold = best_threshold(y, probability)
        table[name] = {
            "cv_auc_pr": float(average_precision_score(y, probability)),
            "cv_f1": float(f1_score(y, probability >= threshold)),
            "threshold": threshold,
        }
    winner = max(table, key=lambda n: (table[n]["cv_auc_pr"], table[n]["cv_f1"]))
    return table, winner
