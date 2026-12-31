import numpy as np
import pandas as pd

from satanomaly.evaluate import bootstrap_interval, score
from satanomaly.model import best_threshold, build, candidates


def test_pipeline_learns_a_simple_rule():
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.2).astype(int)
    table = pd.DataFrame({"x": rng.normal(0, 1, 200) + 5 * y,
                          "z": rng.normal(0, 1, 200),
                          "channel": rng.choice(["a", "b"], 200)})
    model = build(candidates()["gradient boosting"]).fit(table[:150], y[:150])
    probability = model.predict_proba(table[150:])[:, 1]
    assert score(y[150:], probability, 0.5)["f1"] > 0.9


def test_threshold_and_interval():
    y = np.array([0, 0, 0, 1, 1] * 10)
    probability = np.where(y == 1, 0.8, 0.2)
    assert 0.2 < best_threshold(y, probability) <= 0.8
    low, high = bootstrap_interval(y, probability, 0.5, samples=50)["f1"]
    assert low == high == 1.0
