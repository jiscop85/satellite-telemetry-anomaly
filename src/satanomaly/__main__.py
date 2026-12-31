"""`python -m satanomaly` reproduces every number and figure in the README."""
import argparse

import numpy as np
import pandas as pd

from . import report
from .data import download, load_segments, official_features
from .evaluate import bootstrap_interval, score
from .features import extract
from .model import best_threshold, build, candidates, out_of_fold, select


def run(data_dir):
    folder = download(data_dir)
    samples, meta = load_segments(folder / "segments.csv")
    features = extract(samples)
    features["channel"] = meta["channel"]
    train = (meta["train"] == 1).to_numpy()
    y = meta["anomaly"].to_numpy()

    print("Cross-validating candidates on the training segments...")
    cv, winner = select(features[train], y[train])
    threshold = cv[winner]["threshold"]

    def fit_predict(table, seed=0):
        model = build(candidates(seed)[winner]).fit(table[train], y[train])
        return model.predict_proba(table[~train])[:, 1]

    probability = fit_predict(features)
    official = official_features(folder / "dataset.csv")
    official["channel"] = meta["channel"]
    official_cv = out_of_fold(candidates()[winner], official[train], y[train])
    official_probability = fit_predict(official)

    seeds = [score(y[~train], fit_predict(features, s), threshold) for s in range(5)]
    predictions = pd.DataFrame(
        {"channel": meta["channel"][~train], "anomaly": y[~train],
         "probability": probability, "probability_official": official_probability},
        index=meta.index[~train])
    flagged = predictions["probability"] >= threshold
    channels = predictions.assign(
        found=flagged & (predictions.anomaly == 1),
        false=flagged & (predictions.anomaly == 0),
    ).groupby("channel").agg(
        segments=("anomaly", "size"), anomalies=("anomaly", "sum"),
        found=("found", "sum"), false_alarms=("false", "sum"))
    # Monitoring means judging the future: train on the earliest 70 % of
    # segments, test on the rest (not the benchmark's random split).
    order = samples.groupby("segment")["timestamp"].min().sort_values().index
    position = pd.Series(np.arange(len(order)), index=order).reindex(features.index)
    past = (position < int(0.7 * len(order))).to_numpy()
    past_cv = out_of_fold(candidates()[winner], features[past], y[past])
    past_model = build(candidates()[winner]).fit(features[past], y[past])
    future = score(y[~past], past_model.predict_proba(features[~past])[:, 1],
                   best_threshold(y[past], past_cv))
    future.update(segments=int((~past).sum()), anomalies=int(y[~past].sum()))

    result = {
        "future": future, "cv": cv, "winner": winner, "threshold": threshold,
        "test": score(y[~train], probability, threshold),
        "test_official": score(y[~train], official_probability,
                               best_threshold(y[train], official_cv)),
        "interval": bootstrap_interval(y[~train], probability, threshold),
        "seed_f1": (min(s["f1"] for s in seeds), max(s["f1"] for s in seeds)),
        "seed_auc_pr": (min(s["auc_pr"] for s in seeds),
                        max(s["auc_pr"] for s in seeds)),
        "predictions": predictions, "channels": channels,
    }
    return result, samples


def score_file(data_dir, path, threshold=0.5):
    """Train on the benchmark's training segments and score another file."""
    folder = download(data_dir)
    samples, meta = load_segments(folder / "segments.csv")
    features = extract(samples)
    features["channel"] = meta["channel"]
    train = meta["train"] == 1
    model = build(candidates()["ensemble: trees + boosting + network"]).fit(
        features[train], meta["anomaly"][train].to_numpy())
    new = pd.read_csv(path, parse_dates=["timestamp"])
    table = extract(new)
    table["channel"] = new.groupby("segment")["channel"].first()
    probability = model.predict_proba(table)[:, 1]
    return pd.DataFrame({"channel": table["channel"], "probability": probability.round(4),
                         "anomaly": probability >= threshold}, index=table.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--score", metavar="CSV",
        help="score new segments (columns: segment, channel, timestamp, value, sampling)")
    parser.add_argument("--data", default="data", help="dataset folder")
    parser.add_argument("--out", default="results", help="tables and figures")
    args = parser.parse_args()
    if args.score:
        print(score_file(args.data, args.score).to_csv())
        return
    np.random.seed(0)
    result, samples = run(args.data)
    report.write(result, samples, args.out)
    print(report.markdown(result))


if __name__ == "__main__":
    main()
