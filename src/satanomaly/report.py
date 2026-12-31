"""Figures and the result table."""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

# Test-set values from the benchmark paper (arXiv 2407.04730v1), for context.
PAPER = {
    "FCNN (paper, best)": dict(auc_pr=0.979, auc_roc=0.989, accuracy=0.977,
                               f1=0.946, precision=0.963, recall=0.929, mcc=0.932),
    "XGBOD (paper, second)": dict(auc_pr=0.975, auc_roc=0.992, accuracy=0.966,
                                  f1=0.918, precision=0.944, recall=0.894, mcc=0.897),
}
COLUMNS = ("auc_pr", "auc_roc", "accuracy", "f1", "precision", "recall", "mcc")


def markdown(result):
    lines = ["| Method | " + " | ".join(c.upper().replace("_", "-") for c in COLUMNS) + " |",
             "|---|" + "---:|" * len(COLUMNS)]
    rows = {"**This project**": result["test"],
            "Same model, dataset's 18 features": result["test_official"], **PAPER}
    for name, values in rows.items():
        lines.append(f"| {name} | " + " | ".join(f"{values[c]:.3f}" for c in COLUMNS) + " |")
    ci = result["interval"]
    lines += ["", "95 % bootstrap intervals for this project: " + ", ".join(
        f"{c.upper().replace('_', '-')} {ci[c][0]:.3f} to {ci[c][1]:.3f}"
        for c in ("auc_pr", "f1", "mcc")) + "."]
    lines += ["", "Over five random seeds: F1 {:.3f} to {:.3f}, AUC-PR {:.3f} to {:.3f}.".format(
        *result["seed_f1"], *result["seed_auc_pr"])]
    f = result["future"]
    lines += ["", "### Time-ordered split (train on the past, test on the future)", "",
              f"Trained on the earliest 70 % of segments, tested on the {f['segments']} "
              f"later ones ({f['anomalies']} anomalies). Same model type; threshold "
              "chosen on the past only.", "",
              "| AUC-PR | F1 | Precision | Recall | MCC |", "|---:|---:|---:|---:|---:|",
              "| " + " | ".join(f"{f[c]:.3f}" for c in
                              ("auc_pr", "f1", "precision", "recall", "mcc")) + " |"]
    lines += ["", "### Model selection (cross-validation on training data only)", "",
              "| Candidate | AUC-PR | F1 |", "|---|---:|---:|"]
    for name, v in sorted(result["cv"].items(), key=lambda kv: -kv[1]["cv_auc_pr"]):
        mark = " (chosen)" if name == result["winner"] else ""
        lines.append(f"| {name}{mark} | {v['cv_auc_pr']:.3f} | {v['cv_f1']:.3f} |")
    lines += ["", "### Test segments by channel", "",
              "| Channel | Segments | Anomalies | Found | False alarms |",
              "|---|---:|---:|---:|---:|"]
    for row in result["channels"].itertuples():
        lines.append(f"| {row.Index} | {row.segments} | {row.anomalies} | "
                     f"{row.found} | {row.false_alarms} |")
    return "\n".join(lines) + "\n"


def write(result, samples, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.md").write_text(markdown(result), encoding="utf-8")
    predictions = result["predictions"]
    predictions.to_csv(out / "test_predictions.csv", float_format="%.4f")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for label, column, color in (("raw-signal features", "probability", "#1f618d"),
                                 ("dataset's 18 features", "probability_official", "#c49a6c")):
        precision, recall, _ = precision_recall_curve(
            predictions["anomaly"], predictions[column])
        ax.plot(recall, precision, label=label, color=color)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Test segments")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "precision_recall.png", dpi=150)
    plt.close(fig)

    # What the detector gets right and wrong, on the signals themselves.
    p = predictions
    flagged = p["probability"] >= result["threshold"]
    groups = (("caught anomaly", p[flagged & (p.anomaly == 1)].sort_values(
                  "probability", ascending=False), "#1f618d"),
              ("missed anomaly", p[~flagged & (p.anomaly == 1)].sort_values(
                  "probability"), "#c0392b"),
              ("false alarm", p[flagged & (p.anomaly == 0)].sort_values(
                  "probability", ascending=False), "#e67e22"))
    fig, axes = plt.subplots(3, 3, figsize=(11, 6.5))
    for row, (title, chosen, color) in zip(axes, groups):
        for ax, segment in zip(row, list(chosen.index[:3]) + [None] * 3):
            if segment is None:
                ax.axis("off")
                continue
            values = samples.loc[samples.segment == segment, "value"].to_numpy()
            ax.plot(np.arange(len(values)), values, color=color, lw=1)
            ax.set_title(f"{title}: {chosen.loc[segment, 'channel']} #{segment} "
                         f"(p={chosen.loc[segment, 'probability']:.2f})", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=150)
    plt.close(fig)
