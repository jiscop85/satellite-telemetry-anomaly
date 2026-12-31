# Satellite telemetry anomaly detection

[![CI](https://github.com/jiscop85/satellite-telemetry-anomaly/actions/workflows/ci.yml/badge.svg)](https://github.com/jiscop85/satellite-telemetry-anomaly/actions/workflows/ci.yml)

Finding anomalies in real housekeeping telemetry of ESA's OPS-SAT CubeSat, on
the public [OPSSAT-AD](https://zenodo.org/records/15108715) benchmark
(2123 segments, 9 channels, about 20 % anomalous).

- Features computed from the **raw signal**: shape, spectrum, abrupt changes,
  stuck values, timing gaps.
- Each feature is also compared with what is **usual for its channel**, learned
  from nominal training segments only.
- Model and threshold are chosen by cross-validation on the training split.
- Includes a check the random benchmark split cannot give: train on the past,
  test on the future.

![Precision and recall](results/precision_recall.png)

## Results (529 test segments)

| Method | AUC-PR | AUC-ROC | ACCURACY | F1 | PRECISION | RECALL | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **This project** | 0.993 | 0.998 | 0.985 | 0.964 | 0.991 | 0.938 | 0.955 |
| Same model, dataset's 18 features | 0.977 | 0.992 | 0.970 | 0.928 | 0.945 | 0.912 | 0.909 |
| FCNN (paper, best) | 0.979 | 0.989 | 0.977 | 0.946 | 0.963 | 0.929 | 0.932 |
| XGBOD (paper, second) | 0.975 | 0.992 | 0.966 | 0.918 | 0.944 | 0.894 | 0.897 |

95 % bootstrap intervals for this project: AUC-PR 0.984 to 0.998, F1 0.936 to 0.986, MCC 0.922 to 0.983.

Over five random seeds: F1 0.959 to 0.964, AUC-PR 0.992 to 0.994.

### Time-ordered split (train on the past, test on the future)

Trained on the earliest 70 % of segments, tested on the 637 later ones (207 anomalies). Same model type; threshold chosen on the past only.

| AUC-PR | F1 | Precision | Recall | MCC |
|---:|---:|---:|---:|---:|
| 0.974 | 0.894 | 0.988 | 0.816 | 0.858 |

### Model selection (cross-validation on training data only)

| Candidate | AUC-PR | F1 |
|---|---:|---:|
| ensemble: trees + boosting + network (chosen) | 0.985 | 0.947 |
| ensemble: trees + boosting + SVM | 0.984 | 0.946 |
| extra trees | 0.984 | 0.946 |
| gradient boosting | 0.980 | 0.944 |
| random forest | 0.979 | 0.929 |
| neural network | 0.977 | 0.933 |
| SVM (RBF) | 0.976 | 0.928 |
| logistic regression | 0.972 | 0.909 |

### Test segments by channel

| Channel | Segments | Anomalies | Found | False alarms |
|---|---:|---:|---:|---:|
| CADC0872 | 132 | 32 | 31 | 0 |
| CADC0873 | 153 | 31 | 31 | 1 |
| CADC0874 | 52 | 23 | 21 | 0 |
| CADC0884 | 36 | 0 | 0 | 0 |
| CADC0886 | 4 | 1 | 1 | 0 |
| CADC0888 | 64 | 12 | 10 | 0 |
| CADC0890 | 2 | 2 | 2 | 0 |
| CADC0892 | 53 | 7 | 6 | 0 |
| CADC0894 | 33 | 5 | 4 | 0 |

Paper values are copied from Ruszczak et al.,
[arXiv 2407.04730v1](https://arxiv.org/html/2407.04730v1); they were not re-run
here, and the later journal version may differ.

![Detections, misses and false alarms](results/examples.png)

## Reproduce

Python 3.10 or newer. The first run downloads about 20 MB and checks it against
the checksums published by Zenodo.

```bash
pip install -e .
python -m satanomaly
```

Score your own segments (CSV with `segment, channel, timestamp, value,
sampling`):

```bash
python -m satanomaly --score new_segments.csv
```

Tests need no data: `pip install -e ".[dev]" && pytest`.

## Limitations

- Segments are pre-cut and were picked by operators as interesting. This is not
  a detector for a continuous stream.
- The F1 interval includes the paper's best value: the F1 lead is not
  statistically clear. The AUC-PR interval lies above the paper's value.
- The benchmark split is random, so test segments have close neighbours in time
  in training. On later data recall falls noticeably (table above).
- One spacecraft and one family of channels; a few channels have very few test
  segments.
- Scores are not calibrated probabilities.

## Data and licence

Code: MIT. Data: OPSSAT-AD by Ruszczak, Kotowski, Evans and Nalepa,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No dataset files are
included here.
