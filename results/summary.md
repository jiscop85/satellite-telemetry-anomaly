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
