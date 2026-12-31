"""Features computed from the raw signal of one segment.

`segment_features` looks at a single segment only. `ChannelNormalizer` learns
what is usual for each channel from training segments, never from test data.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from sklearn.base import BaseEstimator, TransformerMixin


def _moments(x):
    std = x.std()
    z = (x - x.mean()) / std if std > 0 else np.zeros_like(x)
    return std, np.mean(z**3), np.mean(z**4) - 3


def segment_features(values, seconds, sampling):
    """values: samples in time order; seconds: their timestamps in seconds."""
    x = np.asarray(values, float)
    n = len(x)
    dt = np.diff(seconds) if n > 1 else np.array([float(sampling)])
    d1 = np.diff(x) if n > 1 else np.zeros(1)
    d2 = np.diff(d1) if len(d1) > 1 else np.zeros(1)
    std, skew, kurt = _moments(x)
    scale = std if std > 0 else 1.0
    q05, q25, q50, q75, q95 = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    abs_d = np.abs(d1)

    t = seconds - seconds[0]
    if n > 2 and t[-1] > 0:
        slope, offset = np.polyfit(t, x, 1)
        detrended = x - (slope * t + offset)
    else:
        slope, detrended = 0.0, x - x.mean()
    spectrum = np.abs(np.fft.rfft(detrended))[1:] ** 2
    total = spectrum.sum()
    if total > 0:
        p = spectrum / total
        entropy = -np.sum(p * np.log(p + 1e-12)) / max(np.log(len(p)), 1)
        low = p[: max(1, len(p) // 10)].sum()
        high = p[len(p) // 2:].sum()
    else:
        entropy = low = high = 0.0

    # Longest run of (numerically) unchanged values: stuck sensor or clipping.
    flat = abs_d <= 1e-3 * (q95 - q05)
    longest = run = 0
    for is_flat in flat:
        run = run + 1 if is_flat else 0
        longest = max(longest, run)

    window = max(3, n // 8)
    blocks = [x[i:i + window] for i in range(0, max(n - window + 1, 1), window)]
    block_std = np.array([b.std() for b in blocks])
    block_mean = np.array([b.mean() for b in blocks])
    centred = x - x.mean()
    energy = float(centred @ centred)

    return {
        # level and spread, in physical units
        "mean": x.mean(), "std": std, "median": q50, "iqr": q75 - q25,
        "range": np.ptp(x), "max": x.max(), "min": x.min(), "abs_max": np.abs(x).max(),
        # shape, independent of units
        "skew": skew, "kurtosis": kurt,
        "tail_low": (q05 - x.min()) / scale, "tail_high": (x.max() - q95) / scale,
        "peaks": len(find_peaks(x, prominence=0.5 * scale)[0]) / n,
        "troughs": len(find_peaks(-x, prominence=0.5 * scale)[0]) / n,
        "slope": slope * max(t[-1], 1) / scale,
        "crossings": np.mean(np.diff(np.sign(x - q50)) != 0) if n > 1 else 0.0,
        "autocorr": float(centred[1:] @ centred[:-1]) / energy if energy else 0.0,
        "entropy": entropy, "low_band": low, "high_band": high,
        # abrupt changes
        "d1_std": d1.std() / scale, "d1_max": abs_d.max() / scale,
        "d1_median": np.median(abs_d) / scale,
        "d1_kurtosis": _moments(d1)[2], "d2_std": d2.std() / scale,
        "jump_ratio": abs_d.max() / (np.median(abs_d) + 1e-3 * scale),
        "jump_position": float(np.argmax(abs_d)) / len(abs_d),
        "flat_share": flat.mean(), "flat_run": longest / n,
        "block_std_ratio": block_std.max() / (np.median(block_std) + 1e-3 * scale),
        "block_shift": np.ptp(block_mean) / scale,
        # timing
        "samples": n, "duration": t[-1], "sampling": float(sampling),
        "gap_max": dt.max() / sampling, "gap_share": np.mean(dt > 1.5 * sampling),
        "gap_time": np.sum(np.maximum(dt - sampling, 0)) / max(t[-1], 1),
    }


def extract(samples):
    """Feature table indexed by segment."""
    rows = {}
    for segment, part in samples.groupby("segment", sort=True):
        part = part.sort_values("timestamp")
        seconds = (part["timestamp"] - part["timestamp"].iloc[0]).dt.total_seconds()
        rows[segment] = segment_features(
            part["value"].to_numpy(), seconds.to_numpy(), part["sampling"].iloc[0])
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("segment")


class ChannelNormalizer(BaseEstimator, TransformerMixin):
    """Append each feature's robust deviation from its channel's usual value.

    Input is a feature table with a `channel` column.
    """

    def fit(self, X, y=None):
        numeric = X.drop(columns="channel")
        if y is not None and np.any(np.asarray(y) == 0):
            usual = np.asarray(y) == 0  # learn "usual" from nominal segments
        else:
            usual = np.ones(len(X), bool)
        grouped = numeric[usual].groupby(X["channel"][usual])
        self.center_ = grouped.median()
        spread = grouped.quantile(0.75) - grouped.quantile(0.25)
        self.spread_ = spread.where(spread > 0)
        self.default_center_ = numeric[usual].median()
        self.channels_ = sorted(X["channel"].unique())
        return self

    def transform(self, X):
        numeric = X.drop(columns="channel")
        center = self.center_.reindex(X["channel"]).set_axis(X.index)
        spread = self.spread_.reindex(X["channel"]).set_axis(X.index)
        relative = (numeric - center.fillna(self.default_center_)) / spread
        relative = relative.replace([np.inf, -np.inf], np.nan).fillna(0).clip(-50, 50)
        codes = {f"is_{c}": (X["channel"] == c).astype(float) for c in self.channels_}
        return pd.concat(
            [numeric, relative.add_prefix("rel_"), pd.DataFrame(codes, index=X.index)],
            axis=1)
