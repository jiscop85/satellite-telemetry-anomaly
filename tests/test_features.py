import numpy as np
import pandas as pd

from satanomaly.features import ChannelNormalizer, extract, segment_features

T = np.arange(100.0)


def test_constant_signal_is_finite():
    values = segment_features(np.full(100, 3.0), T, 1)
    assert all(np.isfinite(v) for v in values.values())
    assert values["flat_share"] == 1.0


def test_jump_and_gap_are_visible():
    smooth = np.sin(T / 10)
    jumped = smooth + (T > 50) * 5.0
    assert (segment_features(jumped, T, 1)["jump_ratio"]
            > 10 * segment_features(smooth, T, 1)["jump_ratio"])
    gappy = np.where(T > 50, T + 500, T)
    assert segment_features(smooth, gappy, 1)["gap_max"] == 501


def test_very_short_segment():
    assert all(np.isfinite(v) for v in segment_features([1.0, 2.0], T[:2], 1).values())


def test_extract_sorts_by_time():
    frame = pd.DataFrame({"segment": 1, "sampling": 1, "value": [3.0, 1.0, 2.0],
                          "timestamp": pd.to_datetime([3, 1, 2], unit="s")})
    assert extract(frame).loc[1, "slope"] > 0


def test_normalizer_learns_from_nominal_training_rows_only():
    train = pd.DataFrame({"channel": ["a"] * 5, "f": [1.0, 2.0, 3.0, 4.0, 100.0]})
    normalizer = ChannelNormalizer().fit(train, [0, 0, 0, 0, 1])
    test = pd.DataFrame({"channel": ["a", "unseen"], "f": [2.5, 2.5]})
    out = normalizer.transform(test)
    assert out["rel_f"].iloc[0] == 0.0
    assert np.isfinite(out.to_numpy()).all()
    assert list(out.columns) == ["f", "rel_f", "is_a"]
