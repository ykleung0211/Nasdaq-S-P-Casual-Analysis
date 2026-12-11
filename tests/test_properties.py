"""Property tests for the invariants the toolkit relies on."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    PreprocessingConfig,
    lagged_cross_correlation,
    preprocess_single_series,
)
from src.surrogate import run_surrogate_test
from src.workflows import AnalysisConfig, _align_by_common_index, _granger_block_len


# ---------------------------------------------------------------- index alignment

def test_common_index_alignment_matches_on_labels_not_position():
    a = pd.Series([10.0, 11.0, 12.0, 13.0], index=[0, 1, 2, 3])
    b = pd.Series([102.0, 103.0, 104.0, 105.0], index=[2, 3, 4, 5])
    left, right = _align_by_common_index(a, b)
    assert list(left.index) == list(right.index) == [2, 3]
    assert list(left) == [12.0, 13.0]
    assert list(right) == [102.0, 103.0]


def test_common_index_alignment_rejects_disjoint_indices():
    with pytest.raises(ValueError):
        _align_by_common_index(pd.Series([1.0], index=[0]), pd.Series([1.0], index=[1]))


def test_lagged_cross_correlation_uses_shared_dates():
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    x = pd.Series(np.random.default_rng(0).normal(size=60), index=dates)
    # y equals x on the same date but has one extra, earlier observation:
    # pairing by position would shift it by one step.
    y = pd.concat([pd.Series([0.0], index=[dates[0] - pd.Timedelta(days=1)]), x])
    frame = lagged_cross_correlation(x, y, max_lag=2).set_index("lag")
    assert frame.loc[0, "correlation"] == pytest.approx(1.0)


# ---------------------------------------------------------------- surrogate p-value floor

@pytest.mark.parametrize("method", ["shuffle", "circular_shift"])
def test_p_value_floor_when_no_surrogate_beats_real(method):
    x = np.arange(50, dtype=float)
    y = np.arange(50, dtype=float)
    # The real (unshuffled) pair scores 1; any perturbed pair scores 0.
    score = lambda a, b: float(np.array_equal(a, b))
    result = run_surrogate_test(score, x, y, n_surrogates=39, method=method, seed=0)
    assert result.p_value == pytest.approx(1 / 40)


def test_p_value_never_below_floor():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=100), rng.normal(size=100)
    for n in (5, 20, 99):
        result = run_surrogate_test(lambda a, b: float(np.corrcoef(a, b)[0, 1]), x, y,
                                    n_surrogates=n, method="circular_shift", seed=0)
        assert result.p_value >= 1 / (n + 1)


# ---------------------------------------------------------------- circular shift keeps autocorrelation

def test_circular_shift_preserves_circular_autocorrelation():
    rng = np.random.default_rng(0)
    e = rng.normal(size=300)
    x = np.zeros(300)
    for t in range(1, 300):
        x[t] = 0.8 * x[t - 1] + e[t]
    y = rng.normal(size=300)

    seen = []
    def record(a, b):
        seen.append(np.asarray(a).copy())
        return 0.0

    run_surrogate_test(record, x, y, n_surrogates=20, method="circular_shift", seed=0)

    def circ_acf(v, k=1):
        v = v - v.mean()
        return float(np.sum(v * np.roll(v, k)) / np.sum(v * v))

    reference = circ_acf(seen[0])
    shifted = seen[1:]
    assert all(not np.array_equal(s, seen[0]) for s in shifted)
    assert all(circ_acf(s) == pytest.approx(reference, abs=1e-12) for s in shifted)
    # A shift must be at least n // 10 steps, so the surrogate is never nearly aligned.
    n = len(x)
    for s in shifted:
        k = next(k for k in range(n) if np.array_equal(np.roll(seen[0], k), s))
        assert n // 10 <= k <= n - n // 10


# ---------------------------------------------------------------- block-length rule

def test_granger_block_length_at_least_three_times_maxlag():
    assert _granger_block_len(500, 10, AnalysisConfig()) == 30          # 3 * maxlag beats n^(1/3) = 8
    assert _granger_block_len(8000, 2, AnalysisConfig()) == 20          # n^(1/3) = 20 beats 3 * maxlag = 6


def test_granger_block_length_explicit_override_warns_when_short(capsys):
    config = AnalysisConfig(bootstrap_block_len=4)
    assert _granger_block_len(500, 5, config) == 4
    assert "shorter than" in capsys.readouterr().out


# ---------------------------------------------------------------- downsampling of returns

@pytest.mark.parametrize("representation", ["returns", "log_returns"])
def test_downsampling_uses_levels_before_returns(representation):
    levels = pd.Series([100.0, 101.0, 99.0, 105.0, 104.0, 110.0, 108.0, 115.0, 112.0])
    config = PreprocessingConfig(base_representation=representation, downsample_step=2)
    out, meta = preprocess_single_series(levels, config)

    sampled = levels.iloc[::2]
    if representation == "returns":
        expected = sampled.pct_change().dropna()
    else:
        expected = np.log(sampled).diff().dropna()
    pd.testing.assert_series_equal(out, expected)
    assert meta["operations"][0].startswith("downsampled")


def test_raw_representation_downsamples_after_smoothing():
    levels = pd.Series(np.arange(10, dtype=float))
    config = PreprocessingConfig(base_representation="raw", smoothing_window=2, downsample_step=2)
    out, meta = preprocess_single_series(levels, config)
    expected = levels.rolling(2).mean().dropna().iloc[::2]
    pd.testing.assert_series_equal(out, expected)
    assert meta["operations"] == ["raw values", "smoothed(window=2)", "downsampled(step=2)"]


# ---------------------------------------------------------------- smoothing validation

@pytest.mark.parametrize("kwargs", [
    {"smoothing_method": "moving_average"},                              # window missing
    {"smoothing_method": "gaussian"},                                    # window missing
    {"smoothing_window": 0},                                             # window < 1
    {"smoothing_method": "median", "smoothing_window": 3},               # unknown method
    {"smoothing_method": "moving_average", "smoothing_window": 3, "smoothing_sigma": 1.0},
])
def test_invalid_smoothing_config_rejected(kwargs):
    with pytest.raises(ValueError):
        PreprocessingConfig(**kwargs)


def test_valid_smoothing_configs_accepted():
    PreprocessingConfig(smoothing_method="moving_average", smoothing_window=5)
    PreprocessingConfig(smoothing_method="gaussian", smoothing_window=5, smoothing_sigma=2.0)
