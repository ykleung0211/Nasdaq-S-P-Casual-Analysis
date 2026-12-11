"""Reference benchmark tests for DFA, Granger, TE, DTW, and lag selection.

If one of these tests fails, a code change has altered a published benchmark
result and must be reviewed before merging.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.causal_analysis import best_te_score, granger_direction_score, run_granger_causality_report
from src.dfa import default_scales, dfa_exponent, dfa_fluctuation
from src.preprocessing import smooth_series, standardize_series
from src.stationarity import make_series_stationary
from src.surrogate import run_surrogate_test

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- DFA

def test_dfa_hand_worked_example():
    x = np.array([2, 4, 3, 5, 4, 6, 5, 7], dtype=float)
    assert round(float(dfa_fluctuation(x, [4], order=1)[0]), 4) == 0.4183


@pytest.fixture(scope="module")
def dfa_series():
    """Synthetic series draws matching the DFA scaling benchmark (seed 0, n=5000)."""
    rng = np.random.default_rng(0)
    n = 5000
    white = rng.normal(size=n)
    e = rng.normal(size=n + 500)
    a = np.zeros(n + 500)
    for i in range(1, n + 500):
        a[i] = 0.9 * a[i - 1] + e[i]
    return {"scales": default_scales(n), "white": white, "ar1": a[500:],
            "trend": white + 0.002 * np.arange(n)}


def test_dfa_white_noise(dfa_series):
    assert round(dfa_exponent(dfa_series["white"], dfa_series["scales"])["alpha"], 3) == 0.505


def test_dfa_random_walk(dfa_series):
    walk = np.cumsum(dfa_series["white"])
    assert round(dfa_exponent(walk, dfa_series["scales"])["alpha"], 2) == 1.51


def test_dfa_ar1_short_scales(dfa_series):
    s = dfa_series["scales"]
    assert round(dfa_exponent(dfa_series["ar1"], s[s <= 40])["alpha"], 3) == 1.277


def test_dfa_ar1_long_scales(dfa_series):
    s = dfa_series["scales"]
    assert round(dfa_exponent(dfa_series["ar1"], s[s >= 200])["alpha"], 2) == 0.48


def test_dfa_trend_order1(dfa_series):
    assert round(dfa_exponent(dfa_series["trend"], dfa_series["scales"], 1)["alpha"], 2) == 0.97


def test_dfa_trend_order2(dfa_series):
    assert round(dfa_exponent(dfa_series["trend"], dfa_series["scales"], 2)["alpha"], 3) == 0.519


# ---------------------------------------------------------------- Granger (notebook 01 linear system)

def _linear_system():
    """Notebook 01 linear VAR system: seed 0, n = 1000, X drives Y."""
    np.random.seed(0)
    n = 1000
    x = np.zeros(n)
    y = np.zeros(n)
    for t in range(2, n):
        x[t] = 0.6 * x[t - 1] + np.random.normal(scale=1.0)
        y[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + np.random.normal(scale=1.0)
    return standardize_series(pd.Series(x)), standardize_series(pd.Series(y))


def test_granger_linear_lag1():
    x, y = _linear_system()
    report = run_granger_causality_report(x, y, "X", "Y", maxlag=1)
    assert round(float(report["one_to_two"]["f_stat"].iloc[0]), 4) == 357.4637
    assert round(float(report["two_to_one"]["f_stat"].iloc[0]), 4) == 1.5092


# ---------------------------------------------------------------- TE (circular shift, 60 surrogates)

def test_te_linear_circular_shift():
    x, y = _linear_system()
    result = run_surrogate_test(
        lambda a, b: best_te_score(a, b, [2, 3], [1, 2]),
        x.values, y.values, n_surrogates=60, method="circular_shift", seed=0,
    )
    assert round(result.real, 6) == 0.087052
    assert round(result.p_value, 4) == 0.0328


# ---------------------------------------------------------------- DTW notebook (common-index forward F)

@pytest.fixture(scope="module")
def dtw_notebook_series():
    """Notebook 03 stale-asset scenario, after smoothing, z-scoring and one difference."""
    np.random.seed(0)
    n = 500
    signal = np.cumsum(np.random.normal(scale=1.0, size=n))
    liquid = pd.Series(signal + np.random.normal(scale=0.3, size=n))
    jitter = np.random.randint(-1, 2, size=n)
    delayed = np.clip(np.arange(n) - 3 + jitter, 0, n - 1)
    illiquid = pd.Series(signal[delayed] + np.random.normal(scale=0.8, size=n))

    liquid = standardize_series(smooth_series(liquid, window=5))
    illiquid = standardize_series(smooth_series(illiquid, window=5))
    liquid, info_l = make_series_stationary(liquid, "liquid")
    illiquid, info_i = make_series_stationary(illiquid, "illiquid")
    assert info_l["diff_order"] == info_i["diff_order"] == 1
    common = liquid.index.intersection(illiquid.index)
    return liquid.loc[common], illiquid.loc[common]


def test_dtw_notebook_naive_forward_f(dtw_notebook_series):
    liquid, illiquid = dtw_notebook_series
    assert round(granger_direction_score(illiquid, liquid, maxlag=10), 2) == 122.88


@pytest.mark.parametrize("block_len, expected", [(8, (39.71, 89.73)), (30, (68.50, 127.63))])
def test_dtw_notebook_block_bootstrap_band(dtw_notebook_series, block_len, expected):
    liquid, illiquid = dtw_notebook_series
    result = run_surrogate_test(
        lambda s, t: granger_direction_score(pd.Series(t), pd.Series(s), maxlag=10),
        liquid.values, illiquid.values,
        n_surrogates=200, method="block_bootstrap", seed=0, block_len=block_len,
    )
    assert (round(result.ci_low, 2), round(result.ci_high, 2)) == expected


# ---------------------------------------------------------------- Lag selection (experiments/granger_lag_selection.py)

def test_lag_selection_false_positive_rates():
    out = subprocess.run([sys.executable, "experiments/granger_lag_selection.py"], cwd=REPO_ROOT,
                         capture_output=True, text=True, check=True).stdout
    rates = dict(re.findall(r"^\s+(.+?)\s*:\s+([\d.]+)%\s*$", out, flags=re.MULTILINE))
    assert rates["fixed p = 1"] == "5.8"
    assert rates["p chosen by BIC"] == "5.8"
    assert rates["p chosen by AIC"] == "11.6"
    assert rates["smallest p-value over p = 1..8"] == "16.4"
