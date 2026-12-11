"""Regression tests for bugs found in the src/ audit."""

import numpy as np
import pandas as pd
import pytest

import src
from src.causal_analysis import best_ccm_score, compute_dtw_sequence, granger_strength, warp_series_to_match
from src.dfa import default_scales, dfa_fluctuation
from src.preprocessing import PreprocessingConfig
from src.surrogate import SurrogateResult, run_surrogate_test
from src.workflows import AnalysisConfig, _run_metric_surrogates, run_analysis_pipeline


def test_warp_series_to_match_handles_nan_in_target():
    source = pd.Series([1.0, 2.0, 3.0, 4.0])
    target = pd.Series([1.0, np.nan, 3.0, 4.0], index=[10, 11, 12, 13])
    alignment = compute_dtw_sequence(source, target.dropna())
    warped = warp_series_to_match(source, target, alignment)
    assert list(warped.index) == [10, 12, 13]
    assert warped.notna().all()


@pytest.mark.parametrize("kwargs", [
    {"base_representation": "bogus"},
    {"smoothing_method": "gaussian", "smoothing_window": 5, "smoothing_sigma": -1.0},
    {"smoothing_method": "gaussian", "smoothing_window": 5, "smoothing_sigma": 0.0},
    {"downsample_step": 0},
    {"downsample_step": 2, "downsample_freq": "W"},
])
def test_preprocessing_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        PreprocessingConfig(**kwargs)


@pytest.mark.parametrize("n_surrogates", [0, -5])
def test_run_surrogate_test_rejects_non_positive_n_surrogates(n_surrogates):
    arr = np.arange(30, dtype=float)
    with pytest.raises(ValueError):
        run_surrogate_test(lambda x, y: 1.0, arr, arr, n_surrogates=n_surrogates, method="circular_shift", seed=0)


@pytest.mark.parametrize("block_len", [0, -2])
def test_run_surrogate_test_rejects_non_positive_block_len(block_len):
    arr = np.arange(30, dtype=float)
    with pytest.raises(ValueError):
        run_surrogate_test(lambda x, y: 1.0, arr, arr, n_surrogates=5, method="block_bootstrap", seed=0, block_len=block_len)


def test_default_scales_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        default_scales(20)
    with pytest.raises(ValueError):
        default_scales(100, min_scale=1)
    with pytest.raises(ValueError):
        default_scales(100, n_scales=0)


def test_dfa_fluctuation_rejects_empty_and_negative_order():
    with pytest.raises(ValueError):
        dfa_fluctuation([], [4])
    with pytest.raises(ValueError):
        dfa_fluctuation(np.arange(20, dtype=float), [4], order=-1)


def test_dfa_exported_in_package_init():
    for name in ("default_scales", "dfa_fluctuation", "dfa_exponent"):
        assert hasattr(src, name)
        assert name in src.__all__


def test_run_analysis_pipeline_returns_surrogate_results():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=40))
    y = pd.Series(rng.normal(size=40))
    out = run_analysis_pipeline(
        x, y, "X", "Y",
        preprocessing_config=PreprocessingConfig(base_representation="raw"),
        analysis_config=AnalysisConfig(
            run_adf_check=False, run_dtw=False,
            run_granger=True, granger_maxlag=2, run_granger_surrogates=True,
            run_te=False, run_ccm=False,
            n_surrogates=5, surrogate_method="circular_shift", surrogate_seed=0,
        ),
    )
    assert "surrogates" in out
    granger_surr = out["surrogates"]["granger"]
    assert isinstance(granger_surr["one_to_two"]["circular_shift"], SurrogateResult)
    assert isinstance(granger_surr["two_to_one"]["circular_shift"], SurrogateResult)


def test_granger_strength_respects_verbose(capsys):
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(size=40))
    y = pd.Series(rng.normal(size=40))
    granger_strength(x, y, maxlag=2, verbose=False)
    assert capsys.readouterr().out == ""
    granger_strength(x, y, maxlag=2, verbose=True)
    assert "GRANGER CAUSALITY REPORT" in capsys.readouterr().out


def test_ccm_reverse_surrogate_perturbs_source_series(monkeypatch):
    rng = np.random.default_rng(0)
    s1 = pd.Series(rng.normal(size=40))
    s2 = pd.Series(rng.normal(size=40))
    calls = []

    def spy_surrogate(real_func, x_arg, y_arg, **kwargs):
        calls.append((np.asarray(x_arg).copy(), np.asarray(y_arg).copy(), real_func(x_arg, y_arg)))
        return SurrogateResult(method=kwargs["method"], real=0.0, surrogates=np.zeros(1), p_value=0.5, effective=0.0)

    monkeypatch.setattr("src.workflows.run_surrogate_test", spy_surrogate)
    config = AnalysisConfig(n_surrogates=3, surrogate_method="shuffle", ccm_max_embed_dim=3, ccm_max_lag=2)
    _run_metric_surrogates("CCM", s1, s2, "X", "Y", {"one_to_two": {"one_two": 0.5}, "two_to_one": {"two_one": 0.6}}, config)

    assert len(calls) == 2
    # one_to_two perturbs X (s1)
    assert np.array_equal(calls[0][0], s1.values)
    assert np.array_equal(calls[0][1], s2.values)
    # two_to_one must perturb Y (s2), the source, while matching best_ccm_score(..., score_index=1)
    assert np.array_equal(calls[1][0], s2.values)
    assert np.array_equal(calls[1][1], s1.values)
    assert calls[1][2] == pytest.approx(best_ccm_score(s1.values, s2.values, [2, 3], [1, 2], 1))
