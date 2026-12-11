"""Detrended fluctuation analysis (DFA) for a single 1-D series."""

from __future__ import annotations

import numpy as np


def default_scales(n_obs: int, n_scales: int = 12, min_scale: int = 10) -> np.ndarray:
    """Log-spaced window sizes from min_scale up to n_obs / 4."""
    if n_scales < 1:
        raise ValueError("n_scales must be at least 1.")
    if min_scale < 2:
        raise ValueError("min_scale must be at least 2.")
    if n_obs < 4 * min_scale:
        raise ValueError(f"Need n_obs >= 4 * min_scale ({4 * min_scale}), got {n_obs}.")
    scales = np.logspace(np.log10(min_scale), np.log10(n_obs / 4), n_scales)
    return np.unique(scales.astype(int))


def dfa_fluctuation(x, scales, order: int = 1) -> np.ndarray:
    """Return F(s), the DFA fluctuation size, for each window size s in `scales`.

    Steps: subtract the mean and cumulatively sum (the "profile"); cut the profile into
    non-overlapping windows of s points; fit a polynomial of degree `order` in each window;
    F(s) is the root-mean-square of the leftover residuals over all windows.
    Windows are cut from both ends of the series so that no data are wasted.
    """
    if order < 0:
        raise ValueError("order must be non-negative.")
    values = np.asarray(x, dtype=float)
    values = values[~np.isnan(values)]
    if values.size == 0:
        raise ValueError("Input series must contain at least one non-NaN value.")
    profile = np.cumsum(values - values.mean())
    n_obs = len(profile)

    result = []
    for s in scales:
        s = int(s)
        n_windows = n_obs // s
        if n_windows < 2 or s < order + 2:
            result.append(np.nan)
            continue
        t = np.arange(s)
        squared = []
        for start in (0, n_obs - n_windows * s):
            for k in range(n_windows):
                window = profile[start + k * s : start + (k + 1) * s]
                coefficients = np.polyfit(t, window, order)
                residual = window - np.polyval(coefficients, t)
                squared.append(np.mean(residual ** 2))
        result.append(np.sqrt(np.mean(squared)))
    return np.asarray(result, dtype=float)


def dfa_exponent(x, scales=None, order: int = 1) -> dict:
    """Fit log F(s) = alpha * log s + c and return alpha with the data behind the fit."""
    values = np.asarray(x, dtype=float)
    values = values[~np.isnan(values)]
    if scales is None:
        scales = default_scales(len(values))
    scales = np.asarray(scales, dtype=int)
    fluctuation = dfa_fluctuation(values, scales, order)
    ok = np.isfinite(fluctuation) & (fluctuation > 0)
    if ok.sum() < 3:
        raise ValueError("Need at least 3 valid scales to fit an exponent.")
    alpha, intercept = np.polyfit(np.log(scales[ok]), np.log(fluctuation[ok]), 1)
    return {"alpha": float(alpha), "intercept": float(intercept),
            "scales": scales[ok], "fluctuation": fluctuation[ok], "order": order}