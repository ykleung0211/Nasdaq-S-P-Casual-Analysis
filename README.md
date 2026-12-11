# Time-Series Causality & Signal Diagnostics Toolkit (`v0.2.0`)

A modular Python research toolkit for detecting directional dependence between pairs of time series—combining **Granger causality**, **ordinal transfer entropy (TE)**, **convergent cross mapping (CCM)**, **detrended fluctuation analysis (DFA)**, **dynamic time warping (DTW)**, and **empirical mode decomposition (EMD)**—with **matched surrogate inference** attached to every causal score.

Built for rigorous quantitative time-series analysis where finite-sample bias, lag-selection multiplicity, heteroskedasticity, alignment artefacts, and look-ahead leakage are tested explicitly rather than assumed away.

---

## Engineering & Statistical Guarantees

- **Strict temporal & index hygiene:** Series are aligned exclusively by index labels (`_align_by_common_index`), never row position. Smoothing is trailing-only (`center=False`), and downsampling of returns resamples price *levels* before taking returns.
- **Matched-grid surrogate inference:** Default `circular_shift` surrogates preserve circular autocorrelation while breaking cross-alignment (`p`-value floor $1 / (n_{\text{surr}} + 1)$). TE and CCM repeat their entire `(embed_dim, lag)` grid search inside every surrogate to account for parameter selection.
- **Automated regression testing:** **47 deterministic offline `pytest` checks** lock in reference benchmark numbers, index-alignment invariants, block-bootstrap length rules ($\ge \max(n^{1/3}, 3 \times \text{maxlag})$), and bug-fix regressions.

---

## Installation & Quick Start

```bash
git clone https://github.com/ykleung0211/finance-dtw-causality-toy.git
cd finance-dtw-causality-toy
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest tests -q
```

```python
from src import (
    AnalysisConfig,
    PreprocessingConfig,
    dfa_exponent,
    run_analysis_pipeline,
)

# 1. Single-series scaling / long-memory check (DFA-1)
dfa_stats = dfa_exponent(series_x)
print(f"DFA-1 alpha = {dfa_stats['alpha']:.3f}")

# 2. Pairwise causal pipeline with circular-shift surrogates
results = run_analysis_pipeline(
    series_x,
    series_y,
    "X",
    "Y",
    preprocessing_config=PreprocessingConfig(base_representation="raw", standardize=True),
    analysis_config=AnalysisConfig(
        run_dtw=False,
        run_granger=True,
        granger_maxlag=5,
        run_granger_surrogates=True,
        run_te=True,
        run_ccm=True,
        run_ccm_surrogates=True,
        n_surrogates=200,
        surrogate_seed=0,
        surrogate_method="circular_shift",
    ),
)

granger_surr = results["surrogates"]["granger"]["one_to_two"]["circular_shift"]
print(f"Granger X->Y max F = {granger_surr.real:.2f}, p = {granger_surr.p_value:.4f}")
```

---

## Verified Benchmark & Empirical Results

All numbers below come directly from `case_study/*.ipynb`, `experiments/*.py`, and `docs/results/*.csv`.

### 1. Synthetic Ground-Truth & SPX/VIX Validation (`case_study/01`–`02`)

| System / Regime (`circular_shift` null) | Granger Fwd / Rev ($p$) | Ordinal TE Fwd / Rev ($p$) | CCM Fwd / Rev ($p$) |
|---|---|---|---|
| Linear VAR ($X\to Y$, $n=1000$, 60 surr.) | `357.46` (`0.0164`) / `1.58` (`0.3279`) | `0.0871` (`0.0328`) / `0.0651` (`0.5410`) | `0.1449` (`0.0164`) / `0.4803` (`0.0164`) |
| Coupled logistic, $c=0.3$ ($n=2000$, 60 surr.) | `5221.59` (`0.0164`) / `129.65` (`0.0164`) | `0.4245` (`0.0164`) / `0.2752` (`0.0164`) | `0.9981` (`0.0164`) / `0.9068` (`0.0164`) |
| Coupled logistic, $c=0.1$ ($n=2000$, 60 surr.) | `568.53` (`0.0164`) / `4.19` (`0.0492`) | `0.3798` (`0.0164`) / `0.2458` (`0.0164`) | `0.9881` (`0.0164`) / `0.0579` (`0.5082`) |
| SPX/VIX Full 2015–2024 ($n=2514$, 40 surr.) | `14.51` (`0.0244`) / `27.44` (`0.0244`) | `0.0386` (`0.0244`) / `0.0358` (`0.0488`) | `0.6512` (`0.0244`) / `0.7454` (`0.0244`) |
| SPX/VIX Calm 2017 ($n=250$, 40 surr.) | `6.27` (`0.0244`) / `2.01` (`0.4146`) | `0.3165` (`0.3659`) / `0.2663` (`0.7317`) | `0.6391` (`0.0244`) / `0.6980` (`0.0244`) |
| SPX/VIX Stress 2020 ($n=252$, 40 surr.) | `13.52` (`0.0244`) / `3.57` (`0.0732`) | `0.2090` (`1.0000`) / `0.1874` (`1.0000`) | `0.6088` (`0.0244`) / `0.6977` (`0.0244`) |

- Daily `SPX`/`VIX` lagged cross-correlation peaks at lag `0` in every regime (`-0.723` full sample, `-0.744` calm 2017, `-0.730` stress 2020), consistent with same-day leverage effects at daily resolution.

### 2. Scaling Diagnostics (DFA) & Granger Monte Carlo Stress Tests

![DFA exponents by market regime](docs/figures/fig6_dfa_real_by_regime.png)

![Granger false-positive rates under heteroskedasticity](docs/figures/fig7_granger_false_positive.png)

| Diagnostic (`docs/results/*.csv`, `experiments/`) | Observed Result |
|---|---|
| DFA on SPX/VIX 2015–2024 (`dfa_real_data.csv`, $n=2514$) | SPX absolute returns show persistent volatility clustering (`alpha_order1 = 0.914`, `1.219` in 2020 vs. `0.986` DFA-2); VIX log changes (`0.327`) and SPX log returns (`0.444`) sit below the `0.500` uncorrelated shuffle baseline. |
| Lag-selection multiplicity (`granger_lag_selection.py`, 1000 null runs) | 5% false-positive rate stays near nominal for fixed $p=1$ (`5.8%`) and BIC (`5.8%`), doubles under AIC (`11.6%`), and reaches `16.4%` when reporting the smallest $p$-value over $p = 1..8$. |
| Residual diagnostics (`granger_residual_checks.py`, 200 runs) | 10-lag Ljung-Box detects underfitted lag order (`100.0%` vs `8.0%` under BIC) and ARCH(1) variance clustering (`100.0%` squared-residual rejections). |
| Heteroskedasticity stress (`granger_stress.csv`, 500 runs/cell) | Under $X$-dependent error variance (`coupling=0.0`), classical Granger $F$ rejects `20.6%–22.8%` across $n=100..1000$, while HC3 robust Wald holds `4.8%–8.2%`. |

### 3. DTW Alignment & EMD Spectral / Look-Ahead Studies

![SPX and VIX IMF 1-2 spectra vs colored-noise benchmarks](docs/figures/emd_real_vs_noise.png)

![Causality before and after dropping EMD IMF 1-2 and residue](docs/figures/emd_middle_causality.png)

| Study | Verified Finding |
|---|---|
| Stale-asset DTW (`case_study/03`, 3-day delay) | Naive common-index recovers `F = 122.88` vs `9.92`; unconstrained DTW preserves the `Liquid -> Illiquid` direction (`32.16` vs `3.01`), drops forward $F$ by ~74% on this seed, and produces unstable warping offsets (mean `3.63`, std `2.83`, range `-4..+17`). |
| EMD colored-noise benchmarks (`emd_noise_slopes.csv`, $n=2048\times 200$) | Spectral-synthesis raw Welch PSD slopes matched target $-\beta$ within `0.0035`. Because EMD acts as a dyadic filter bank, white noise yields IMF 1 slope `+0.8329` and IMF 2 slope `-3.6043`. SPX/VIX IMF 1–2 sit closest in log-PSD RMSE to white/blue noise (`0.1410–0.1909`). |
| EMD boundary effects (`emd_end_effects.csv`, $n=3000$, 10% edge) | Edge IMF 1 RMSE (`0.0240` edge-pad, `0.0372` Rilling, `0.2313` zero-pad) drops to `0.0005–0.0017` in the interior (middle 80%). Reflecting a trended signal directly creates boundary V-kinks (IMF 2 edge RMSE `0.6945`). |
| Offline EMD middle modes (`emd_middle_causality.csv`) | Standard offline EMD **uses future data** (extrema check $t+1$; global cubic splines). Dropping IMF 1, IMF 2, and residue on unidirectional `linear_var` ($X\to Y$) leaves `36.1% / 34.2%` of variance on one simulated run and creates apparent reverse causality (`Y->X` Granger `1.58 -> 22.88, p=0.0476`; TE `0.0435, p=0.0476`, remaining `0.0506, p=0.0476` after 5% edge trimming; whether driven by look-ahead or filtering distortion was not isolated). |

---

## Limitations & Methodological Scope

- **Preliminary notebook runs:** Case studies 01–03 use single random seeds and development-size surrogate counts (`40`–`200`), flooring $p$-values at $1 / (n_{\text{surr}} + 1)$.
- **Sensitivity bands, not CIs:** Block-bootstrap intervals vary strongly with block length (`8`: `[39.71, 89.73]`, `30`: `[68.50, 127.63]`, `50`: `[78.1, 129.2]` vs. observed `122.88` in notebook 03), and empirical coverage has not been benchmarked.
- **Preprocessing cautions:** Neither DTW warping nor offline EMD mode-dropping is safe as a black-box causal preprocessor—DTW exhibits unstable time offsets, and standard offline EMD uses future observations (extrema checks and global cubic splines).
- **Estimator boundaries:** CCM fails on stochastic linear systems and strongly synchronized pairs (such as VIX derived from SPX options); formal rolling-window testing of SPX/VIX regime transitions remains open.

---

## Repository Structure

```text
├── src/                                  # Core package (v0.2.0)
│   ├── __init__.py
│   ├── causal_analysis.py                # Granger, ordinal TE, CCM, DTW, parameter sweeps
│   ├── data_loader.py                    # Yahoo Finance & CSV loaders (no premature index intersection)
│   ├── dfa.py                            # Detrended fluctuation analysis (DFA-1 / DFA-2)
│   ├── plotting.py                       # Diagnostic charts & parameter heatmaps
│   ├── preprocessing.py                  # Returns, trailing smoothing, level-first downsampling, LCC
│   ├── stationarity.py                   # ADF unit-root checks & harmonized differencing
│   ├── surrogate.py                      # Circular-shift, shuffle & block-bootstrap inference
│   └── workflows.py                      # AnalysisConfig & run_analysis_pipeline
├── tests/                                # 47 offline pytest checks (benchmarks, invariants, regressions)
├── case_study/                           # Reproducible notebooks (01_synthetic, 02_spx_vix, 03_dtw)
├── experiments/                          # Standalone DFA, Granger stress & EMD empirical studies
├── docs/
│   ├── figures/                          # Portfolio PNG figures generated by experiments/
│   └── results/                          # Machine-readable CSV tables backing every figure/claim
├── requirements.txt
├── LICENSE
└── README.md
```
