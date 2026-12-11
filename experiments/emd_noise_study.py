"""Compare IMF 1 and IMF 2 Welch spectra across synthetic colored noises and SPX/VIX series."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import emd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import download_yfinance_series

N_SYNTH = 2048
N_REALISATIONS = 200
SEED = 0
NPERSEG = 256
FIT_MIN = 0.02
FIT_MAX = 0.45
SLOPE_TOL = 0.05

# Theoretical PSD scales as f^(-beta), so the log10-log10 slope is -beta.
NOISE_SPECS = [
    ("white", 0.0),
    ("pink", 1.0),
    ("brown", 2.0),
    ("blue", -1.0),
]

NOISE_COLORS = {
    "white": "#4c72b0",
    "pink": "#dd8452",
    "brown": "#8c564b",
    "blue": "#17becf",
}

OUT_RESULTS = REPO_ROOT / "docs" / "results"
OUT_FIGURES = REPO_ROOT / "docs" / "figures"


def spectral_noise(n: int, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Generate z-scored noise with power spectrum S(f) proportional to f^(-beta)."""
    white = rng.normal(size=n)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0)
    scale = np.zeros_like(freqs)
    scale[1:] = freqs[1:] ** (-beta / 2.0)
    signal = np.fft.irfft(spectrum * scale, n=n)
    return (signal - signal.mean()) / signal.std()


def welch_psd(x: np.ndarray, nperseg: int = NPERSEG) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided Welch PSD with unit sampling frequency (cycles per sample)."""
    freqs, psd = welch(x, fs=1.0, nperseg=min(nperseg, len(x)))
    return freqs, psd


def fit_loglog_slope(freqs: np.ndarray, psd: np.ndarray, fmin: float = FIT_MIN, fmax: float = FIT_MAX) -> float:
    """Fit log10(PSD) = slope * log10(f) + intercept over [fmin, fmax]."""
    mask = (freqs >= fmin) & (freqs <= fmax) & (psd > 0)
    if np.sum(mask) < 3:
        raise ValueError("Need at least 3 positive frequency bins inside fit range.")
    slope, _ = np.polyfit(np.log10(freqs[mask]), np.log10(psd[mask]), 1)
    return float(slope)


def zscore(x: np.ndarray) -> np.ndarray:
    """Standardize a 1-D array to zero mean and unit sample standard deviation."""
    arr = np.asarray(x, dtype=float)
    return (arr - arr.mean()) / arr.std()


def verify_and_run_noise_benchmarks() -> tuple[np.ndarray, dict[str, dict[str, object]], list[dict[str, object]]]:
    """Generate colored noise ensembles, verify raw PSD slopes before EMD, then sift IMF 1-2."""
    rng = np.random.default_rng(SEED)
    ensembles: dict[str, np.ndarray] = {}
    raw_psds: dict[str, np.ndarray] = {}
    freqs_ref: np.ndarray | None = None

    print("=" * 78)
    print("STEP 1: PRE-USE PSD SLOPE VERIFICATION (Welch nperseg=256, f in [0.02, 0.45])")
    print("=" * 78)
    print(f"{'Noise':<10} {'Target slope':>14} {'Verified avg slope':>20} {'|Error|':>10} {'Status':>10}")

    for name, beta in NOISE_SPECS:
        target_slope = -beta
        realisations = np.vstack([spectral_noise(N_SYNTH, beta, rng) for _ in range(N_REALISATIONS)])
        psds = []
        for row in realisations:
            f, p = welch_psd(row)
            if freqs_ref is None:
                freqs_ref = f
            psds.append(p)
        psd_mat = np.vstack(psds)
        avg_psd = psd_mat.mean(axis=0)
        verified_slope = fit_loglog_slope(freqs_ref, avg_psd)
        abs_err = abs(verified_slope - target_slope)
        status = "PASS" if abs_err <= SLOPE_TOL else "FAIL"
        print(f"{name:<10} {target_slope:>+14.3f} {verified_slope:>+20.4f} {abs_err:>10.4f} {status:>10}")
        assert abs_err <= SLOPE_TOL, (
            f"Raw PSD slope verification failed for {name}: got {verified_slope:.4f}, expected {target_slope:.4f}"
        )
        ensembles[name] = realisations
        raw_psds[name] = psd_mat

    assert freqs_ref is not None
    bench: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []

    print("\n" + "=" * 78)
    print("STEP 2: EMD DECOMPOSITION OF NOISE BENCHMARKS (n=2048, 200 realisations)")
    print("=" * 78)
    print(f"{'Noise':<8} {'Comp':<6} {'AvgSlope':>10} {'Mean±Std':>18} {'[2.5%, 97.5%]':>19} {'PeakFreq':>10} {'Var%':>8}")

    for name, beta in NOISE_SPECS:
        target_slope = -beta
        realisations = ensembles[name]
        imf1_psds, imf2_psds = [], []
        imf1_vars, imf2_vars = [], []
        for row in realisations:
            imf = emd.sift.sift(row, max_imfs=2)
            total_var = float(np.var(row))
            _, p1 = welch_psd(imf[:, 0])
            _, p2 = welch_psd(imf[:, 1])
            imf1_psds.append(p1)
            imf2_psds.append(p2)
            imf1_vars.append(100.0 * float(np.var(imf[:, 0])) / total_var)
            imf2_vars.append(100.0 * float(np.var(imf[:, 1])) / total_var)

        comp_data = {
            "raw": (raw_psds[name], np.full(N_REALISATIONS, 100.0)),
            "IMF1": (np.vstack(imf1_psds), np.asarray(imf1_vars)),
            "IMF2": (np.vstack(imf2_psds), np.asarray(imf2_vars)),
        }
        bench[name] = {}
        for comp, (psd_mat, var_arr) in comp_data.items():
            avg_psd = psd_mat.mean(axis=0)
            p05 = np.percentile(psd_mat, 5, axis=0)
            p95 = np.percentile(psd_mat, 95, axis=0)
            avg_slope = fit_loglog_slope(freqs_ref, avg_psd)
            ind_slopes = np.array([fit_loglog_slope(freqs_ref, row) for row in psd_mat])
            s_mean = float(np.mean(ind_slopes))
            s_std = float(np.std(ind_slopes, ddof=1))
            s_lo, s_hi = np.percentile(ind_slopes, [2.5, 97.5])
            peak_freq = float(freqs_ref[int(np.argmax(avg_psd))])
            var_pct = float(np.mean(var_arr))

            bench[name][comp] = {"avg": avg_psd, "p05": p05, "p95": p95, "avg_slope": avg_slope}
            rows.append({
                "series": name,
                "kind": "synthetic_noise",
                "n": N_SYNTH,
                "n_realisations": N_REALISATIONS,
                "component": comp,
                "target_slope": target_slope if comp == "raw" else np.nan,
                "avg_psd_slope": round(avg_slope, 4),
                "slope_mean": round(s_mean, 4),
                "slope_std": round(s_std, 4),
                "slope_p025": round(float(s_lo), 4),
                "slope_p975": round(float(s_hi), 4),
                "peak_freq": round(peak_freq, 4),
                "var_share_pct": round(var_pct, 2),
            })
            print(
                f"{name:<8} {comp:<6} {avg_slope:>+10.4f} "
                f"{s_mean:>+8.4f}±{s_std:<7.4f} [{s_lo:>+7.3f}, {s_hi:>+7.3f}] "
                f"{peak_freq:>10.4f} {var_pct:>7.2f}%"
            )

    return freqs_ref, bench, rows


def run_real_series(
    freqs_ref: np.ndarray,
    bench: dict[str, dict[str, object]],
) -> tuple[dict[str, dict[str, object]], list[dict[str, object]]]:
    """Load SPX and VIX (2015-2024), compute EMD IMF 1-2 Welch spectra, and compare to noise."""
    pair = download_yfinance_series("^GSPC", "^VIX", "2015-01-01", "2024-12-31", name_one="SPX", name_two="VIX")
    spx_ret = np.log(pair.left).diff().dropna()
    vix_chg = np.log(pair.right).diff().dropna()
    real_series = {
        "SPX log return": spx_ret.to_numpy(),
        "SPX absolute return": spx_ret.abs().to_numpy(),
        "VIX log change": vix_chg.to_numpy(),
    }

    real_out: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []

    print("\n" + "=" * 78)
    print("STEP 3: REAL SPX / VIX SERIES (2015-2024) — RAW, IMF 1, AND IMF 2")
    print("=" * 78)
    print(f"{'Series':<22} {'n':>5} {'Comp':<6} {'Slope':>10} {'PeakFreq':>10} {'Var%':>8}")

    fit_mask = (freqs_ref >= FIT_MIN) & (freqs_ref <= FIT_MAX)

    for label, arr in real_series.items():
        x = zscore(arr)
        imf = emd.sift.sift(x, max_imfs=2)
        total_var = float(np.var(x))
        real_out[label] = {}

        for comp, sig in [("raw", x), ("IMF1", imf[:, 0]), ("IMF2", imf[:, 1])]:
            f, p = welch_psd(sig)
            assert np.allclose(f, freqs_ref), "Frequency grids must match."
            slope = fit_loglog_slope(f, p)
            peak_freq = float(f[int(np.argmax(p))])
            var_pct = 100.0 * float(np.var(sig)) / total_var
            real_out[label][comp] = {"psd": p, "slope": slope}
            rows.append({
                "series": label,
                "kind": "real_financial",
                "n": len(x),
                "n_realisations": 1,
                "component": comp,
                "target_slope": np.nan,
                "avg_psd_slope": round(slope, 4),
                "slope_mean": np.nan,
                "slope_std": np.nan,
                "slope_p025": np.nan,
                "slope_p975": np.nan,
                "peak_freq": round(peak_freq, 4),
                "var_share_pct": round(var_pct, 2),
            })
            print(f"{label:<22} {len(x):>5} {comp:<6} {slope:>+10.4f} {peak_freq:>10.4f} {var_pct:>7.2f}%")

    print("\nLog10-PSD RMSE over [0.02, 0.45] vs. mean noise IMF spectra:")
    print(f"{'Series':<22} {'Comp':<6} {'white':>9} {'pink':>9} {'brown':>9} {'blue':>9}  {'Closest':<8}")
    for label in real_series:
        for comp in ("IMF1", "IMF2"):
            p_real = np.log10(np.maximum(real_out[label][comp]["psd"][fit_mask], 1e-20))
            dists = {}
            for noise_name, _ in NOISE_SPECS:
                p_noise = np.log10(np.maximum(bench[noise_name][comp]["avg"][fit_mask], 1e-20))
                dists[noise_name] = float(np.sqrt(np.mean((p_real - p_noise) ** 2)))
            closest = min(dists, key=dists.get)
            print(
                f"{label:<22} {comp:<6} "
                f"{dists['white']:>9.4f} {dists['pink']:>9.4f} {dists['brown']:>9.4f} {dists['blue']:>9.4f}  {closest:<8}"
            )

    return real_out, rows


def make_figures(
    freqs: np.ndarray,
    bench: dict[str, dict[str, object]],
    real_out: dict[str, dict[str, object]],
    table: pd.DataFrame,
) -> None:
    """Save the three summary PNG figures under docs/figures/."""
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)
    pos = freqs > 0
    f_pos = freqs[pos]

    # Figure 1: Synthetic noise benchmarks (Raw, IMF 1, IMF 2)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharex=True, sharey=True)
    for ax, comp, title in zip(axes, ("raw", "IMF1", "IMF2"), ("Raw (verified 1/f^beta)", "IMF 1", "IMF 2")):
        for name, _ in NOISE_SPECS:
            color = NOISE_COLORS[name]
            d = bench[name][comp]
            ax.loglog(f_pos, d["avg"][pos], color=color, lw=1.8, label=f"{name} (slope {d['avg_slope']:+.2f})")
            ax.fill_between(f_pos, d["p05"][pos], d["p95"][pos], color=color, alpha=0.14)
        ax.axvspan(FIT_MIN, FIT_MAX, color="gray", alpha=0.07)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Frequency (cycles/day)")
        ax.legend(fontsize=8, loc="lower left")
        ax.grid(True, which="both", alpha=0.2)
    axes[0].set_ylabel("Welch PSD")
    fig.suptitle("Colored-noise benchmarks: Raw verification and EMD IMF 1-2 spectra (n=2048, 200 realisations)")
    fig.tight_layout()
    fig.savefig(OUT_FIGURES / "emd_noise_benchmarks.png", dpi=150)
    plt.close(fig)

    # Figure 2: Real SPX / VIX IMF 1 & IMF 2 overlaid on noise envelopes
    real_names = ["SPX log return", "SPX absolute return", "VIX log change"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True, sharey=True)
    for r_idx, comp in enumerate(("IMF1", "IMF2")):
        for c_idx, r_name in enumerate(real_names):
            ax = axes[r_idx, c_idx]
            for name, _ in NOISE_SPECS:
                color = NOISE_COLORS[name]
                d = bench[name][comp]
                ax.loglog(f_pos, d["avg"][pos], color=color, lw=1.2, alpha=0.85, label=name if (r_idx == 0 and c_idx == 0) else None)
                ax.fill_between(f_pos, d["p05"][pos], d["p95"][pos], color=color, alpha=0.10)
            p_real = real_out[r_name][comp]["psd"]
            s_real = real_out[r_name][comp]["slope"]
            ax.loglog(f_pos, p_real[pos], color="black", lw=2.0, label=f"{r_name} ({s_real:+.2f})")
            ax.axvspan(FIT_MIN, FIT_MAX, color="gray", alpha=0.07)
            if r_idx == 0:
                ax.set_title(r_name, fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(f"{comp} Welch PSD")
            if r_idx == 1:
                ax.set_xlabel("Frequency (cycles/day)")
            ax.legend(fontsize=7.5, loc="lower left")
            ax.grid(True, which="both", alpha=0.2)
    fig.suptitle("SPX / VIX IMF 1 & IMF 2 spectra vs. colored-noise benchmarks (5-95% bands)")
    fig.tight_layout()
    fig.savefig(OUT_FIGURES / "emd_real_vs_noise.png", dpi=150)
    plt.close(fig)

    # Figure 3: Log-log PSD slope comparison across components
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    order = ["blue", "white", "pink", "brown", "SPX log return", "SPX absolute return", "VIX log change"]
    y_pos = np.arange(len(order))
    for ax, comp in zip(axes, ("raw", "IMF1", "IMF2")):
        sub = table[table["component"] == comp].set_index("series").loc[order]
        for idx, name in enumerate(order):
            row = sub.loc[name]
            if row["kind"] == "synthetic_noise":
                c = NOISE_COLORS[name]
                lo = row["slope_mean"] - row["slope_p025"]
                hi = row["slope_p975"] - row["slope_mean"]
                ax.errorbar(row["slope_mean"], idx, xerr=[[lo], [hi]], fmt="o", color=c, capsize=3, ms=6)
            else:
                ax.plot(row["avg_psd_slope"], idx, "D", color="black", ms=6)
        ax.axvline(0.0, color="gray", ls=":", lw=1)
        ax.set_title(f"{comp} log-log PSD slope", fontsize=10)
        ax.set_xlabel("Log-log slope on f in [0.02, 0.45]")
        ax.grid(True, axis="x", alpha=0.25)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(order)
    axes[0].invert_yaxis()
    fig.suptitle("Welch PSD log-log slopes: noise benchmarks (mean & 2.5-97.5% band) vs. SPX/VIX")
    fig.tight_layout()
    fig.savefig(OUT_FIGURES / "emd_noise_slopes_summary.png", dpi=150)
    plt.close(fig)


def main() -> None:
    warnings.filterwarnings("ignore", message=".*'where' used without 'out'.*")
    freqs, bench, noise_rows = verify_and_run_noise_benchmarks()
    real_out, real_rows = run_real_series(freqs, bench)
    table = pd.DataFrame(noise_rows + real_rows)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_RESULTS / "emd_noise_slopes.csv"
    table.to_csv(csv_path, index=False)
    make_figures(freqs, bench, real_out, table)
    print(f"\nSaved {csv_path.relative_to(REPO_ROOT)} ({len(table)} rows) and 3 figures in docs/figures/.")


if __name__ == "__main__":
    main()
