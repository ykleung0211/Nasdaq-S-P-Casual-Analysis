"""Compare EMD end-effect handling and test Granger/TE/CCM on EMD middle modes vs. raw series."""

from __future__ import annotations

import contextlib
import io
import sys
import warnings
from pathlib import Path

import emd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import AnalysisConfig, PreprocessingConfig, download_yfinance_series, run_analysis_pipeline

OUT_RESULTS = REPO_ROOT / "docs" / "results"
OUT_FIGURES = REPO_ROOT / "docs" / "figures"


def _rmse(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(arr ** 2)))


def run_end_effect_study() -> pd.DataFrame:
    """Compare five boundary-handling strategies on a known 3-component synthetic signal."""
    fs = 500
    seconds = 6
    t = np.linspace(0, seconds, seconds * fs, endpoint=False)
    true_imf1 = np.sin(2.0 * np.pi * 6.0 * t)
    true_imf2 = 1.5 * np.cos(2.0 * np.pi * 1.0 * t)
    true_res = 0.25 * t
    x = true_imf1 + true_imf2 + true_res

    pad = int(0.10 * len(t))
    edge_mask = np.zeros(len(t), dtype=bool)
    edge_mask[:pad] = True
    edge_mask[-pad:] = True
    mid_mask = ~edge_mask

    def _sift_mirror(sig: np.ndarray) -> np.ndarray:
        x_pad = np.pad(sig, pad, mode="reflect")
        return emd.sift.sift(x_pad)[pad:-pad]

    methods = [
        ("rilling", lambda s: emd.sift.sift(s)),
        (
            "numpypad_edge",
            lambda s: emd.sift.sift(
                s,
                extrema_opts={
                    "method": "numpypad",
                    "pad_width": 2,
                    "mag_pad_opts": {"mode": "edge"},
                    "loc_pad_opts": {"mode": "reflect", "reflect_type": "odd"},
                },
            ),
        ),
        (
            "numpypad_median",
            lambda s: emd.sift.sift(
                s,
                extrema_opts={
                    "method": "numpypad",
                    "pad_width": 2,
                    "mag_pad_opts": {"mode": "median", "stat_length": 2},
                    "loc_pad_opts": {"mode": "reflect", "reflect_type": "odd"},
                },
            ),
        ),
        (
            "numpypad_zero",
            lambda s: emd.sift.sift(
                s,
                extrema_opts={
                    "method": "numpypad",
                    "pad_width": 2,
                    "mag_pad_opts": {"mode": "constant", "constant_values": 0},
                    "loc_pad_opts": {"mode": "reflect", "reflect_type": "odd"},
                },
            ),
        ),
        ("mirror_ext_10pct", _sift_mirror),
    ]

    rows: list[dict[str, object]] = []
    err_curves: dict[str, np.ndarray] = {}

    print("=" * 84, flush=True)
    print("PART A: END-EFFECT HANDLING ON 3-COMPONENT SYNTHETIC SIGNAL (n=3000, 10% edge)")
    print("=" * 84, flush=True)
    print(f"{'Method':<18} {'Comp':<8} {'EdgeRMSE':>10} {'MidRMSE':>10} {'Edge/Mid':>10} {'MaxEdgeErr':>12}", flush=True)

    for method_name, fn in methods:
        imf = fn(x)
        comp_map = [
            ("IMF1", imf[:, 0], true_imf1),
            ("IMF2", imf[:, 1], true_imf2),
            ("Residue", imf[:, 2:].sum(axis=1), true_res),
        ]
        err_curves[method_name] = imf[:, 1] - true_imf2
        for comp_name, est, truth in comp_map:
            err = est - truth
            edge_r = _rmse(err[edge_mask])
            mid_r = _rmse(err[mid_mask])
            ratio = edge_r / mid_r if mid_r > 0 else np.nan
            max_edge = float(np.max(np.abs(err[edge_mask])))
            rows.append({
                "method": method_name,
                "component": comp_name,
                "n_imfs": int(imf.shape[1]),
                "edge_rmse": round(edge_r, 6),
                "interior_rmse": round(mid_r, 6),
                "edge_to_interior_ratio": round(ratio, 2),
                "max_edge_abs_err": round(max_edge, 6),
            })
            print(
                f"{method_name:<18} {comp_name:<8} {edge_r:>10.6f} {mid_r:>10.6f} "
                f"{ratio:>10.2f} {max_edge:>12.6f}",
                flush=True,
            )

    df = pd.DataFrame(rows)

    # Plot Part A comparison figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.2))
    method_names = [m[0] for m in methods]
    xs = np.arange(len(method_names))
    w = 0.2
    sub1 = df[df["component"] == "IMF1"].set_index("method").loc[method_names]
    sub2 = df[df["component"] == "IMF2"].set_index("method").loc[method_names]

    ax1.bar(xs - 1.5 * w, sub1["edge_rmse"], w, label="IMF 1 edge (first/last 10%)", color="#4c72b0")
    ax1.bar(xs - 0.5 * w, sub1["interior_rmse"], w, label="IMF 1 interior (middle 80%)", color="#9ecae1")
    ax1.bar(xs + 0.5 * w, sub2["edge_rmse"], w, label="IMF 2 edge (first/last 10%)", color="#dd8452")
    ax1.bar(xs + 1.5 * w, sub2["interior_rmse"], w, label="IMF 2 interior (middle 80%)", color="#fdae6b")
    ax1.set_yscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(method_names)
    ax1.set_ylabel("RMSE (log scale)")
    ax1.set_title("Edge (10% ends) vs. Interior (80% middle) RMSE across boundary strategies")
    ax1.legend(ncol=2, fontsize=8)
    ax1.grid(True, axis="y", which="both", alpha=0.25)

    for m_name, col, ls in [
        ("numpypad_zero", "#d62728", "-"),
        ("rilling", "#1f77b4", "-"),
        ("mirror_ext_10pct", "#2ca02c", "--"),
    ]:
        ax2.plot(t, err_curves[m_name], color=col, ls=ls, lw=1.2, label=m_name)
    ax2.axvspan(0, t[pad], color="orange", alpha=0.12, label="Discarded 10% edge zones")
    ax2.axvspan(t[-pad], t[-1], color="orange", alpha=0.12)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("IMF 2 error (est - truth)")
    ax2.set_title("IMF 2 error across time: boundary distortion vs. clean interior")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_FIGURES / "emd_end_effects_comparison.png", dpi=150)
    plt.close(fig)
    return df


def _extract_middle_modes(series: pd.Series) -> tuple[pd.Series, int, float]:
    """Drop IMF 1, IMF 2, and final monotonic residue; return summed middle modes."""
    arr = series.to_numpy(dtype=float)
    z = (arr - arr.mean()) / arr.std()
    imf = emd.sift.sift(z)
    if imf.shape[1] < 4:
        raise RuntimeError(f"Expected >= 4 components for middle-mode extraction, got {imf.shape[1]}.")
    mid = imf[:, 2:-1].sum(axis=1)
    retained_var_pct = 100.0 * float(np.var(mid)) / float(np.var(z))
    return pd.Series(mid, index=series.index, name=series.name), int(imf.shape[1]), retained_var_pct


def _run_silent_pipeline(s1: pd.Series, s2: pd.Series, l1: str, l2: str) -> dict[str, object]:
    pre_cfg = PreprocessingConfig(base_representation="raw", standardize=True)
    ana_cfg = AnalysisConfig(
        run_adf_check=True,
        auto_difference_if_nonstationary=True,
        run_lagged_cross_correlation=False,
        run_dtw=False,
        run_granger=True,
        granger_maxlag=5,
        run_granger_surrogates=True,
        run_te=True,
        te_max_lag=2,
        te_max_embed_dim=3,
        run_te_surrogates=True,
        run_ccm=True,
        ccm_max_lag=2,
        ccm_max_embed_dim=2,
        run_ccm_convergence=False,
        run_ccm_surrogates=True,
        surrogate_method="circular_shift",
        n_surrogates=20,
        surrogate_seed=0,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        return run_analysis_pipeline(s1, s2, l1, l2, preprocessing_config=pre_cfg, analysis_config=ana_cfg)


def run_middle_mode_causality_study() -> pd.DataFrame:
    """Compare raw vs. EMD middle modes (drop IMF1, IMF2, residue) using Granger, TE, CCM."""
    # Pair 1: Synthetic unidirectional Linear VAR (X -> Y)
    np.random.seed(0)
    n_lin = 1000
    x_lin = np.zeros(n_lin)
    y_lin = np.zeros(n_lin)
    for idx in range(2, n_lin):
        x_lin[idx] = 0.6 * x_lin[idx - 1] + np.random.normal(scale=1.0)
        y_lin[idx] = 0.5 * x_lin[idx - 1] + 0.3 * y_lin[idx - 1] + np.random.normal(scale=1.0)
    lin_x = pd.Series(x_lin, name="X")
    lin_y = pd.Series(y_lin, name="Y")

    # Pair 2: Real SPX vs. VIX daily log returns (2015-2024)
    pair = download_yfinance_series("^GSPC", "^VIX", "2015-01-01", "2024-12-31", name_one="SPX", name_two="VIX")
    spx_ret = np.log(pair.left).diff().dropna()
    vix_chg = np.log(pair.right).diff().dropna()
    common_idx = spx_ret.index.intersection(vix_chg.index)
    spx_ret = spx_ret.loc[common_idx]
    vix_chg = vix_chg.loc[common_idx]

    datasets = [
        ("linear_var", "X", "Y", lin_x, lin_y),
        ("spx_vix", "SPX", "VIX", spx_ret, vix_chg),
    ]

    rows: list[dict[str, object]] = []
    print("\n" + "=" * 84, flush=True)
    print("PART B: GRANGER / TE / CCM — RAW vs. EMD MIDDLE MODES (DROP IMF1, IMF2, RESIDUE)")
    print("=" * 84, flush=True)

    for ds_name, l1, l2, s1, s2 in datasets:
        mid1, n_imfs1, var1 = _extract_middle_modes(s1)
        mid2, n_imfs2, var2 = _extract_middle_modes(s2)
        trim = int(0.05 * len(mid1))

        variants = [
            ("raw", s1, s2, None, 100.0, 100.0),
            ("emd_middle", mid1, mid2, (n_imfs1, n_imfs2), var1, var2),
            ("emd_middle_trim5pct", mid1.iloc[trim:-trim], mid2.iloc[trim:-trim], (n_imfs1, n_imfs2), var1, var2),
        ]

        print(
            f"\nDataset: {ds_name} ({l1} vs {l2}, n={len(s1)}) | "
            f"IMFs: {n_imfs1}/{n_imfs2} | retained middle var%: {var1:.2f}% / {var2:.2f}%",
            flush=True,
        )
        print(
            f"{'Variant':<21} {'Metric':<8} {'Dir':<10} {'Score':>10} {'Eff':>10} {'p_circ':>8} {'n_obs':>6}",
            flush=True,
        )

        for var_name, v1, v2, imf_counts, rv1, rv2 in variants:
            res = _run_silent_pipeline(v1, v2, l1, l2)
            surr = res["surrogates"]
            for metric in ("granger", "te", "ccm"):
                for dir_key, dir_label in (("one_to_two", f"{l1}->{l2}"), ("two_to_one", f"{l2}->{l1}")):
                    sr = surr[metric][dir_key]["circular_shift"]
                    rows.append({
                        "dataset": ds_name,
                        "variant": var_name,
                        "n_obs": int(len(v1)),
                        "n_imfs_left": np.nan if imf_counts is None else imf_counts[0],
                        "n_imfs_right": np.nan if imf_counts is None else imf_counts[1],
                        "retained_var_left_pct": round(rv1, 2),
                        "retained_var_right_pct": round(rv2, 2),
                        "metric": metric,
                        "direction_key": dir_key,
                        "direction": dir_label,
                        "real": round(float(sr.real), 6),
                        "effective": round(float(sr.effective), 6),
                        "p_value": round(float(sr.p_value), 4),
                    })
                    print(
                        f"{var_name:<21} {metric:<8} {dir_label:<10} "
                        f"{sr.real:>10.4f} {sr.effective:>10.4f} {sr.p_value:>8.4f} {len(v1):>6}",
                        flush=True,
                    )

    df = pd.DataFrame(rows)

    # Plot Part B summary figure
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    variants_order = ["raw", "emd_middle", "emd_middle_trim5pct"]
    ds_titles = [("linear_var", "Linear VAR (truth: X -> Y)"), ("spx_vix", "SPX / VIX log returns (2015-2024)")]
    metrics = [("granger", "Granger max F"), ("te", "Ordinal TE"), ("ccm", "CCM skill")]

    for r_idx, (ds_name, ds_title) in enumerate(ds_titles):
        for c_idx, (m_key, m_label) in enumerate(metrics):
            ax = axes[r_idx, c_idx]
            sub = df[(df["dataset"] == ds_name) & (df["metric"] == m_key)]
            fwd = sub[sub["direction_key"] == "one_to_two"].set_index("variant").loc[variants_order]
            rev = sub[sub["direction_key"] == "two_to_one"].set_index("variant").loc[variants_order]
            xs = np.arange(len(variants_order))
            w = 0.34
            b1 = ax.bar(xs - w / 2, fwd["real"], w, label=fwd["direction"].iloc[0], color="#4c72b0")
            b2 = ax.bar(xs + w / 2, rev["real"], w, label=rev["direction"].iloc[0], color="#dd8452")
            for bar, pv in zip(b1, fwd["p_value"]):
                if pv < 0.05:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), "*", ha="center", va="bottom", fontsize=11)
            for bar, pv in zip(b2, rev["p_value"]):
                if pv < 0.05:
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), "*", ha="center", va="bottom", fontsize=11)
            ax.set_xticks(xs)
            ax.set_xticklabels(["raw", "middle", "middle\n(5% trim)"], fontsize=8)
            if r_idx == 0:
                ax.set_title(m_label, fontsize=10)
            if c_idx == 0:
                ax.set_ylabel(ds_title, fontsize=9)
            ax.legend(fontsize=8)
            ax.grid(True, axis="y", alpha=0.25)

    fig.suptitle("Causality on raw vs. EMD middle modes (* denotes circular-shift p < 0.05, 20 surrogates)")
    fig.tight_layout()
    fig.savefig(OUT_FIGURES / "emd_middle_causality.png", dpi=150)
    plt.close(fig)
    return df


def main() -> None:
    warnings.filterwarnings("ignore", message=".*'where' used without 'out'.*")
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)
    OUT_FIGURES.mkdir(parents=True, exist_ok=True)

    df_end = run_end_effect_study()
    df_end.to_csv(OUT_RESULTS / "emd_end_effects.csv", index=False)

    df_caus = run_middle_mode_causality_study()
    df_caus.to_csv(OUT_RESULTS / "emd_middle_causality.csv", index=False)

    print("\n" + "=" * 84, flush=True)
    print("FUTURE-DATA / CAUSALITY NOTE FOR OFFLINE EMD", flush=True)
    print("=" * 84, flush=True)
    print(
        "Standard offline EMD USES FUTURE DATA: extrema detection at t checks t+1, "
        "cubic splines depend on all future extrema t' > t, and repeated sifting propagates "
        "future information backward. Keep this in mind when interpreting reverse-direction "
        "scores after EMD filtering.",
        flush=True,
    )
    print("Saved docs/results/emd_end_effects.csv, docs/results/emd_middle_causality.csv, and 2 PNGs.", flush=True)


if __name__ == "__main__":
    main()
