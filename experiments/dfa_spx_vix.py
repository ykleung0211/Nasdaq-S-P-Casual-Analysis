import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dfa import dfa_exponent, default_scales

SAMPLES = {"full 2015-2024": ("2015-01-01", "2024-12-31"),
           "calm 2017": ("2017-01-01", "2017-12-31"),
           "stress 2020": ("2020-01-01", "2020-12-31")}
N_SHUFFLES = 100
OUT_FIG, OUT_TAB = "docs/figures", "docs/results"


def load_prices():
    from src.data_loader import download_yfinance_series
    pair = download_yfinance_series("^GSPC", "^VIX", "2015-01-01", "2024-12-31",
                                    name_one="SP 500", name_two="VIX")
    return pair.left, pair.right


def build_series(spx, vix):
    spx_ret = np.log(spx).diff().dropna()
    vix_chg = np.log(vix).diff().dropna()
    return {"SPX log return": spx_ret,
            "SPX absolute return": spx_ret.abs(),
            "VIX log change": vix_chg}


def analyse(series_dict, seed=0):
    rng = np.random.default_rng(seed)
    rows, curves = [], {}
    for sample, (start, end) in SAMPLES.items():
        for name, s in series_dict.items():
            x = s.loc[start:end].to_numpy()
            scales = default_scales(len(x))
            r1 = dfa_exponent(x, scales, 1)
            r2 = dfa_exponent(x, scales, 2)
            null = np.array([dfa_exponent(rng.permutation(x), scales, 1)["alpha"] for _ in range(N_SHUFFLES)])
            lo, hi = np.percentile(null, [2.5, 97.5])
            rows.append({"sample": sample, "series": name, "n": len(x),
                         "alpha_order1": round(r1["alpha"], 3), "alpha_order2": round(r2["alpha"], 3),
                         "shuffle_mean": round(null.mean(), 3), "shuffle_2.5%": round(lo, 3),
                         "shuffle_97.5%": round(hi, 3),
                         "outside_band": bool(r1["alpha"] < lo or r1["alpha"] > hi)})
            curves[(sample, name)] = r1
    return pd.DataFrame(rows), curves


def make_figures(table, curves):
    os.makedirs(OUT_FIG, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    for (sample, name), r in curves.items():
        if sample != "full 2015-2024":
            continue
        ax.loglog(r["scales"], r["fluctuation"], "o", label=f"{name} (alpha = {r['alpha']:.2f})")
        ax.loglog(r["scales"], np.exp(r["intercept"]) * r["scales"] ** r["alpha"], "-", alpha=0.5)
    ax.set_xlabel("Window size s (trading days)")
    ax.set_ylabel("Fluctuation F(s)")
    ax.set_title("DFA-1, SPX and VIX, 2015-2024")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT_FIG}/fig5_dfa_real_full.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    names = list(table["series"].unique())
    samples = list(table["sample"].unique())
    width = 0.25
    for j, sample in enumerate(samples):
        sub = table[table["sample"] == sample].set_index("series").loc[names]
        xs = np.arange(len(names)) + (j - 1) * width
        ax.bar(xs, sub["alpha_order1"], width, label=sample)
        ax.errorbar(xs, (sub["shuffle_2.5%"] + sub["shuffle_97.5%"]) / 2,
                    yerr=(sub["shuffle_97.5%"] - sub["shuffle_2.5%"]) / 2,
                    fmt="none", ecolor="black", capsize=3)
    ax.axhline(0.5, color="gray", ls="--")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("alpha (DFA-1)")
    ax.set_title("alpha by sample; black bars = 95% band from 100 shuffles (no memory)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT_FIG}/fig6_dfa_real_by_regime.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    spx, vix = load_prices()
    table, curves = analyse(build_series(spx, vix))
    os.makedirs(OUT_TAB, exist_ok=True)
    table.to_csv(f"{OUT_TAB}/dfa_real_data.csv", index=False)
    make_figures(table, curves)
    print(table.to_string(index=False))