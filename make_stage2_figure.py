import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

table = pd.read_csv("docs/results/granger_stress.csv")
os.makedirs("docs/figures", exist_ok=True)
regimes = list(table["errors"].unique())


def panel_figure(coupling, ylabel, title, filename, ideal=None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, regime in zip(axes, regimes):
        sub = table[(table["errors"] == regime) & (table["coupling"] == coupling)].sort_values("n")
        ax.plot(sub["n"], sub["classical_F"], "o-", label="classical F")
        ax.plot(sub["n"], sub["robust_Wald"], "s--", label="robust Wald")
        if ideal is not None:
            ax.axhline(ideal, color="gray", ls=":", label=f"nominal {ideal}%")
        ax.set_xscale("log")
        ax.set_xticks(sub["n"])
        ax.set_xticklabels(sub["n"])
        ax.set_title(regime, fontsize=10)
        ax.set_xlabel("Sample size n")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f"docs/figures/{filename}", dpi=150)
    plt.close(fig)


panel_figure(0.0, "False-positive rate (%)", "Granger test with no true link: how often it falsely rejects at 5%",
             "fig7_granger_false_positive.png", ideal=5)
panel_figure(0.2, "Power (%)", "Granger test with a true link (coupling 0.2): how often it detects it",
             "fig8_granger_power.png")
print("saved fig7_granger_false_positive.png and fig8_granger_power.png in docs/figures")