import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.dfa import dfa_exponent, default_scales

OUT = "docs/figures"
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(0)
n = 5000
scales = default_scales(n)
white = rng.normal(size=n)
e = rng.normal(size=n + 500)
a = np.zeros(n + 500)
for i in range(1, n + 500):
    a[i] = 0.9 * a[i - 1] + e[i]
a = a[500:]
walk = np.cumsum(white)
trend = white + 0.002 * np.arange(n)

# Figure 1: the four simulated series
fig, axs = plt.subplots(4, 1, figsize=(8, 8), sharex=True)
panels = [("White noise", white),
          ("Random walk (cumulative sum of the white noise)", walk),
          ("AR(1), phi = 0.9", a),
          ("White noise + linear trend (0.002 per step)", trend)]
for ax, (name, s) in zip(axs, panels):
    ax.plot(s[:1000], lw=0.8)
    ax.set_title(name, fontsize=10, loc="left")
axs[-1].set_xlabel("Time step (first 1,000 of 5,000 points shown)")
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_series_used.png", dpi=150)
plt.close(fig)

# Figure 2: worked example
x = np.array([2, 4, 3, 5, 4, 6, 5, 7], dtype=float)
profile = np.cumsum(x - x.mean())
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
axs[0].plot(range(1, 9), x, "o-")
axs[0].axhline(x.mean(), color="gray", ls="--", label="mean = 4.5")
axs[0].set_title("The 8 numbers", fontsize=10)
axs[0].set_xlabel("Position")
axs[0].legend()
axs[1].plot(range(1, 9), profile, "o-", label="profile")
t = np.arange(4)
for k, color in enumerate(["tab:red", "tab:green"]):
    seg = profile[4 * k:4 * k + 4]
    coef = np.polyfit(t, seg, 1)
    axs[1].plot(range(4 * k + 1, 4 * k + 5), np.polyval(coef, t), "-", color=color, lw=2,
                label=f"window {k + 1} fitted line")
axs[1].set_title("Profile, two windows, fitted lines", fontsize=10)
axs[1].set_xlabel("Position")
axs[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_worked_example.png", dpi=150)
plt.close(fig)

# Figure 3: baseline log-log plot
fig, ax = plt.subplots(figsize=(7, 5))
for name, s in {"White noise": white, "Random walk": walk, "AR(1), phi=0.9": a}.items():
    r = dfa_exponent(s, scales, order=1)
    ax.loglog(r["scales"], r["fluctuation"], "o", label=f"{name} (alpha = {r['alpha']:.2f})")
    ax.loglog(r["scales"], np.exp(r["intercept"]) * r["scales"] ** r["alpha"], "-", alpha=0.5)
ax.set_xlabel("Window size s")
ax.set_ylabel("Fluctuation F(s)")
ax.set_title("DFA-1 baseline on simulated series (n = 5000)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_dfa_baseline.png", dpi=150)
plt.close(fig)

# Figure 4: effect of a linear trend and detrending order
fig, ax = plt.subplots(figsize=(7, 5))
for order, color in [(1, "tab:red"), (2, "tab:green")]:
    r = dfa_exponent(trend, scales, order)
    ax.loglog(r["scales"], r["fluctuation"], "o", color=color,
              label=f"Trend + noise, DFA-{order} (alpha = {r['alpha']:.2f})")
    ax.loglog(r["scales"], np.exp(r["intercept"]) * r["scales"] ** r["alpha"], "-", color=color, alpha=0.5)
r = dfa_exponent(white, scales, 1)
ax.loglog(r["scales"], r["fluctuation"], "x", color="gray",
          label=f"Noise without trend, DFA-1 (alpha = {r['alpha']:.2f})")
ax.set_xlabel("Window size s")
ax.set_ylabel("Fluctuation F(s)")
ax.set_title("Effect of a linear trend and of the detrending order")
ax.legend(fontsize=9)
fig.tight_layout()
fig.savefig(f"{OUT}/fig4_trend_order.png", dpi=150)
plt.close(fig)

print("saved 4 figures in", OUT)