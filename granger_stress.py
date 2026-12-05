import os
import numpy as np
import pandas as pd
from scipy import stats

MAXLAG = 8
N_RUNS = 500
LEVELS = [("constant variance", "none"), ("volatility clustering", "arch"), ("variance tied to X", "shared")]
SIZES = [100, 250, 500, 1000]
COUPLINGS = [0.0, 0.2]            # 0.0 = no X->Y link (false positives); 0.2 = true link (power)


def shocks(n, rng, clustered):
    """Standard-size shocks; if clustered, ARCH(1): variance depends on the previous squared shock (variance 1 overall)."""
    z = rng.normal(size=n)
    if clustered in (False, "none", "shared"):
        return z
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = np.sqrt(0.5 + 0.5 * e[t - 1] ** 2) * z[t]
    return e


def simulate(n, c, clustered, rng, burn=100):
    ex, ey = shocks(n + burn, rng, clustered), shocks(n + burn, rng, clustered)
    x = np.zeros(n + burn)
    y = np.zeros(n + burn)
    for t in range(1, n + burn):
        x[t] = 0.6 * x[t - 1] + ex[t]
        scale = np.sqrt(0.3 + 0.5 * x[t - 1] ** 2) if clustered == "shared" else 1.0   # Y's shock size depends on X
        y[t] = c * x[t - 1] + 0.3 * y[t - 1] + scale * ey[t]
    return x[burn:], y[burn:]


def lag_matrices(target, source, p, start):
    T = len(target)
    Y = target[start:]
    own = np.column_stack([target[start - k:T - k] for k in range(1, p + 1)])
    other = np.column_stack([source[start - k:T - k] for k in range(1, p + 1)])
    return Y, np.hstack([np.ones((len(Y), 1)), own]), np.hstack([np.ones((len(Y), 1)), own, other])


def bic_choice(y, x):
    values = []
    for p in range(1, MAXLAG + 1):
        Y, _, Xu = lag_matrices(y, x, p, MAXLAG)
        resid = Y - Xu @ np.linalg.lstsq(Xu, Y, rcond=None)[0]
        n, k = len(Y), Xu.shape[1]
        values.append(n * np.log(resid @ resid / n) + k * np.log(n))
    return int(np.argmin(values)) + 1


def tests(y, x, p):
    """Return p-values of (classical F, heteroskedasticity-robust Wald) for H0: the p lags of X add nothing."""
    Y, Xr, Xu = lag_matrices(y, x, p, p)
    beta = np.linalg.lstsq(Xu, Y, rcond=None)[0]
    resid = Y - Xu @ beta
    rss_u = float(resid @ resid)
    rss_r = float(((Y - Xr @ np.linalg.lstsq(Xr, Y, rcond=None)[0]) ** 2).sum())
    df2 = len(Y) - Xu.shape[1]
    F = ((rss_r - rss_u) / p) / (rss_u / df2)
    p_f = 1 - stats.f.cdf(F, p, df2)

    XtX_inv = np.linalg.inv(Xu.T @ Xu)
    leverage = np.einsum("ij,jk,ik->i", Xu, XtX_inv, Xu)
    w = resid ** 2 / (1 - leverage) ** 2                              # HC3 weights
    V = XtX_inv @ (Xu.T * w) @ Xu @ XtX_inv
    idx = slice(1 + p, 1 + 2 * p)                                     # coefficients on the X lags
    b = beta[idx]
    W = float(b @ np.linalg.solve(V[idx, idx], b))
    return p_f, 1 - stats.chi2.cdf(W, p)


print(f"Rejection rate at the 5% level, {N_RUNS} runs per cell, lag p chosen by BIC (max {MAXLAG})")
print("Cells with coupling 0.0 are FALSE-POSITIVE rates (ideal 5%). Cells with coupling 0.2 are POWER (higher is better).")
print(f"{'errors':<22}{'n':>6}{'coupling':>10}{'classical F':>14}{'robust Wald':>14}")
rows = []
for label, clustered in LEVELS:
    for n in SIZES:
        for c in COUPLINGS:
            rng = np.random.default_rng(1000 + n + int(c * 10))
            rej_f = rej_w = 0
            for _ in range(N_RUNS):
                x, y = simulate(n, c, clustered, rng)
                p = bic_choice(y, x)
                pf, pw = tests(y, x, p)
                rej_f += pf < 0.05
                rej_w += pw < 0.05
            rate_f, rate_w = 100 * rej_f / N_RUNS, 100 * rej_w / N_RUNS
            rows.append({"errors": label, "n": n, "coupling": c, "classical_F": rate_f, "robust_Wald": rate_w})
            print(f"{label:<22}{n:>6}{c:>10.1f}{rate_f:>13.1f}%{rate_w:>13.1f}%")

os.makedirs("docs/results", exist_ok=True)
pd.DataFrame(rows).to_csv("docs/results/granger_stress.csv", index=False)
print("saved docs/results/granger_stress.csv")