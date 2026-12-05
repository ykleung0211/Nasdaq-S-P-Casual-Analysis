import numpy as np
from scipy import stats

MAXLAG = 8
H = 10                      # number of residual autocorrelation lags used in Ljung-Box


def simulate(system, n, rng):
    """A: X->Y lag 1, Y has 1 own lag.  E: Y has 2 own lags (needs p >= 2).  G: like A but Y's shocks have volatility clustering."""
    x = np.zeros(n)
    y = np.zeros(n)
    eps_prev = 0.0
    for t in range(2, n):
        x[t] = 0.6 * x[t - 1] + rng.normal()
        if system == "A":
            y[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + rng.normal()
        elif system == "E":
            y[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + 0.4 * y[t - 2] + rng.normal()
        else:
            eps = np.sqrt(0.5 + 0.5 * eps_prev ** 2) * rng.normal()      # ARCH(1) shocks
            y[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + eps
            eps_prev = eps
    return x, y


def design(target, source, p, maxlag=MAXLAG):
    T = len(target)
    Y = target[maxlag:]
    own = np.column_stack([target[maxlag - k:T - k] for k in range(1, p + 1)])
    other = np.column_stack([source[maxlag - k:T - k] for k in range(1, p + 1)])
    return Y, np.hstack([np.ones((len(Y), 1)), own, other])


def fit(target, source, p):
    """Fit Y on p own lags and p lags of X; return residuals and BIC."""
    Y, X = design(target, source, p)
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    resid = Y - X @ beta
    n, k = len(Y), X.shape[1]
    bic = n * np.log((resid @ resid) / n) + k * np.log(n)
    return resid, bic


def ljung_box(r, h, model_df):
    """Ljung-Box test: are the first h autocorrelations of r jointly zero? Returns (Q, p-value)."""
    r = r - r.mean()
    n = len(r)
    denom = np.sum(r * r)
    rho = np.array([np.sum(r[k:] * r[:-k]) / denom for k in range(1, h + 1)])
    Q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, h + 1)))
    return Q, 1 - stats.chi2.cdf(Q, h - model_df), rho


def best_p_by_bic(y, x):
    return int(np.argmin([fit(y, x, p)[1] for p in range(1, MAXLAG + 1)])) + 1


# Part 1: one run of each system, with the lag order the user would choose
print("Part 1: one run, n = 1000. Ljung-Box (10 lags) on residuals and on squared residuals")
print("                         p   resid p-value   squared-resid p-value   resid autocorr lags 1-3")
cases = [("A, fixed p = 1", "A", 1), ("E, fixed p = 1 (too few)", "E", 1),
         ("E, p chosen by BIC", "E", None), ("G (clustering), BIC", "G", None)]
for label, system, p in cases:
    x, y = simulate(system, 1000, np.random.default_rng(0))
    p_used = p if p is not None else best_p_by_bic(y, x)
    resid = fit(y, x, p_used)[0]
    _, p_res, rho = ljung_box(resid, H, p_used)
    _, p_sq, _ = ljung_box(resid ** 2, H, 0)
    print(f"{label:<26} {p_used:>2}   {p_res:>12.4f}   {p_sq:>20.4f}   {np.round(rho[:3], 3)}")

# Part 2: how often each check rejects at the 5% level, over 200 runs
print("\nPart 2: 200 runs each, share of runs where the check rejects at 5%")
print("                         resid rejects   squared-resid rejects")
for label, system, p in cases:
    rng = np.random.default_rng(1)
    rej_res = rej_sq = 0
    for _ in range(200):
        x, y = simulate(system, 1000, rng)
        p_used = p if p is not None else best_p_by_bic(y, x)
        resid = fit(y, x, p_used)[0]
        rej_res += ljung_box(resid, H, p_used)[1] < 0.05
        rej_sq += ljung_box(resid ** 2, H, 0)[1] < 0.05
    print(f"{label:<26} {100 * rej_res / 200:>10.1f}%   {100 * rej_sq / 200:>16.1f}%")