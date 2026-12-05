import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import grangercausalitytests

# Same linear system as notebook 01: X drives Y, no feedback
np.random.seed(0)
n = 1000
x = np.zeros(n)
y = np.zeros(n)
for t in range(2, n):
    x[t] = 0.6 * x[t - 1] + np.random.normal(scale=1.0)
    y[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + np.random.normal(scale=1.0)

zscore = lambda v: (v - v.mean()) / v.std(ddof=1)
x, y = zscore(x), zscore(y)


def granger_f(target, source, p):
    """Granger F-test from scratch: does adding p lags of `source` shrink the errors in predicting `target`?"""
    T = len(target)
    Y = target[p:]                                                    # what we predict
    own = np.column_stack([target[p - k:T - k] for k in range(1, p + 1)])   # p lags of the target
    other = np.column_stack([source[p - k:T - k] for k in range(1, p + 1)]) # p lags of the source
    ones = np.ones((T - p, 1))
    X_restricted = np.hstack([ones, own])
    X_unrestricted = np.hstack([ones, own, other])

    def rss(X):
        beta = np.linalg.lstsq(X, Y, rcond=None)[0]
        resid = Y - X @ beta
        return float(resid @ resid)                                   # sum of squared errors

    rss_r, rss_u = rss(X_restricted), rss(X_unrestricted)
    df2 = len(Y) - X_unrestricted.shape[1]                            # rows minus coefficients
    F = ((rss_r - rss_u) / p) / (rss_u / df2)
    return F, 1 - stats.f.cdf(F, p, df2), rss_r, rss_u, df2


def statsmodels_f(target, source, maxlag):
    frame = pd.DataFrame({"target": target, "source": source})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = grangercausalitytests(frame, maxlag=maxlag, verbose=False)
    return {k: v[0]["ssr_ftest"][0] for k, v in res.items()}


F, pv, rss_r, rss_u, df2 = granger_f(y, x, 1)
print("Detail for lag 1, X -> Y")
print(f"  RSS restricted   (Y on its own past)       = {rss_r:.3f}")
print(f"  RSS unrestricted (Y on its own past + X)   = {rss_u:.3f}")
print(f"  df2 = {df2},  F = {F:.4f}")
print()

print("Lag   X->Y scratch  X->Y statsmodels   Y->X scratch  Y->X statsmodels")
sm_xy, sm_yx = statsmodels_f(y, x, 5), statsmodels_f(x, y, 5)
worst = 0.0
for p in range(1, 6):
    f_xy = granger_f(y, x, p)[0]
    f_yx = granger_f(x, y, p)[0]
    worst = max(worst, abs(f_xy - sm_xy[p]), abs(f_yx - sm_yx[p]))
    print(f"{p:>3}   {f_xy:>12.4f}  {sm_xy[p]:>16.4f}   {f_yx:>12.4f}  {sm_yx[p]:>16.4f}")
print(f"\nLargest difference from statsmodels: {worst:.2e}")