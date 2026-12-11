import numpy as np
from scipy import stats

MAXLAG = 8


def simulate(system, n, rng):
    """System A: notebook-01 linear system (true order 1). System B: X affects Y only at lag 3 (true order 3)."""
    x = np.zeros(n)
    y = np.zeros(n)
    for t in range(3, n):
        x[t] = 0.6 * x[t - 1] + rng.normal()
        if system == "A":
            y[t] = 0.5 * x[t - 1] + 0.3 * y[t - 1] + rng.normal()
        else:
            y[t] = 0.5 * x[t - 3] + 0.3 * y[t - 1] + rng.normal()
    return x, y


def design(target, source, p, maxlag=MAXLAG):
    """Rows start at `maxlag` for every p, so models with different p use the SAME observations."""
    T = len(target)
    Y = target[maxlag:]
    own = np.column_stack([target[maxlag - k:T - k] for k in range(1, p + 1)])
    other = np.column_stack([source[maxlag - k:T - k] for k in range(1, p + 1)])
    return Y, np.hstack([np.ones((len(Y), 1)), own, other])


def criteria(target, source, p):
    Y, X = design(target, source, p)
    beta = np.linalg.lstsq(X, Y, rcond=None)[0]
    rss = float(((Y - X @ beta) ** 2).sum())
    n, k = len(Y), X.shape[1]
    base = n * np.log(rss / n)
    return base + 2 * k, base + k * np.log(n)          # AIC, BIC


def granger_f(target, source, p):
    T = len(target)
    Y = target[p:]
    own = np.column_stack([target[p - k:T - k] for k in range(1, p + 1)])
    other = np.column_stack([source[p - k:T - k] for k in range(1, p + 1)])
    one = np.ones((T - p, 1))

    def rss(X):
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        r = Y - X @ b
        return float(r @ r)

    r_r, r_u = rss(np.hstack([one, own])), rss(np.hstack([one, own, other]))
    df2 = len(Y) - (2 * p + 1)
    F = ((r_r - r_u) / p) / (r_u / df2)
    return F, 1 - stats.f.cdf(F, p, df2)


# Part 1: one run of each system, all lags in a table
for system, truth in (("A", 1), ("B", 3)):
    rng = np.random.default_rng(0)
    x, y = simulate(system, 1000, rng)
    print(f"System {system} (true X->Y lag = {truth}), n = 1000, one run, target Y")
    print(" p      AIC      BIC     F(X->Y)   p-value")
    aic, bic, fs = [], [], []
    for p in range(1, MAXLAG + 1):
        a, b = criteria(y, x, p)
        F, pv = granger_f(y, x, p)
        aic.append(a), bic.append(b), fs.append(F)
        print(f"{p:>2} {a:>9.1f} {b:>9.1f} {F:>10.2f}  {pv:>8.4f}")
    print(f"  chosen p: AIC = {int(np.argmin(aic)) + 1}, BIC = {int(np.argmin(bic)) + 1}, max-F = {int(np.argmax(fs)) + 1}\n")

# Part 2: 200 repeated runs, how often each rule picks the true lag
print("200 repeated runs per system (n = 1000): how often each rule picks each p")
for system, truth in (("A", 1), ("B", 3)):
    rng = np.random.default_rng(1)
    picks = {"AIC": [], "BIC": [], "max-F": []}
    for _ in range(200):
        x, y = simulate(system, 1000, rng)
        crit = [criteria(y, x, p) for p in range(1, MAXLAG + 1)]
        picks["AIC"].append(int(np.argmin([c[0] for c in crit])) + 1)
        picks["BIC"].append(int(np.argmin([c[1] for c in crit])) + 1)
        picks["max-F"].append(int(np.argmax([granger_f(y, x, p)[0] for p in range(1, MAXLAG + 1)])) + 1)
    for rule, values in picks.items():
        counts = {p: values.count(p) for p in sorted(set(values))}
        print(f"  System {system} (true {truth}) {rule:<6}: picked true lag {values.count(truth):>3}/200   all picks: {counts}")


# Part 3: NO true X->Y link (System C). How often does each rule falsely report "X Granger-causes Y" at the 5% level?
def simulate_null(n, rng):
    x = np.zeros(n)
    y = np.zeros(n)
    for t in range(1, n):
        x[t] = 0.6 * x[t - 1] + rng.normal()
        y[t] = 0.3 * y[t - 1] + rng.normal()          # Y never uses X
    return x, y


N_RUNS = 1000
rng = np.random.default_rng(2)
hits = {"fixed p = 1": 0, "p chosen by BIC": 0, "p chosen by AIC": 0, "smallest p-value over p = 1..8": 0}
for _ in range(N_RUNS):
    x, y = simulate_null(1000, rng)
    pvals = [granger_f(y, x, p)[1] for p in range(1, MAXLAG + 1)]
    crit = [criteria(y, x, p) for p in range(1, MAXLAG + 1)]
    hits["fixed p = 1"] += pvals[0] < 0.05
    hits["p chosen by BIC"] += pvals[int(np.argmin([c[1] for c in crit]))] < 0.05
    hits["p chosen by AIC"] += pvals[int(np.argmin([c[0] for c in crit]))] < 0.05
    hits["smallest p-value over p = 1..8"] += min(pvals) < 0.05
print(f"\nSystem C (no X->Y link), {N_RUNS} runs: false-positive rate at the 5% level (ideal = 5%)")
for rule, count in hits.items():
    print(f"  {rule:<32}: {100 * count / N_RUNS:5.1f}%")