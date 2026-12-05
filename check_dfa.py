import numpy as np
from src.dfa import dfa_fluctuation, dfa_exponent, default_scales

# Test 1: the 8-number example worked by hand in the lesson
x = np.array([2, 4, 3, 5, 4, 6, 5, 7], dtype=float)
print("Test 1  F(4) =", round(float(dfa_fluctuation(x, [4], order=1)[0]), 4), "(hand value 0.4183)")

rng = np.random.default_rng(0)
n = 5000
scales = default_scales(n)
white = rng.normal(size=n)
print("scales:", list(scales))

# Test 2: white noise -> about 0.5; random walk -> about 1.5
print("Test 2a white noise  alpha =", round(dfa_exponent(white, scales)["alpha"], 3))
print("Test 2b random walk  alpha =", round(dfa_exponent(np.cumsum(white), scales)["alpha"], 3))

# Test 3: AR(1) with phi = 0.9 (short memory): high at short scales, about 0.5 at long scales
e = rng.normal(size=n + 500)
a = np.zeros(n + 500)
for i in range(1, n + 500):
    a[i] = 0.9 * a[i - 1] + e[i]
a = a[500:]
print("Test 3a AR(1) short scales (<=40)  alpha =", round(dfa_exponent(a, scales[scales <= 40])["alpha"], 3))
print("Test 3b AR(1) long scales (>=200)  alpha =", round(dfa_exponent(a, scales[scales >= 200])["alpha"], 3))

# Test 4: white noise plus a linear trend; detrending order matters
trend = white + 0.002 * np.arange(n)
for order in (1, 2, 3):
    print(f"Test 4  trend + noise, DFA order {order}  alpha =", round(dfa_exponent(trend, scales, order)["alpha"], 3))