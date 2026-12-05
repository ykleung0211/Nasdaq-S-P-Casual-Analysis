import numpy as np
from stage1b_dfa_real import load_prices, build_series

spx, vix = load_prices()
series = build_series(spx, vix)
for name in ["SPX log return", "VIX log change"]:
    s = series[name]
    values = [round(s.autocorr(k), 3) for k in range(1, 11)]
    print(f"{name:<16} lags 1-10: {values}")
    print(f"{'':<16} sum of lags 1-10 = {sum(values):.3f}")