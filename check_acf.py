from stage1b_dfa_real import load_prices, build_series

spx, vix = load_prices()
for name, s in build_series(spx, vix).items():
    print(f"{name:<22} lag-1 autocorrelation = {s.autocorr(1):.3f}")