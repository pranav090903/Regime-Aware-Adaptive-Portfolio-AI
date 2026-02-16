import numpy as np

def calculate_drawdown(equity_curve):
    peak = equity_curve.cummax()
    return equity_curve / peak - 1

def calculate_cvar(returns, alpha=0.95):
    var = np.percentile(returns, (1 - alpha) * 100)
    cvar = returns[returns <= var].mean()
    return cvar
