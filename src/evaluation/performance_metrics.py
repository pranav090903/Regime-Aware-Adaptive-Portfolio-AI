import numpy as np
from src.utils.data_utils import calculate_drawdown, calculate_cvar

def calculate_metrics(equity_curve, risk_cfg):

    returns = equity_curve.pct_change().dropna()

    cagr = (equity_curve.iloc[-1])**(252/len(equity_curve)) - 1
    vol = returns.std() * np.sqrt(252)
    sharpe = returns.mean() / returns.std() * np.sqrt(252)
    sortino = returns.mean() / returns[returns < 0].std() * np.sqrt(252)
    max_dd = calculate_drawdown(equity_curve).min()
    calmar = cagr / abs(max_dd)
    cvar = calculate_cvar(returns.values, risk_cfg["cvar_alpha"])

    return {
        "CAGR": cagr,
        "Volatility": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": max_dd,
        "Calmar": calmar,
        "CVaR": cvar
    }
