import numpy as np

def build_features(prices):

    returns = prices.pct_change().dropna()
    vol = returns.rolling(20).std() * np.sqrt(252)
    momentum = prices / prices.shift(60) - 1
    drawdown = prices / prices.cummax() - 1

    features = returns.copy()
    features.columns = [f"{c}_ret" for c in returns.columns]

    features["market_vol"] = vol.mean(axis=1)
    features["market_momentum"] = momentum.mean(axis=1)
    features["market_drawdown"] = drawdown.mean(axis=1)

    return features.dropna(), returns.loc[features.index]
