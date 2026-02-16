import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("backtester")


def walk_forward_backtest(returns, risk_controller, train_cfg, risk_cfg, regime_labels=None, use_risk_engine=True, predicted_returns=None, predicted_volatility=None):
    equity, weights_history, prev_weights = [1.0], [], None
    win_tr, win_ts, rebal, txn = train_cfg["train_window_days"], train_cfg["test_window_days"], train_cfg["rebalance_frequency"], train_cfg["transaction_cost"]
    
    for i in range(win_tr, len(returns)-win_ts, rebal):
        train, test = returns.iloc[i-win_tr:i], returns.iloc[i:i+win_ts]
        regime = int(regime_labels[min(i, len(regime_labels)-1)]) if regime_labels is not None else 0
        ai_ret = predicted_returns[i] if predicted_returns is not None and i < len(predicted_returns) else None
        
        w = _compute_weights(train, risk_cfg, ai_returns=ai_ret)
        if use_risk_engine:
            if risk_controller.check_black_swan(train, None): w = np.zeros(returns.shape[1])
            else:
                w = risk_controller.apply_regime_scaling(w, regime)
                w = risk_controller.apply_volatility_target(w, train, risk_cfg["target_volatility"], risk_cfg["max_leverage"])
                w = risk_controller.apply_drawdown_protection(pd.Series(equity), w, risk_cfg["max_drawdown"])
        
        w = _sanitize_weights(w, returns.shape[1])
        rebal_cost = np.sum(np.abs(w - prev_weights)) * txn if prev_weights is not None else txn
        equity.append(equity[-1] * (1 - rebal_cost))
        
        for r in test.values:
            equity.append(equity[-1] * (1 + np.dot(w, r)))
        
        prev_weights, weights_history = w.copy(), weights_history + [w]

    return pd.Series(equity), weights_history


def _compute_weights(train_returns, risk_cfg, ai_returns=None):
    """
    Compute portfolio weights using CONSTRAINED optimization.

    Uses inverse-volatility as the base, with mean-variance tilt
    that is limited to prevent extreme positions.

    This is much more robust than raw mean-variance optimization
    which produces unstable weights from covariance matrix inversion.
    """
    n_assets = train_returns.shape[1]

    # ── Method: Regime-Aware Blended Allocation ────────────────────
    # Blend between:
    #   1. Inverse Volatility (stable, risk-based)
    #   2. Mean-Variance tilt (alpha signal, but constrained)
    #   3. Momentum signal (trend following)

    # --- Component 1: Inverse Volatility (primary, stable) ---
    vols = train_returns.std() * np.sqrt(252)
    vols = vols.clip(lower=0.01)  # Prevent division by zero
    inv_vol_weights = (1.0 / vols) / (1.0 / vols).sum()

    # --- Component 2: Constrained Mean-Variance tilt ---
    mu = train_returns.mean() * 252
    # Regularized covariance (shrinkage toward diagonal)
    cov = train_returns.cov() * 252
    shrinkage = 0.3
    cov_shrunk = (1 - shrinkage) * cov + shrinkage * np.diag(np.diag(cov.values)) * np.eye(n_assets)

    try:
        inv_cov = np.linalg.inv(cov_shrunk.values if hasattr(cov_shrunk, 'values') else cov_shrunk)
        mv_weights = inv_cov @ mu.values
        # Clip extreme weights before normalizing
        mv_weights = np.clip(mv_weights, -1.0, 2.0)
        if mv_weights.sum() != 0:
            mv_weights = mv_weights / np.abs(mv_weights).sum()
        else:
            mv_weights = inv_vol_weights.values
        # Force long-only for MV component too
        mv_weights = np.maximum(mv_weights, 0)
        if mv_weights.sum() > 0:
            mv_weights = mv_weights / mv_weights.sum()
        else:
            mv_weights = inv_vol_weights.values
    except np.linalg.LinAlgError:
        mv_weights = inv_vol_weights.values

    # --- Component 3: Momentum signal ---
    # Use 60-day momentum → overweight winners, underweight losers
    cumulative_returns = (1 + train_returns.tail(60)).prod() - 1
    momentum_signal = cumulative_returns.clip(lower=0)
    if momentum_signal.sum() > 0:
        momentum_weights = momentum_signal / momentum_signal.sum()
    else:
        momentum_weights = inv_vol_weights

    # --- Component 4: AI Alpha (TFT/Hybrid) ---
    if ai_returns is not None:
        # ai_returns might be (n_assets,)
        ai_signal = np.array(ai_returns)
        # Normalize signal to a weight-like distribution (Softmax-ish)
        ai_signal = np.maximum(ai_signal, 0)
        if ai_signal.sum() > 0:
            ai_weights = ai_signal / ai_signal.sum()
        else:
            ai_weights = inv_vol_weights.values
    else:
        ai_weights = inv_vol_weights.values

    # --- Blend: 40% inv-vol + 20% mean-var + 15% momentum + 25% AI Alpha ---
    # We reduce the other components to make space for the AI Alpha signal
    blended = (
        0.40 * inv_vol_weights.values +
        0.20 * (mv_weights if isinstance(mv_weights, np.ndarray) else mv_weights.values) +
        0.15 * (momentum_weights.values if hasattr(momentum_weights, 'values') else momentum_weights) +
        0.25 * (ai_weights.values if hasattr(ai_weights, 'values') else ai_weights)
    )

    # Final normalization (long-only, sum to 1)
    blended = np.maximum(blended, 0)
    blended = blended / blended.sum()

    return blended


def _sanitize_weights(weights, n_assets):
    """
    Ensure weights are valid:
    - Non-negative (long only)
    - Handle NaN/Inf
    - Individual position limit: max 60%
    - DO NOT force sum to 1.0 (to allow cash/scaling)
    """
    weights = np.array(weights, dtype=float)

    # Fix NaN/Inf
    if np.any(np.isnan(weights)) or np.any(np.isinf(weights)):
        weights = np.zeros(n_assets) # Default to cash if error

    # Long only
    weights = np.maximum(weights, 0)

    # Position limit: no single asset > 60% of total portfolio value
    # Note: we don't redistribute the deficit to stay under exposure limits
    max_position = 0.60
    weights = np.minimum(weights, max_position)

    # Final check for extreme leverage (e.g. > 3x)
    total_exposure = weights.sum()
    if total_exposure > 5.0:
        weights = weights * (5.0 / total_exposure)

    return weights
