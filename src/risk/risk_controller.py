import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("risk_controller")


class RiskController:
    """
    Portfolio risk controller with volatility targeting, drawdown protection,
    and position limits.

    This is the safety net that prevents catastrophic losses.
    """

    def __init__(self):
        self.drawdown_active = False
        self.risk_off_counter = 0
        self.circuit_breaker_active = False
        self.last_regime = 0
        self.crash_detector_active = False

    def apply_regime_scaling(self, weights, current_regime):
        regime_map = {0: 1.0, 1: 0.50, 2: 0.15}
        scale = regime_map.get(current_regime, 1.0)
        if current_regime != self.last_regime:
            self.last_regime = current_regime
            if scale < 1.0: logger.warning(f"  Regime de-risking: {scale:.0%} (Regime {current_regime})")
        return weights * scale

    def apply_volatility_target(self, weights, returns, target_vol, max_leverage):
        if len(returns) < 20: return weights
        latest_vols = returns.ewm(span=10).std().iloc[-1]
        port_vol = np.sqrt(np.sum((weights**2) * (latest_vols**2) * 252))
        if port_vol == 0 or np.isnan(port_vol): return weights
        scale = min((target_vol * 0.95) / port_vol, max_leverage if port_vol <= 0.12 else 1.0)
        if port_vol > 1.5 * target_vol:
            logger.warning(f"  ⚡ VOL BREAKER: {port_vol:.2%} > 1.5x Tgt")
            scale = min(scale, 0.4)
        return weights * scale

    def check_black_swan(self, returns_history, current_prices):
        if len(returns_history) < 20: return False
        if any(returns_history.iloc[-1] < -0.035):
            logger.error("  🚨 BLACK SWAN: Extreme drop detected.")
            return True
        return False

    def apply_drawdown_protection(self, equity_curve, weights, max_dd):
        if len(equity_curve) < 2: return weights
        abs_dd = abs((equity_curve.iloc[-1] / equity_curve.cummax().iloc[-1]) - 1.0)
        if abs_dd >= max_dd:
            self.circuit_breaker_active = True
            logger.error(f"  🚨 CIRCUIT BREAKER: DD {abs_dd:.2%}")
            return weights * 0.10
        if self.circuit_breaker_active:
            if abs_dd < (max_dd * 0.5):
                self.circuit_breaker_active = False
                logger.info("  CB Reset.")
            else: return weights * 0.15
        scale = 1.0
        if abs_dd >= (max_dd * 0.8): scale = 0.25
        elif abs_dd >= (max_dd * 0.6): scale = 0.50
        elif abs_dd >= (max_dd * 0.3): scale = 0.80
        if scale < 1.0: logger.warning(f"  DD Scaling: {scale:.0%} (DD {abs_dd:.2%})")
        return weights * scale

    def get_status(self):
        return {"drawdown_active": self.drawdown_active, "circuit_breaker_active": self.circuit_breaker_active, "risk_off_breaches": self.risk_off_counter}
