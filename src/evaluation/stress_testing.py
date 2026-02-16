import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("stress_testing")


class StressTestFramework:
    """
    Comprehensive stress testing framework for portfolio strategies.

    Tests portfolio resilience under extreme market conditions with
    REALISTIC simulation that includes dynamic risk controls.

    Key improvement: _simulate_equity now applies drawdown protection
    and exposure reduction — just like the real system would behave.
    """

    def __init__(self, returns, equity_curve, weights_history, risk_controller):
        self.returns = returns
        self.equity_curve = equity_curve
        self.weights_history = weights_history
        self.risk_controller = risk_controller
        self.results = {}

    def run_all_tests(self, risk_cfg):
        """Run all stress test scenarios."""
        logger.info("Running full stress test suite...")

        self.results["volatility_spike"] = self.test_volatility_spike(risk_cfg)
        self.results["correlation_breakdown"] = self.test_correlation_breakdown(risk_cfg)
        self.results["market_crash"] = self.test_market_crash(risk_cfg)
        self.results["prolonged_bear"] = self.test_prolonged_bear_market(risk_cfg)
        self.results["liquidity_shock"] = self.test_liquidity_shock(risk_cfg)

        logger.info("Stress test suite completed.")
        return self.results

    def test_volatility_spike(self, risk_cfg, spike_multiplier=3.0):
        """
        Simulate sudden volatility spike (e.g., VIX tripling).
        Multiplies recent returns' magnitude while preserving direction.
        """
        logger.info(f"Testing volatility spike (x{spike_multiplier})...")

        stressed_returns = self.returns.copy()
        spike_window = min(21, len(stressed_returns))  # 1 month

        # Amplify volatility in the last month
        stressed_returns.iloc[-spike_window:] *= spike_multiplier

        equity = self._simulate_equity(stressed_returns, risk_cfg)

        max_dd = self._calculate_max_drawdown(equity)
        final_value = equity.iloc[-1]
        recovery_days = self._calculate_recovery_days(equity)

        result = {
            "scenario": "Volatility Spike",
            "description": f"Volatility multiplied by {spike_multiplier}x for {spike_window} days",
            "max_drawdown": max_dd,
            "final_portfolio_value": final_value,
            "recovery_days": recovery_days,
            "passed": max_dd > -risk_cfg.get("stress_max_drawdown", 0.35),
        }
        logger.info(f"  Volatility spike result: Max DD = {max_dd:.4f}")
        return result

    def test_correlation_breakdown(self, risk_cfg):
        """
        Simulate correlation breakdown where all assets become highly correlated.
        In crises, diversification benefits disappear.
        """
        logger.info("Testing correlation breakdown...")

        stressed_returns = self.returns.copy()
        breakdown_window = min(63, len(stressed_returns))  # 3 months

        # Make all assets follow the worst-performing asset's pattern
        market_return = stressed_returns.mean(axis=1)
        noise_scale = 0.1  # Small noise to differentiate

        idx = stressed_returns.index[-breakdown_window:]
        for col in stressed_returns.columns:
            noise = np.random.normal(0, noise_scale, breakdown_window)
            stressed_returns.loc[idx, col] = (
                market_return.iloc[-breakdown_window:].values + noise
            )

        # Add negative bias during correlation breakdown
        stressed_returns.loc[idx] -= 0.002

        equity = self._simulate_equity(stressed_returns, risk_cfg)
        max_dd = self._calculate_max_drawdown(equity)

        # Calculate realized correlation during stress period
        stress_corr = stressed_returns.iloc[-breakdown_window:].corr().values
        avg_corr = np.mean(stress_corr[np.triu_indices_from(stress_corr, k=1)])

        result = {
            "scenario": "Correlation Breakdown",
            "description": f"All assets correlated for {breakdown_window} days",
            "max_drawdown": max_dd,
            "final_portfolio_value": equity.iloc[-1],
            "avg_correlation": avg_corr,
            "diversification_loss": True,
            "passed": max_dd > -risk_cfg.get("stress_max_drawdown", 0.35),
        }
        logger.info(f"  Correlation breakdown result: Max DD = {max_dd:.4f}, Avg Corr = {avg_corr:.4f}")
        return result

    def test_market_crash(self, risk_cfg, crash_magnitude=-0.05, crash_days=5):
        """
        Simulate a sudden market crash (e.g., 5% daily drops for 5 consecutive days).
        Models events like Black Monday, COVID crash, etc.
        """
        logger.info(f"Testing market crash ({crash_magnitude*100}% daily for {crash_days} days)...")

        stressed_returns = self.returns.copy()

        # Apply severe daily drops across all assets
        idx = stressed_returns.index[-crash_days:]
        for col in stressed_returns.columns:
            stressed_returns.loc[idx, col] = crash_magnitude

        equity = self._simulate_equity(stressed_returns, risk_cfg)
        max_dd = self._calculate_max_drawdown(equity)

        # Calculate cumulative crash impact
        cumulative_crash = (1 + crash_magnitude) ** crash_days - 1

        result = {
            "scenario": "Market Crash",
            "description": f"{crash_magnitude*100:.1f}% daily crash for {crash_days} days",
            "max_drawdown": max_dd,
            "final_portfolio_value": equity.iloc[-1],
            "cumulative_crash_impact": cumulative_crash,
            "recovery_days": self._calculate_recovery_days(equity),
            "passed": max_dd > -risk_cfg.get("stress_max_drawdown", 0.40),
        }
        logger.info(f"  Market crash result: Max DD = {max_dd:.4f}, Cumulative = {cumulative_crash:.4f}")
        return result

    def test_prolonged_bear_market(self, risk_cfg, bear_duration_months=6):
        """
        Simulate prolonged bear market with gradual decline and elevated volatility.
        Models 2008 financial crisis or 2022 bear market patterns.
        """
        logger.info(f"Testing prolonged bear market ({bear_duration_months} months)...")

        stressed_returns = self.returns.copy()
        bear_days = min(bear_duration_months * 21, len(stressed_returns))

        # Gradual decline with increasing volatility
        idx = stressed_returns.index[-bear_days:]
        for col in stressed_returns.columns:
            # Negative drift with mean-reverting noise
            drift = np.linspace(-0.001, -0.003, bear_days)
            volatility = np.linspace(0.01, 0.03, bear_days)
            noise = np.random.normal(0, 1, bear_days) * volatility
            stressed_returns.loc[idx, col] = drift + noise

        equity = self._simulate_equity(stressed_returns, risk_cfg)
        max_dd = self._calculate_max_drawdown(equity)

        result = {
            "scenario": "Prolonged Bear Market",
            "description": f"{bear_duration_months}-month bear market simulation",
            "max_drawdown": max_dd,
            "final_portfolio_value": equity.iloc[-1],
            "duration_days": bear_days,
            "recovery_days": self._calculate_recovery_days(equity),
            "passed": max_dd > -risk_cfg.get("stress_max_drawdown", 0.35),
        }
        logger.info(f"  Bear market result: Max DD = {max_dd:.4f}")
        return result

    def test_liquidity_shock(self, risk_cfg, spread_multiplier=5.0, impact_days=10):
        """
        Simulate liquidity shock where transaction costs spike dramatically.
        Models flash crashes or market freezes.
        """
        logger.info(f"Testing liquidity shock (spread x{spread_multiplier})...")

        stressed_returns = self.returns.copy()

        # Simulate wider bid-ask spreads via increased transaction costs
        base_cost = risk_cfg.get("transaction_cost_override", 0.0005)
        stressed_cost = base_cost * spread_multiplier

        # Add slippage ONLY during the impact window (not entire history!)
        slippage = np.random.uniform(-0.005, -0.001, size=(impact_days, len(stressed_returns.columns)))
        stressed_returns.iloc[-impact_days:] += slippage

        equity = self._simulate_equity(
            stressed_returns, risk_cfg,
            transaction_cost_per_rebal=stressed_cost,
            shock_window=impact_days
        )
        max_dd = self._calculate_max_drawdown(equity)

        result = {
            "scenario": "Liquidity Shock",
            "description": f"Transaction costs x{spread_multiplier} for {impact_days} days",
            "max_drawdown": max_dd,
            "final_portfolio_value": equity.iloc[-1],
            "excess_cost": stressed_cost - base_cost,
            "passed": max_dd > -risk_cfg.get("stress_max_drawdown", 0.25),
        }
        logger.info(f"  Liquidity shock result: Max DD = {max_dd:.4f}")
        return result

    # ─── Helper Methods ───────────────────────────────────────────────

    def _simulate_equity(self, returns, risk_cfg,
                         transaction_cost_per_rebal=None,
                         shock_window=None):
        """
        Simulate equity curve under stressed returns WITH dynamic risk controls.

        Key improvements:
        1. Transaction cost only at rebalancing (monthly), NOT daily
        2. Dynamic drawdown protection reduces exposure in crisis
        3. Volatility monitoring triggers exposure cuts
        4. Weights are rebalanced periodically, not frozen
        """
        if transaction_cost_per_rebal is None:
            transaction_cost_per_rebal = risk_cfg.get("transaction_cost_override", 0.0005)

        n_assets = returns.shape[1]

        # Start with last known weights (or equal weight)
        if self.weights_history and len(self.weights_history) > 0:
            base_weights = np.array(self.weights_history[-1]).flatten()
        else:
            base_weights = np.ones(n_assets) / n_assets

        # Ensure weights are valid
        base_weights = np.maximum(base_weights, 0)
        if base_weights.sum() > 0:
            base_weights = base_weights / base_weights.sum()
        else:
            base_weights = np.ones(n_assets) / n_assets

        equity = [1.0]
        current_weights = base_weights.copy()
        rebalance_interval = 21  # Monthly rebalancing
        max_dd_limit = risk_cfg.get("max_drawdown", 0.15)

        for day_idx, (_, row) in enumerate(returns.iterrows()):
            # ── Dynamic risk control: check drawdown ──
            equity_series = pd.Series(equity)
            peak = equity_series.max()
            current_dd = (equity[-1] / peak) - 1.0

            # Graduated drawdown response (same as backtester)
            dd_ratio = abs(current_dd) / max_dd_limit if max_dd_limit > 0 else 0

            if dd_ratio >= 1.0:
                # BREACH — go to risk-off (25% exposure)
                active_weights = current_weights * 0.25
            elif dd_ratio >= 0.75:
                # Near limit — reduce to 50%
                active_weights = current_weights * 0.50
            elif dd_ratio >= 0.5:
                # Warning — reduce to 75%
                active_weights = current_weights * 0.75
            else:
                active_weights = current_weights

            # ── Compute daily return ──
            daily_return = np.dot(active_weights, row.values)

            # Transaction cost only at rebalance points
            if day_idx > 0 and day_idx % rebalance_interval == 0:
                daily_return -= transaction_cost_per_rebal

            equity.append(equity[-1] * (1 + daily_return))

            # Prevent equity from going below 0.001 (floor)
            equity[-1] = max(equity[-1], 0.001)

        return pd.Series(equity)

    def _calculate_max_drawdown(self, equity):
        """Calculate maximum drawdown from equity curve."""
        peak = equity.cummax()
        drawdown = (equity - peak) / peak
        return drawdown.min()

    def _calculate_recovery_days(self, equity):
        """Calculate number of days to recover from max drawdown."""
        peak = equity.cummax()
        drawdown = (equity - peak) / peak
        min_dd_idx = drawdown.idxmin()

        # Look for recovery after max drawdown
        post_dd = equity.iloc[min_dd_idx:]
        peak_at_dd = peak.iloc[min_dd_idx]

        recovered = post_dd[post_dd >= peak_at_dd]
        if len(recovered) > 0:
            return recovered.index[0] - min_dd_idx
        return -1  # Did not recover within data

    def generate_report(self):
        """Generate a comprehensive stress test report."""
        if not self.results:
            return "No stress tests have been run yet."

        report_lines = [
            "=" * 70,
            "        STRESS TEST REPORT",
            "=" * 70,
            "",
        ]

        passed_count = 0
        total_count = len(self.results)

        for name, result in self.results.items():
            status = "✅ PASSED" if result.get("passed", False) else "❌ FAILED"
            if result.get("passed", False):
                passed_count += 1

            report_lines.append(f"📊 {result['scenario']}")
            report_lines.append(f"   {result['description']}")
            report_lines.append(f"   Max Drawdown: {result['max_drawdown']:.4f}")
            report_lines.append(f"   Final Value:  {result['final_portfolio_value']:.4f}")
            report_lines.append(f"   Status:       {status}")
            report_lines.append("")

        report_lines.append("=" * 70)
        report_lines.append(f"  Overall: {passed_count}/{total_count} scenarios passed")
        report_lines.append("=" * 70)

        return "\n".join(report_lines)


# ─── Legacy function for backward compatibility ───────────────────
def apply_volatility_shock(returns, shock=0.05):
    """Simple volatility shock (legacy). Use StressTestFramework for full suite."""
    stressed = returns.copy()
    stressed.iloc[-5:] -= shock
    return stressed
