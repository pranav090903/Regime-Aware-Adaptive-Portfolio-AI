import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("benchmark")


class BenchmarkSuite:
    """
    Benchmark comparison suite for portfolio performance evaluation.
    Compares the adaptive strategy against standard benchmarks.
    """

    def __init__(self, returns, risk_free_rate=0.02):
        """
        Args:
            returns: DataFrame of asset returns
            risk_free_rate: Annual risk-free rate for Sharpe calculation
        """
        self.returns = returns
        self.risk_free_rate = risk_free_rate
        self.benchmarks = {}

    def run_all_benchmarks(self):
        """Run all benchmark strategies and return results."""
        logger.info("Running benchmark suite...")

        self.benchmarks["equal_weight"] = self.equal_weight_portfolio()
        self.benchmarks["sixty_forty"] = self.sixty_forty_portfolio()
        self.benchmarks["buy_and_hold"] = self.buy_and_hold_portfolio()
        self.benchmarks["inverse_volatility"] = self.inverse_volatility_portfolio()
        self.benchmarks["minimum_variance"] = self.minimum_variance_portfolio()

        logger.info("Benchmark suite completed.")
        return self.benchmarks

    def equal_weight_portfolio(self):
        """
        Equal-weight (1/N) portfolio.
        Classic naive diversification benchmark.
        """
        logger.info("  Computing equal-weight benchmark...")
        n_assets = self.returns.shape[1]
        weights = np.ones(n_assets) / n_assets

        portfolio_returns = self.returns.dot(weights)
        equity = (1 + portfolio_returns).cumprod()

        return self._compute_metrics("Equal Weight (1/N)", weights, portfolio_returns, equity)

    def sixty_forty_portfolio(self):
        """
        Traditional 60/40 portfolio.
        60% equities (SPY), 40% bonds (AGG). If GLD exists, allocate 0%.
        Falls back to proportional split if asset names don't match.
        """
        logger.info("  Computing 60/40 benchmark...")
        n_assets = self.returns.shape[1]
        cols = [c.upper() for c in self.returns.columns]

        weights = np.zeros(n_assets)

        # Attempt to map standard 60/40 allocation
        spy_idx = next((i for i, c in enumerate(cols) if "SPY" in c), None)
        agg_idx = next((i for i, c in enumerate(cols) if "AGG" in c), None)

        if spy_idx is not None and agg_idx is not None:
            weights[spy_idx] = 0.60
            weights[agg_idx] = 0.40
            # Remaining assets get 0
        else:
            # Fallback: first asset 60%, second 40%, rest 0%
            weights[0] = 0.60
            if n_assets > 1:
                weights[1] = 0.40

        portfolio_returns = self.returns.dot(weights)
        equity = (1 + portfolio_returns).cumprod()

        return self._compute_metrics("60/40 Portfolio", weights, portfolio_returns, equity)

    def buy_and_hold_portfolio(self):
        """
        Buy-and-hold of the market proxy (first asset, typically SPY).
        No rebalancing benchmark.
        """
        logger.info("  Computing buy-and-hold benchmark...")
        n_assets = self.returns.shape[1]
        weights = np.zeros(n_assets)
        weights[0] = 1.0  # 100% first asset (market proxy)

        portfolio_returns = self.returns.dot(weights)
        equity = (1 + portfolio_returns).cumprod()

        return self._compute_metrics("Buy & Hold (Market)", weights, portfolio_returns, equity)

    def inverse_volatility_portfolio(self, lookback=60):
        """
        Inverse volatility weighting.
        Allocate inversely proportional to recent volatility.
        Rebalanced monthly.
        """
        logger.info("  Computing inverse-volatility benchmark...")
        n_assets = self.returns.shape[1]
        rebalance_freq = 21  # Monthly

        portfolio_returns_list = []

        for i in range(lookback, len(self.returns), rebalance_freq):
            window = self.returns.iloc[max(0, i - lookback):i]
            vols = window.std() * np.sqrt(252)

            # Inverse volatility weighting
            inv_vols = 1.0 / (vols + 1e-8)
            weights = inv_vols / inv_vols.sum()

            # Apply weights for next period
            end_idx = min(i + rebalance_freq, len(self.returns))
            period_returns = self.returns.iloc[i:end_idx].dot(weights)
            portfolio_returns_list.append(period_returns)

        if not portfolio_returns_list:
            portfolio_returns = pd.Series(dtype=float)
            equity = pd.Series([1.0])
        else:
            portfolio_returns = pd.concat(portfolio_returns_list)
            equity = (1 + portfolio_returns).cumprod()

        # Last weights used
        final_weights = weights if 'weights' in dir() else np.ones(n_assets) / n_assets

        return self._compute_metrics("Inverse Volatility", final_weights, portfolio_returns, equity)

    def minimum_variance_portfolio(self, lookback=252):
        """
        Minimum variance portfolio.
        Optimized to minimize portfolio variance.
        """
        logger.info("  Computing minimum-variance benchmark...")
        n_assets = self.returns.shape[1]
        rebalance_freq = 21

        portfolio_returns_list = []

        for i in range(lookback, len(self.returns), rebalance_freq):
            window = self.returns.iloc[max(0, i - lookback):i]
            cov = window.cov().values * 252

            try:
                inv_cov = np.linalg.inv(cov)
                ones = np.ones(n_assets)
                weights = inv_cov @ ones
                weights = weights / weights.sum()
                # Enforce long-only via clipping
                weights = np.maximum(weights, 0)
                if weights.sum() > 0:
                    weights = weights / weights.sum()
                else:
                    weights = np.ones(n_assets) / n_assets
            except np.linalg.LinAlgError:
                weights = np.ones(n_assets) / n_assets

            end_idx = min(i + rebalance_freq, len(self.returns))
            period_returns = self.returns.iloc[i:end_idx].dot(weights)
            portfolio_returns_list.append(period_returns)

        if not portfolio_returns_list:
            portfolio_returns = pd.Series(dtype=float)
            equity = pd.Series([1.0])
        else:
            portfolio_returns = pd.concat(portfolio_returns_list)
            equity = (1 + portfolio_returns).cumprod()

        final_weights = weights if 'weights' in dir() else np.ones(n_assets) / n_assets

        return self._compute_metrics("Minimum Variance", final_weights, portfolio_returns, equity)

    # ─── Helper Methods ───────────────────────────────────────────────

    def _compute_metrics(self, name, weights, portfolio_returns, equity):
        """Compute standard performance metrics for a benchmark."""
        if len(portfolio_returns) == 0:
            return {
                "name": name,
                "weights": weights.tolist() if hasattr(weights, 'tolist') else list(weights),
                "cagr": 0, "volatility": 0, "sharpe": 0, "sortino": 0,
                "max_drawdown": 0, "calmar": 0, "equity_curve": pd.Series([1.0]),
            }

        n_days = len(portfolio_returns)
        total_return = equity.iloc[-1] - 1 if len(equity) > 0 else 0

        # Annualized metrics
        cagr = (1 + total_return) ** (252 / max(n_days, 1)) - 1
        vol = portfolio_returns.std() * np.sqrt(252)
        daily_rf = self.risk_free_rate / 252

        excess_returns = portfolio_returns - daily_rf
        sharpe = excess_returns.mean() / (excess_returns.std() + 1e-10) * np.sqrt(252)

        downside = portfolio_returns[portfolio_returns < 0]
        sortino = excess_returns.mean() / (downside.std() + 1e-10) * np.sqrt(252)

        # Drawdown
        peak = equity.cummax()
        drawdown = (equity - peak) / (peak + 1e-10)
        max_dd = drawdown.min()

        calmar = cagr / (abs(max_dd) + 1e-10)

        return {
            "name": name,
            "weights": weights.tolist() if hasattr(weights, 'tolist') else list(weights),
            "cagr": cagr,
            "volatility": vol,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_drawdown": max_dd,
            "calmar": calmar,
            "equity_curve": equity,
        }

    def compare_with_strategy(self, strategy_equity, strategy_name="Adaptive Strategy"):
        """
        Compare the adaptive strategy equity curve against all benchmarks.
        Returns a comparison DataFrame.
        """
        strategy_returns = strategy_equity.pct_change().dropna()
        strategy_metrics = self._compute_metrics(
            strategy_name,
            np.array([]),  # weights not applicable for combined
            strategy_returns,
            strategy_equity / strategy_equity.iloc[0],  # Normalize to start at 1
        )

        rows = [strategy_metrics]
        for bm in self.benchmarks.values():
            rows.append(bm)

        comparison = pd.DataFrame([
            {
                "Strategy": r["name"],
                "CAGR": f"{r['cagr']:.4f}",
                "Volatility": f"{r['volatility']:.4f}",
                "Sharpe": f"{r['sharpe']:.4f}",
                "Sortino": f"{r['sortino']:.4f}",
                "Max Drawdown": f"{r['max_drawdown']:.4f}",
                "Calmar": f"{r['calmar']:.4f}",
            }
            for r in rows
        ])

        return comparison

    def generate_report(self, strategy_equity=None, strategy_name="Adaptive Strategy"):
        """Generate a formatted benchmark comparison report."""
        report_lines = [
            "=" * 80,
            "        BENCHMARK COMPARISON REPORT",
            "=" * 80,
            "",
        ]

        if strategy_equity is not None:
            comparison = self.compare_with_strategy(strategy_equity, strategy_name)
            report_lines.append(comparison.to_string(index=False))
        else:
            for name, bm in self.benchmarks.items():
                report_lines.append(f"📊 {bm['name']}")
                report_lines.append(f"   CAGR:         {bm['cagr']:.4f}")
                report_lines.append(f"   Volatility:   {bm['volatility']:.4f}")
                report_lines.append(f"   Sharpe:       {bm['sharpe']:.4f}")
                report_lines.append(f"   Max Drawdown: {bm['max_drawdown']:.4f}")
                report_lines.append("")

        report_lines.append("")
        report_lines.append("=" * 80)

        return "\n".join(report_lines)
