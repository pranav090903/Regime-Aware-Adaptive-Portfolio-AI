import numpy as np
import pandas as pd
import json
import os
from datetime import datetime
from src.utils.logger import get_logger

logger = get_logger("llm_report_generator")


class LLMReportGenerator:
    """
    LLM-based report generator that converts quantitative signals
    into human-readable executive summaries.

    Uses Hugging Face models or falls back to template-based generation.
    """

    def __init__(self, model_name=None, api_token=None):
        """
        Args:
            model_name: Hugging Face model name for text generation
            api_token: Hugging Face API token
        """
        self.model_name = model_name
        self.api_token = api_token
        self.llm_pipeline = None

        self._load_model()

    def _load_model(self):
        """Attempt to load the Hugging Face model."""
        if self.model_name is None:
            # Try to load from environment
            self.model_name = os.environ.get("HF_MODEL_NAME", None)
            self.api_token = os.environ.get("HF_API_TOKEN", None)

        if self.model_name:
            try:
                from transformers import pipeline
                self.llm_pipeline = pipeline(
                    "text-generation",
                    model=self.model_name,
                    token=self.api_token,
                    max_new_tokens=512,
                    temperature=0.7,
                )
                logger.info(f"LLM loaded: {self.model_name}")
            except Exception as e:
                logger.warning(f"Could not load LLM model: {e}. Using template-based generation.")
                self.llm_pipeline = None
        else:
            logger.info("No LLM model specified. Using template-based report generation.")

    def generate_report(self, portfolio_data):
        """
        Generate a comprehensive investment report.

        Args:
            portfolio_data: Dict containing:
                - metrics: Performance metrics dict
                - current_weights: Current allocation weights
                - regime: Current market regime
                - features: Recent feature values
                - stress_results: Stress test results (optional)
                - benchmark_comparison: Benchmark comparison (optional)

        Returns:
            String report
        """
        if self.llm_pipeline:
            return self._generate_with_llm(portfolio_data)
        else:
            return self._generate_with_template(portfolio_data)

    def _generate_with_llm(self, portfolio_data):
        """Generate report using Hugging Face LLM."""
        prompt = self._build_prompt(portfolio_data)

        try:
            response = self.llm_pipeline(prompt)
            generated_text = response[0]["generated_text"]

            # Extract the part after the prompt
            if prompt in generated_text:
                report = generated_text[len(prompt):].strip()
            else:
                report = generated_text.strip()

            # Add header
            full_report = self._format_report_header() + "\n\n" + report
            return full_report

        except Exception as e:
            logger.error(f"LLM generation failed: {e}. Falling back to template.")
            return self._generate_with_template(portfolio_data)

    def _build_prompt(self, portfolio_data):
        """Build the LLM prompt from portfolio data."""
        metrics = portfolio_data.get("metrics", {})
        weights = portfolio_data.get("current_weights", [])
        regime = portfolio_data.get("regime", "unknown")
        tickers = portfolio_data.get("tickers", ["SPY", "AGG", "GLD"])

        prompt = f"""You are an expert financial analyst. Generate a professional investment report based on the following portfolio data.
Crucially, explain the **Adaptive Scaling Flow**: How the detected REGIME led to an ALLOCATION CHANGE, which was then subjected to RISK SCALING (volatility targeting and drawdown protection).

Performance Metrics:
- CAGR: {metrics.get('CAGR', 'N/A')}
- Sharpe Ratio: {metrics.get('Sharpe', 'N/A')}
- Maximum Drawdown: {metrics.get('Max Drawdown', 'N/A')}
- Volatility: {metrics.get('Volatility', 'N/A')}

Current Allocations:
"""
        for i, ticker in enumerate(tickers):
            w = weights[i] if i < len(weights) else 0
            prompt += f"- {ticker}: {w:.1%}\n"

        prompt += f"""
Current Market Regime: {regime} ({self._describe_regime(regime)})

Please provide:
1. Executive Summary: Explain the logic chain: Regime -> Allocation -> Risk Scaling.
2. Performance Analysis: Compare risk-adjusted vs raw performance.
3. Risk Assessment: Focus on how scaling protected against drawdown.
4. Current Positioning & Rationale: Link the current weights directly to the regime.
5. Outlook & Recommendations.

Write in professional financial language:"""

        return prompt

    def _generate_with_template(self, portfolio_data):
        """Generate report using structured templates (no LLM required)."""
        metrics = portfolio_data.get("metrics", {})
        weights = portfolio_data.get("current_weights", [])
        regime = portfolio_data.get("regime", "unknown")
        tickers = portfolio_data.get("tickers", ["SPY", "AGG", "GLD"])
        stress_results = portfolio_data.get("stress_results", {})
        benchmark_comparison = portfolio_data.get("benchmark_comparison", None)

        report = self._format_report_header()
        report += "\n\n"

        # ─── Executive Summary ────────────────────────────────────────
        report += "📋 EXECUTIVE SUMMARY\n"
        report += "─" * 50 + "\n"

        cagr = metrics.get("CAGR", 0)
        sharpe = metrics.get("Sharpe", 0)
        max_dd = metrics.get("Max Drawdown", 0)
        vol = metrics.get("Volatility", 0)

        # Dynamic summary based on actual metrics
        if isinstance(cagr, (int, float)):
            if cagr > 0.10:
                perf_desc = "strong positive returns"
            elif cagr > 0.05:
                perf_desc = "moderate positive returns"
            elif cagr > 0:
                perf_desc = "modest positive returns"
            else:
                perf_desc = "negative returns"
        else:
            perf_desc = "unquantified returns"

        regime_desc = self._describe_regime(regime)

        report += (
            f"The adaptive portfolio engine has delivered {perf_desc} "
            f"with a CAGR of {self._fmt(cagr, pct=True)} and a Sharpe ratio of {self._fmt(sharpe)}. "
            f"The system currently operates in a {regime_desc} market regime. "
            f"Maximum drawdown has been contained to {self._fmt(max_dd, pct=True)}, "
            f"demonstrating effective risk control.\n\n"
        )

        # ─── Performance Analysis ─────────────────────────────────────
        report += "📊 PERFORMANCE ANALYSIS\n"
        report += "─" * 50 + "\n"
        report += f"  CAGR:              {self._fmt(cagr, pct=True)}\n"
        report += f"  Annualized Vol:    {self._fmt(vol, pct=True)}\n"
        report += f"  Sharpe Ratio:      {self._fmt(sharpe)}\n"
        report += f"  Sortino Ratio:     {self._fmt(metrics.get('Sortino', 0))}\n"
        report += f"  Calmar Ratio:      {self._fmt(metrics.get('Calmar', 0))}\n"
        report += f"  Max Drawdown:      {self._fmt(max_dd, pct=True)}\n"
        report += f"  CVaR (95%):        {self._fmt(metrics.get('CVaR', 0), pct=True)}\n\n"

        # ─── Risk Assessment ──────────────────────────────────────────
        report += "🛡 RISK ASSESSMENT\n"
        report += "─" * 50 + "\n"

        risk_level = self._assess_risk_level(metrics)
        report += f"  Overall Risk Level: {risk_level}\n"

        if isinstance(max_dd, (int, float)):
            if abs(max_dd) < 0.10:
                report += "  Drawdown Control:   ✅ Excellent (< 10%)\n"
            elif abs(max_dd) < 0.20:
                report += "  Drawdown Control:   ⚠️ Moderate (10-20%)\n"
            else:
                report += "  Drawdown Control:   ❌ Needs attention (> 20%)\n"

        if isinstance(vol, (int, float)):
            if vol < 0.10:
                report += "  Volatility:         ✅ Below target\n"
            elif vol < 0.15:
                report += "  Volatility:         ⚠️ Within range\n"
            else:
                report += "  Volatility:         ❌ Above target\n"

        report += "\n"

        # ─── Current Positioning ──────────────────────────────────────
        report += "📈 CURRENT POSITIONING\n"
        report += "─" * 50 + "\n"

        for i, ticker in enumerate(tickers):
            w = weights[i] if i < len(weights) else 0
            bar_len = int(abs(w) * 30) if isinstance(w, (int, float)) else 0
            bar = "█" * bar_len
            report += f"  {ticker:6s} {bar:30s} {self._fmt(w, pct=True)}\n"

        report += f"\n  Regime: {regime_desc}\n"
        report += f"  {self._describe_positioning(weights, tickers, regime)}\n\n"

        # ─── Stress Test Results ──────────────────────────────────────
        if stress_results:
            report += "⚡ STRESS TEST RESULTS\n"
            report += "─" * 50 + "\n"
            for name, result in stress_results.items():
                status = "✅" if result.get("passed", False) else "❌"
                scenario = result.get("scenario", name)
                dd = result.get("max_drawdown", 0)
                report += f"  {status} {scenario:30s} DD: {self._fmt(dd, pct=True)}\n"
            report += "\n"

        # ─── Benchmark Comparison ─────────────────────────────────────
        if benchmark_comparison is not None:
            report += "📋 BENCHMARK COMPARISON\n"
            report += "─" * 50 + "\n"
            if isinstance(benchmark_comparison, pd.DataFrame):
                report += benchmark_comparison.to_string(index=False)
            else:
                report += str(benchmark_comparison)
            report += "\n\n"

        # ─── Recommendations ──────────────────────────────────────────
        report += "💡 OUTLOOK & RECOMMENDATIONS\n"
        report += "─" * 50 + "\n"
        report += self._generate_recommendations(metrics, regime, weights, tickers)
        report += "\n"

        report += "\n" + "=" * 60 + "\n"
        report += f"Report generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        report += "Adaptive Portfolio AI — Autonomous Engine\n"
        report += "=" * 60

        return report

    # ─── Formatting Helpers ───────────────────────────────────────────

    def _format_report_header(self):
        separator = "=" * 60
        return (
            separator + "\n"
            + "    📊 ADAPTIVE PORTFOLIO AI\n"
            + "    Investment Analysis Report\n"
            + separator
        )

    def _fmt(self, value, pct=False):
        """Format a numeric value."""
        if value is None or value == "N/A":
            return "N/A"
        try:
            if pct:
                return f"{float(value):.2%}"
            return f"{float(value):.4f}"
        except (ValueError, TypeError):
            return str(value)

    def _describe_regime(self, regime):
        """Convert regime label to description."""
        regime_map = {
            0: "low-volatility / bullish",
            1: "transitional / neutral",
            2: "high-volatility / bearish",
        }
        try:
            r_idx = int(regime)
            return regime_map.get(r_idx, f"regime {r_idx}")
        except (ValueError, TypeError):
            return str(regime)

    def _assess_risk_level(self, metrics):
        """Assess overall portfolio risk level."""
        max_dd = abs(metrics.get("Max Drawdown", 0))
        vol = metrics.get("Volatility", 0)

        if not isinstance(max_dd, (int, float)) or not isinstance(vol, (int, float)):
            return "⚠️ UNCERTAIN"

        if max_dd < 0.10 and vol < 0.10:
            return "🟢 LOW"
        elif max_dd < 0.20 and vol < 0.15:
            return "🟡 MODERATE"
        elif max_dd < 0.30 and vol < 0.25:
            return "🟠 ELEVATED"
        else:
            return "🔴 HIGH"

    def _describe_positioning(self, weights, tickers, regime):
        """Generate positioning rationale based on weights and regime."""
        if not weights or len(weights) == 0:
            return "Portfolio positioning data unavailable."

        weights = [float(w) if isinstance(w, (int, float)) else 0 for w in weights]

        max_idx = np.argmax(weights)
        max_ticker = tickers[max_idx] if max_idx < len(tickers) else "Unknown"
        max_weight = weights[max_idx]

        description = f"The portfolio is primarily positioned in {max_ticker} ({max_weight:.1%}). "

        regime_val = int(regime) if isinstance(regime, (int, float)) else 0

        if regime_val == 0:
            description += "This reflects a risk-on stance appropriate for the current bullish regime. "
            description += "LOGIC: High-confidence regime -> Higher base allocation -> Loose risk scaling."
        elif regime_val == 2:
            description += "The system has shifted to defensive positioning given the bearish signals. "
            description += "LOGIC: High-vol regime -> Defensive allocation -> Tight risk scaling (leveraged down)."
        else:
            description += "The allocation reflects balanced positioning for the transitional environment. "
            description += "LOGIC: Neutral regime -> Balanced allocation -> Standard risk scaling."

        return description

    def _generate_recommendations(self, metrics, regime, weights, tickers):
        """Generate forward-looking recommendations."""
        lines = []

        sharpe = metrics.get("Sharpe", 0)
        max_dd = metrics.get("Max Drawdown", 0)

        if isinstance(sharpe, (int, float)):
            if sharpe > 1.0:
                lines.append("  • Strong risk-adjusted returns. Maintain current allocation strategy.")
            elif sharpe > 0.5:
                lines.append("  • Acceptable risk-adjusted returns. Consider optimization opportunities.")
            else:
                lines.append("  • Risk-adjusted returns below target. Review allocation parameters.")

        if isinstance(max_dd, (int, float)):
            if abs(max_dd) > 0.20:
                lines.append("  • Drawdown exceeds comfort level. Consider tightening risk limits.")
            else:
                lines.append("  • Drawdown well-controlled. Risk management is effective.")

        regime_val = int(regime) if isinstance(regime, (int, float)) else 0
        if regime_val == 2:
            lines.append("  • Bearish regime detected. Consider increasing defensive allocations.")
            lines.append("  • Monitor regime transition signals for potential recovery opportunities.")
        elif regime_val == 0:
            lines.append("  • Bullish regime sustained. Continue opportunistic positioning.")
        else:
            lines.append("  • Transitional regime. Maintain balanced approach with close monitoring.")

        lines.append("  • Continue real-time risk monitoring and stress testing.")

        return "\n".join(lines) if lines else "  No specific recommendations at this time."

    def save_report(self, report, path="data/processed/investment_report.txt"):
        """Save generated report to file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"Report saved to {path}")
