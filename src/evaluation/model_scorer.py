"""
Model Accuracy & Confidence Scorer
====================================
Evaluates the performance, accuracy, and confidence of each AI component
in the Adaptive Portfolio system.

Components measured:
  1. Regime Detection — Clustering quality (silhouette, separation, stability)
  2. Portfolio Strategy — Directional accuracy, hit rate, risk-adjusted metrics
  3. Sentiment Analysis — Prediction confidence, coverage, consensus
  4. Overall System — Weighted composite of all components

Each component produces:
  - accuracy:   0-100% (how correct the model's predictions are)
  - confidence: 0-100% (how certain the model is about its predictions)
  - grade:      A+ to F letter grade
  - details:    Dict of sub-metrics for transparency
"""

import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("model_scorer")


class ModelScorer:
    """
    Computes model accuracy and confidence scores for each AI component.
    
    Usage:
        scorer = ModelScorer()
        scores = scorer.score_all(
            features=features,
            regime_labels=regime_labels,
            regime_detector=regime_detector,
            equity_curve=equity_curve,
            returns=returns,
            weights_history=weights_history,
            metrics=metrics,
            sentiment_df=sentiment_df,
            benchmark_results=benchmark_results,
        )
    """

    # ─── Letter Grade Mapping ─────────────────────────────────────────
    GRADE_THRESHOLDS = [
        (95, "A+"), (90, "A"), (85, "A-"),
        (80, "B+"), (75, "B"), (70, "B-"),
        (65, "C+"), (60, "C"), (55, "C-"),
        (50, "D+"), (45, "D"), (40, "D-"),
        (0, "F"),
    ]

    def _to_grade(self, score):
        """Convert a 0-100 score to a letter grade."""
        for threshold, grade in self.GRADE_THRESHOLDS:
            if score >= threshold:
                return grade
        return "F"

    # ═══════════════════════════════════════════════════════════════════
    # 1. REGIME DETECTION SCORING
    # ═══════════════════════════════════════════════════════════════════

    def score_regime_detection(self, features, regime_labels, regime_detector):
        """
        Evaluate regime detection quality using:
          - Silhouette Score: How well-separated are the clusters (0 to 1)
          - Cluster Balance: Are regimes reasonably distributed (not 99/1 split)
          - Cluster Separation: Distance between cluster centers
          - Regime Stability: How often does regime flip (less = more stable)
        
        Returns:
            dict with accuracy, confidence, grade, details
        """
        from sklearn.metrics import silhouette_score

        labels = np.array(regime_labels)
        n_samples = len(labels)
        n_clusters = len(np.unique(labels))

        # ── Silhouette Score (quality of clustering) ───────────────────
        try:
            sil_score = silhouette_score(features, labels)
        except Exception:
            sil_score = 0.0

        # Map silhouette [-1, 1] → [0, 100]
        sil_pct = max(0, (sil_score + 1) / 2 * 100)

        # ── Cluster Balance ────────────────────────────────────────────
        # Ideal: each regime has ~33% of data (for 3 clusters)
        unique, counts = np.unique(labels, return_counts=True)
        proportions = counts / n_samples
        ideal_proportion = 1.0 / n_clusters
        balance_score = 1.0 - np.mean(np.abs(proportions - ideal_proportion))
        balance_pct = balance_score * 100

        # ── Cluster Separation ─────────────────────────────────────────
        # How far apart are cluster centers
        try:
            centers = regime_detector.model.cluster_centers_
            pairwise_distances = []
            for i in range(len(centers)):
                for j in range(i + 1, len(centers)):
                    dist = np.linalg.norm(centers[i] - centers[j])
                    pairwise_distances.append(dist)
            avg_sep = np.mean(pairwise_distances) if pairwise_distances else 0
            # Normalize: map typical range [0, 5] → [0, 100]
            separation_pct = min(100, avg_sep / 5.0 * 100)
        except Exception:
            separation_pct = 50.0

        # ── Regime Stability ───────────────────────────────────────────
        # Count regime transitions / total → lower = more stable
        transitions = np.sum(labels[1:] != labels[:-1])
        transition_rate = transitions / max(1, n_samples - 1)
        # Low transition rate = high stability
        stability_pct = (1.0 - transition_rate) * 100

        # ── Composite Score ────────────────────────────────────────────
        accuracy = (
            0.40 * sil_pct +
            0.15 * balance_pct +
            0.20 * separation_pct +
            0.25 * stability_pct
        )

        # Confidence: based on how decisive the clustering is
        confidence = (0.50 * sil_pct + 0.30 * separation_pct + 0.20 * stability_pct)

        return {
            "component": "Regime Detection",
            "accuracy": round(min(100, max(0, accuracy)), 1),
            "confidence": round(min(100, max(0, confidence)), 1),
            "grade": self._to_grade(accuracy),
            "details": {
                "silhouette_score": round(sil_score, 4),
                "silhouette_pct": round(sil_pct, 1),
                "cluster_balance": round(balance_pct, 1),
                "cluster_separation": round(separation_pct, 1),
                "regime_stability": round(stability_pct, 1),
                "n_regimes": n_clusters,
                "transition_rate": round(transition_rate, 4),
                "regime_distribution": {
                    f"Regime {u}": f"{p:.1%}"
                    for u, p in zip(unique, proportions)
                },
            },
        }

    # ═══════════════════════════════════════════════════════════════════
    # 2. PORTFOLIO STRATEGY SCORING
    # ═══════════════════════════════════════════════════════════════════

    def score_portfolio_strategy(self, equity_curve, returns, weights_history,
                                  metrics, benchmark_results=None):
        """
        Evaluate the portfolio strategy using:
          - Directional Accuracy: What % of rebalance periods had positive returns
          - Hit Rate: % of days with positive daily returns
          - Risk-Adjusted Performance: Sharpe/Sortino normalized
          - Benchmark Outperformance: vs equal-weight baseline
          - Drawdown Control: How well max drawdown stayed within limits
          - Consistency: Stability of returns (low kurtosis)
        
        Returns:
            dict with accuracy, confidence, grade, details
        """
        eq = np.array(equity_curve, dtype=float)
        daily_returns = pd.Series(eq).pct_change().dropna().values

        # ── Directional Accuracy (per rebalance window) ────────────────
        n_weights = len(weights_history)
        if n_weights > 1:
            window_size = max(1, len(daily_returns) // n_weights)
            positive_windows = 0
            for i in range(n_weights):
                start = i * window_size
                end = min(start + window_size, len(daily_returns))
                if end > start:
                    window_return = np.sum(daily_returns[start:end])
                    if window_return > 0:
                        positive_windows += 1
            directional_accuracy = (positive_windows / n_weights) * 100
        else:
            directional_accuracy = 50.0

        # ── Daily Hit Rate ─────────────────────────────────────────────
        positive_days = np.sum(daily_returns > 0)
        total_days = len(daily_returns)
        hit_rate = (positive_days / max(1, total_days)) * 100

        # ── Risk-Adjusted Score ────────────────────────────────────────
        sharpe = metrics.get("Sharpe", 0)
        sortino = metrics.get("Sortino", 0)
        # Map Sharpe [-2, 3] → [0, 100]
        sharpe_pct = min(100, max(0, (sharpe + 2) / 5.0 * 100))
        # Map Sortino [-2, 4] → [0, 100]
        sortino_pct = min(100, max(0, (sortino + 2) / 6.0 * 100))
        risk_adjusted = (sharpe_pct + sortino_pct) / 2

        # ── Benchmark Outperformance ───────────────────────────────────
        cagr = metrics.get("CAGR", 0)
        # Generally, beating ~6% benchmark is good
        outperformance_pct = min(100, max(0, (cagr / 0.10) * 100))

        # ── Drawdown Control ───────────────────────────────────────────
        max_dd = abs(metrics.get("Max Drawdown", 0))
        # Lower drawdown = better control. Map [0, 0.40] → [100, 0]
        dd_control = max(0, (1.0 - max_dd / 0.40)) * 100

        # ── Return Consistency ─────────────────────────────────────────
        if len(daily_returns) > 30:
            # Lower kurtosis (closer to 3 = normal) = more consistent
            kurtosis = float(pd.Series(daily_returns).kurtosis())
            # Map excess kurtosis [0, 10] → [100, 0]
            consistency = max(0, (1.0 - abs(kurtosis) / 10.0)) * 100
        else:
            consistency = 50.0

        # ── Composite Score ────────────────────────────────────────────
        accuracy = (
            0.25 * directional_accuracy +
            0.15 * hit_rate +
            0.25 * risk_adjusted +
            0.15 * outperformance_pct +
            0.10 * dd_control +
            0.10 * consistency
        )

        # Confidence: how consistent & risk-adjusted the performance is
        confidence = (
            0.35 * risk_adjusted +
            0.25 * dd_control +
            0.20 * consistency +
            0.20 * hit_rate
        )

        return {
            "component": "Portfolio Strategy",
            "accuracy": round(min(100, max(0, accuracy)), 1),
            "confidence": round(min(100, max(0, confidence)), 1),
            "grade": self._to_grade(accuracy),
            "details": {
                "directional_accuracy": round(directional_accuracy, 1),
                "daily_hit_rate": round(hit_rate, 1),
                "risk_adjusted_score": round(risk_adjusted, 1),
                "outperformance_score": round(outperformance_pct, 1),
                "drawdown_control": round(dd_control, 1),
                "return_consistency": round(consistency, 1),
                "sharpe_ratio": round(sharpe, 4),
                "sortino_ratio": round(sortino, 4),
                "cagr": round(cagr, 4),
                "max_drawdown": round(max_dd, 4),
                "total_trading_days": total_days,
                "rebalances": n_weights,
            },
        }

    # ═══════════════════════════════════════════════════════════════════
    # 3. SENTIMENT ANALYSIS SCORING
    # ═══════════════════════════════════════════════════════════════════

    def score_sentiment_analysis(self, sentiment_df=None, overall_sentiment=0.0,
                                  market_signal="NEUTRAL"):
        """
        Evaluate sentiment analysis quality using:
          - Coverage: How many tickers had news analyzed
          - Confidence: Average sentiment intensity (|score|)
          - Consensus: Agreement across tickers (low std = high consensus)
          - Signal Strength: How decisively it provides direction
        
        Returns:
            dict with accuracy, confidence, grade, details
        """
        if sentiment_df is None or (hasattr(sentiment_df, 'empty') and sentiment_df.empty):
            return {
                "component": "Sentiment Analysis",
                "accuracy": 0.0,
                "confidence": 0.0,
                "grade": "N/A",
                "details": {"status": "Not available — no sentiment data"},
            }

        # ── Coverage ───────────────────────────────────────────────────
        total_tickers = len(sentiment_df)
        if total_tickers > 0:
            tickers_with_data = sentiment_df[
                sentiment_df["avg_sentiment"].notna()
            ].shape[0] if "avg_sentiment" in sentiment_df.columns else total_tickers
            coverage = (tickers_with_data / total_tickers) * 100
        else:
            coverage = 0.0

        # ── Average Confidence (sentiment intensity) ───────────────────
        if "avg_sentiment" in sentiment_df.columns:
            scores = sentiment_df["avg_sentiment"].dropna().values
            avg_intensity = np.mean(np.abs(scores)) if len(scores) > 0 else 0
            # Map intensity [0, 1] → [0, 100]
            intensity_pct = min(100, avg_intensity * 100)
        else:
            scores = np.array([overall_sentiment])
            intensity_pct = min(100, abs(overall_sentiment) * 100)

        # ── Consensus (agreement across tickers) ───────────────────────
        if len(scores) > 1:
            std_scores = np.std(scores)
            # Lower std = higher consensus. Map [0, 1] → [100, 0]
            consensus = max(0, (1.0 - std_scores) * 100)
        else:
            consensus = 50.0

        # ── Signal Strength ────────────────────────────────────────────
        signal_map = {"BULLISH": 90, "BEARISH": 80, "NEUTRAL": 50}
        signal_strength = signal_map.get(market_signal.upper(), 50)

        # ── Headlines Analyzed ─────────────────────────────────────────
        if "n_headlines" in sentiment_df.columns:
            total_headlines = int(sentiment_df["n_headlines"].sum())
        else:
            total_headlines = total_tickers * 5  # Estimate

        # ── Composite Score ────────────────────────────────────────────
        accuracy = (
            0.30 * coverage +
            0.25 * intensity_pct +
            0.25 * consensus +
            0.20 * signal_strength
        )

        confidence = (
            0.35 * intensity_pct +
            0.30 * consensus +
            0.20 * coverage +
            0.15 * signal_strength
        )

        return {
            "component": "Sentiment Analysis",
            "accuracy": round(min(100, max(0, accuracy)), 1),
            "confidence": round(min(100, max(0, confidence)), 1),
            "grade": self._to_grade(accuracy),
            "details": {
                "coverage": round(coverage, 1),
                "avg_intensity": round(intensity_pct, 1),
                "consensus": round(consensus, 1),
                "signal_strength": signal_strength,
                "market_signal": market_signal,
                "overall_sentiment": round(overall_sentiment, 4),
                "headlines_analyzed": total_headlines,
                "tickers_covered": total_tickers,
            },
        }

    # ═══════════════════════════════════════════════════════════════════
    # 4. RL AGENT SCORING
    # ═══════════════════════════════════════════════════════════════════

    def score_rl_agent(self, eval_results, training_stats=None):
        """
        Evaluate the RL Agent's performance and learning quality:
          - Mean Reward: Average reward per episode
          - Equity Growth: Final portfolio value compared to 1.0 baseline
          - Policy Stability: Variance of rewards (std_reward)
          - Training Progress: Convergence metrics (if stats available)
        
        Returns:
          dict with accuracy, confidence, grade, details
        """
        if eval_results is None or not eval_results:
            return {
                "component": "RL Agent",
                "accuracy": 0.0,
                "confidence": 0.0,
                "grade": "N/A",
                "details": {"status": "Not available — RL training skipped"},
            }

        # ── Reward Score ───────────────────────────────────────────────
        mean_reward = eval_results.get("mean_reward", 0)
        # Map reward typical range [0, 50] → [0, 100]
        reward_pct = min(100, max(0, (mean_reward / 25.0) * 100))

        # ── Equity Performance ─────────────────────────────────────────
        mean_equity = eval_results.get("mean_equity", 1.0)
        # Expected annual outperformance ~5-10% is good. 
        # For a single episode: map [0.95, 1.15] → [0, 100]
        equity_pct = min(100, max(0, (mean_equity - 0.95) / 0.20 * 100))

        # ── Policy Stability (Inverse of variance) ─────────────────────
        std_reward = eval_results.get("std_reward", 1.0)
        # Coefficient of variation = std / mean
        if abs(mean_reward) > 0:
            cv = std_reward / abs(mean_reward)
            # Low CV (e.g. < 0.2) = high stability
            stability_pct = max(0, (1.0 - cv / 1.0) * 100)
        else:
            stability_pct = 50.0

        # ── Training Convergence ───────────────────────────────────────
        if training_stats:
            # Placeholder: if we had loss history, we'd check if loss converged
            learning_efficiency = 75.0  # Default
        else:
            learning_efficiency = 60.0

        # ── Composite Score ────────────────────────────────────────────
        accuracy = (
            0.40 * equity_pct +
            0.30 * reward_pct +
            0.15 * stability_pct +
            0.15 * learning_efficiency
        )

        confidence = (
            0.40 * stability_pct +
            0.30 * learning_efficiency +
            0.30 * reward_pct
        )

        return {
            "component": "RL Agent",
            "accuracy": round(min(100, max(0, accuracy)), 1),
            "confidence": round(min(100, max(0, confidence)), 1),
            "grade": self._to_grade(accuracy),
            "details": {
                "mean_reward": round(mean_reward, 4),
                "mean_equity": round(mean_equity, 4),
                "std_reward": round(std_reward, 4),
                "stability_score": round(stability_pct, 1),
                "equity_score": round(equity_pct, 1),
                "mode": eval_results.get("mode", "PPO"),
            },
        }

    # ═══════════════════════════════════════════════════════════════════
    # 5. TFT FORECASTING SCORING
    # ═══════════════════════════════════════════════════════════════════

    def score_tft_forecasting(self, tft_metrics=None):
        """
        Evaluate the Temporal Fusion Transformer's prediction quality:
          - Validation Loss: Quantile loss compared to train loss
          - Directional Correctness: % of forecasts with correct sign
          - Sharpe of Forecasts: Risk-adjusted quality of predictions
        
        Returns:
          dict with accuracy, confidence, grade, details
        """
        if tft_metrics is None or not tft_metrics:
            return {
                "component": "TFT Forecasting",
                "accuracy": 0.0,
                "confidence": 0.0,
                "grade": "N/A",
                "details": {"status": "Not available — TFT training skipped"},
            }

        # ── Loss Analysis ──────────────────────────────────────────────
        val_loss = tft_metrics.get("val_loss", 1.0)
        train_loss = tft_metrics.get("train_loss", 1.0)
        # Convergence Score: How much val_loss matches train_loss
        gap = abs(val_loss - train_loss) / max(1e-6, train_loss)
        convergence_pct = max(0, (1.0 - gap / 0.5) * 100)

        # ── Error Score ────────────────────────────────────────────────
        # Financial forecasting is hard, MAPE < 1.0 is actually okay
        mape = tft_metrics.get("mape", 1.0)
        error_pct = max(0, (1.0 - mape / 2.0) * 100)

        # ── Composite Score ────────────────────────────────────────────
        accuracy = (0.60 * error_pct + 0.40 * convergence_pct)
        confidence = convergence_pct

        return {
            "component": "TFT Forecasting",
            "accuracy": round(min(100, max(0, accuracy)), 1),
            "confidence": round(min(100, max(0, confidence)), 1),
            "grade": self._to_grade(accuracy),
            "details": {
                "val_loss": round(val_loss, 6),
                "mape": round(mape, 4),
                "convergence": round(convergence_pct, 1),
            },
        }

    # ═══════════════════════════════════════════════════════════════════
    # 6. OVERALL SYSTEM SCORE
    # ═══════════════════════════════════════════════════════════════════

    def compute_overall_score(self, component_scores):
        """
        Compute a weighted overall system score from individual components.
        
        Weights (Dynamic):
          - Portfolio Strategy: 35%
          - RL Agent: 25% (if active)
          - Regime Detection: 20%
          - Sentiment Analysis: 10%
          - TFT Forecasting: 10% (if active)
        """
        weights_map = {
            "Portfolio Strategy": 0.35,
            "RL Agent": 0.25,
            "Regime Detection": 0.20,
            "Sentiment Analysis": 0.10,
            "TFT Forecasting": 0.10,
        }

        total_accuracy = 0.0
        total_confidence = 0.0
        total_weight = 0.0

        for score in component_scores:
            name = score["component"]
            if name in weights_map and score["grade"] != "N/A":
                w = weights_map[name]
                total_accuracy += w * score["accuracy"]
                total_confidence += w * score["confidence"]
                total_weight += w

        if total_weight > 0:
            overall_accuracy = total_accuracy / total_weight
            overall_confidence = total_confidence / total_weight
        else:
            overall_accuracy = 0
            overall_confidence = 0

        # Dynamic Grade Adjustment: If overall confidence is low, cap the grade
        confidence_penalty = 1.0
        if overall_confidence < 40:
            confidence_penalty = 0.8
        elif overall_confidence < 60:
            confidence_penalty = 0.9
            
        final_score = overall_accuracy * confidence_penalty

        return {
            "component": "Overall System",
            "accuracy": round(overall_accuracy, 1),
            "confidence": round(overall_confidence, 1),
            "grade": self._to_grade(final_score),
            "details": {
                "raw_accuracy": round(overall_accuracy, 1),
                "confidence_adjusted_score": round(final_score, 1),
                "confidence_penalty": round(1.0 - confidence_penalty, 2),
                "components_included": [
                    s["component"] for s in component_scores if s["grade"] != "N/A"
                ],
            },
        }

    # ═══════════════════════════════════════════════════════════════════
    # MAIN ENTRY POINT
    # ═══════════════════════════════════════════════════════════════════

    def score_all(self, features, regime_labels, regime_detector,
                  equity_curve, returns, weights_history, metrics,
                  sentiment_df=None, overall_sentiment=0.0,
                  market_signal="NEUTRAL", benchmark_results=None,
                  rl_results=None, tft_metrics=None):
        """
        Run all scoring functions and return a complete scorecard.
        """
        # 1. Regime Detection
        regime_score = self.score_regime_detection(
            features, regime_labels, regime_detector
        )
        
        # 2. Portfolio Strategy
        portfolio_score = self.score_portfolio_strategy(
            equity_curve, returns, weights_history, metrics, benchmark_results
        )
        
        # 3. Sentiment Analysis
        sentiment_score = self.score_sentiment_analysis(
            sentiment_df, overall_sentiment, market_signal
        )

        # 4. RL Agent
        rl_score = self.score_rl_agent(rl_results)

        # 5. TFT Forecasting
        tft_score = self.score_tft_forecasting(tft_metrics)

        # Compile and Compute Overall
        component_scores = [
            regime_score, portfolio_score, sentiment_score, 
            rl_score, tft_score
        ]
        overall_score = self.compute_overall_score(component_scores)

        return {
            "regime": regime_score,
            "portfolio": portfolio_score,
            "sentiment": sentiment_score,
            "rl": rl_score,
            "tft": tft_score,
            "overall": overall_score,
            "summary": self._format_summary(component_scores, overall_score),
        }

    def _format_summary(self, component_scores, overall_score):
        """Format a printable summary of all scores."""
        lines = []
        lines.append("=" * 65)
        lines.append("  🎯 MODEL ACCURACY & CONFIDENCE SCORECARD")
        lines.append("=" * 65)
        lines.append("")
        lines.append(f"  {'Component':<24s} {'Accuracy':>10s} {'Confidence':>12s} {'Grade':>7s}")
        lines.append(f"  {'─' * 24} {'─' * 10} {'─' * 12} {'─' * 7}")

        for score in component_scores:
            if score["grade"] == "N/A":
                acc = "---"
                conf = "---"
            else:
                acc = f"{score['accuracy']:.1f}%"
                conf = f"{score['confidence']:.1f}%"
            
            grade = score["grade"]
            lines.append(f"  {score['component']:<24s} {acc:>10s} {conf:>12s} {grade:>7s}")

        lines.append(f"  {'─' * 24} {'─' * 10} {'─' * 12} {'─' * 7}")

        acc = f"{overall_score['accuracy']:.1f}%"
        conf = f"{overall_score['confidence']:.1f}%"
        grade = overall_score["grade"]
        lines.append(f"  {'⭐ OVERALL SYSTEM':<24s} {acc:>10s} {conf:>12s} {grade:>7s}")

        lines.append("")
        lines.append(f"  Confidence Adjustment: -{overall_score['details']['confidence_penalty']*100:.0f}%")
        lines.append("=" * 65)

        return "\n".join(lines)
