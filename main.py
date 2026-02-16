"""
Adaptive Portfolio AI — Main Orchestration Pipeline
====================================================

Full end-to-end execution:
  Phase 1: Data → Features → Regime Detection → Backtesting → Metrics
  Phase 2: TFT Forecasting (optional, if model available)
  Phase 3: RL Allocation
  Phase 4: Explainability & Reporting
  Phase 5: Outputs & Export
"""

import sys
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data.downloader import download_data
from src.data.validator import validate_data
from src.data.feature_builder import build_features
from src.models.regime_detector import RegimeDetector
from src.risk.risk_controller import RiskController
from src.evaluation.backtester import walk_forward_backtest
from src.evaluation.performance_metrics import calculate_metrics
from src.evaluation.stress_testing import StressTestFramework
from src.evaluation.benchmark import BenchmarkSuite
from src.evaluation.model_scorer import ModelScorer
from src.explainability.decission_logger import DecisionLogger
from src.explainability.llm_report_generator import LLMReportGenerator
from src.explainability.shap_explainer import SHAPExplainer
from src.explainability.attention_visualizer import AttentionVisualizer
from src.ai.sentiment_analyzer import SentimentAnalyzer
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger("main")


def run_pipeline():
    logger.info("🚀 ADAPTIVE PORTFOLIO AI — Full Pipeline")
    config, model_cfg, train_cfg, risk_cfg = load_config("config/config.yml"), load_config("config/model_config.yaml"), load_config("config/training_config.yaml"), load_config("config/risk_config.yaml")
    tickers = config.get("tickers", ["SPY", "AGG", "GLD"])

    # Phase 1: Data & Regime
    prices = download_data(tickers, config["start_date"], config["end_date"])
    validate_data(prices)
    features, returns = build_features(prices)
    regime_detector = RegimeDetector(model_cfg["regime_detection"]["n_clusters"])
    regime_detector.fit(features)
    regime_labels = regime_detector.predict(features)
    logger.info(f"Detected regimes for {len(regime_labels)} days")

    # Phase 2: AI Alpha
    pred_ret, pred_vol, tft_metrics = None, None, None
    try:
        from src.training.train_tft import train_tft_model
        from src.models.tft_model import TFTPredictor
        tft_model, tft_metrics = train_tft_model(features, model_cfg.get("tft", {}))
        pred_ret, pred_vol = TFTPredictor(tft_model).get_rl_state_inputs(features)
    except Exception as e: logger.warning(f"Signal generation failed: {e}")

    # Phase 3: Backtesting
    risk_controller = RiskController()
    equity, weights = walk_forward_backtest(returns, risk_controller, train_cfg, risk_cfg, regime_labels=regime_labels, use_risk_engine=True, predicted_returns=pred_ret, predicted_volatility=pred_vol)
    equity_no, _ = walk_forward_backtest(returns, risk_controller, train_cfg, risk_cfg, regime_labels=regime_labels, use_risk_engine=False, predicted_returns=pred_ret, predicted_volatility=pred_vol)
    metrics, metrics_no = calculate_metrics(equity, risk_cfg), calculate_metrics(equity_no, risk_cfg)
    
    logger.info("Performance Comparison:")
    for k in ["CAGR", "Sharpe", "Max Drawdown"]:
        logger.info(f"  {k:15s}: WITH={metrics.get(k,0):.4f} WITHOUT={metrics_no.get(k,0):.4f}")

    # Phase 4: RL & Sentiment
    eval_results = None
    try:
        from src.training.train_rl import train_ppo_agent
        agent, eval_results = train_ppo_agent(returns, features, regime_labels, predicted_returns=pred_ret, predicted_volatility=pred_vol, total_timesteps=50000, config=config)
    except Exception as e: logger.warning(f"RL training skipped: {e}")

    sentiment_df, overall_sent, market_signal = None, 0.0, "NEUTRAL"
    try:
        sentiment_analyzer = SentimentAnalyzer()
        sentiment_df, overall_sent, market_signal = sentiment_analyzer.analyze_portfolio_sentiment(tickers)
        with open("data/processed/sentiment_report.txt", "w", encoding="utf-8") as f: f.write(sentiment_analyzer.generate_sentiment_report(tickers))
    except Exception as e: logger.warning(f"Sentiment analysis skipped: {e}")

    # Phase 5: Explainability
    DecisionLogger().log_batch(weights, regime_labels).export_full("data/processed")
    SHAPExplainer(model=regime_detector.model, feature_names=features.columns.tolist()).compute_shap_values(features)
    
    report_gen = LLMReportGenerator()
    report = report_gen.generate_report({"metrics": metrics, "current_weights": weights[-1].tolist(), "regime": int(regime_labels[-1]), "tickers": tickers})
    report_gen.save_report(report, "data/processed/investment_report.txt")

    # Final: Scoring & Benchmarks
    stress_results = StressTestFramework(returns, equity, weights, risk_controller).run_all_tests(risk_cfg)
    benchmark_suite = BenchmarkSuite(returns)
    benchmark_suite.run_all_benchmarks()
    
    model_scores = ModelScorer().score_all(features=features, regime_labels=regime_labels, regime_detector=regime_detector, equity_curve=equity, returns=returns, weights_history=weights, metrics=metrics, sentiment_df=sentiment_df, overall_sentiment=overall_sent, market_signal=market_signal, rl_results=eval_results, tft_metrics=tft_metrics)
    with open("data/processed/model_scorecard.txt", "w", encoding="utf-8") as f: f.write(model_scores["summary"])

    logger.info("✅ PIPELINE COMPLETE")
    return {"metrics": metrics, "equity_curve": equity, "weights_history": weights, "regime_labels": regime_labels, "report": report, "model_scores": model_scores}


if __name__ == "__main__":
    results = run_pipeline()

    print("\n" + "=" * 50)
    print("  FINAL PERFORMANCE METRICS")
    print("=" * 50)
    for key, value in results["metrics"].items():
        if isinstance(value, float):
            print(f"  {key:18s}: {value:>10.4f}")
