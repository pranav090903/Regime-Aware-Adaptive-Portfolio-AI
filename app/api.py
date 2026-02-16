import numpy as np
import json
import os
import sys
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
from typing import Dict, Any, List, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.data.downloader import download_data
from src.data.validator import validate_data
from src.data.feature_builder import build_features
from src.models.regime_detector import RegimeDetector
from src.risk.risk_controller import RiskController
from src.evaluation.backtester import walk_forward_backtest
from src.evaluation.performance_metrics import calculate_metrics
from src.evaluation.stress_testing import StressTestFramework
from src.evaluation.model_scorer import ModelScorer
from src.ai.sentiment_analyzer import SentimentAnalyzer
from src.utils.config_loader import load_config
from src.evaluation.benchmark import BenchmarkSuite
from src.explainability.decission_logger import DecisionLogger
from src.explainability.llm_report_generator import LLMReportGenerator

app = FastAPI(title="Adaptive Portfolio AI API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Global State ─────────────────────────────────────────────────
engine_state = {
    "initialized": False,
    "prices": None,
    "features": None,
    "returns": None,
    "regime_labels": None,
    "equity_curve": None,
    "weights_history": None,
    "metrics": None,
    "stress_results": None,
    "benchmark_results": None,
    "model_scores": None,
    "decision_logger": DecisionLogger(),
    "tickers": ["SPY", "AGG", "GLD"],
}

def sanitize(obj):
    """Sanitize numpy types for JSON serialization."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize(i) for i in obj]
    elif isinstance(obj, (np.floating, float)):
        return float(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif hasattr(obj, 'tolist'):
        return obj.tolist()
    return obj

def initialize_engine_logic():
    """Initialize the portfolio engine logic."""
    config = load_config("config/config.yml")
    model_cfg = load_config("config/model_config.yaml")
    train_cfg = load_config("config/training_config.yaml")
    risk_cfg = load_config("config/risk_config.yaml")

    tickers = config.get("tickers", ["SPY", "AGG", "GLD"])
    engine_state["tickers"] = tickers

    # Data pipeline
    prices = download_data(tickers, config["start_date"], config["end_date"])
    validate_data(prices)
    features, returns = build_features(prices)

    # Regime detection
    regime_detector = RegimeDetector(model_cfg["regime_detection"]["n_clusters"])
    regime_detector.fit(features)
    regime_labels = regime_detector.predict(features)

    # Risk controller & backtesting
    risk_controller = RiskController()
    equity_curve, weights_history = walk_forward_backtest(
        returns, risk_controller, train_cfg, risk_cfg, regime_labels
    )

    # Performance metrics
    metrics = calculate_metrics(equity_curve, risk_cfg)

    # Store state
    engine_state.update({
        "initialized": True,
        "prices": prices,
        "features": features,
        "returns": returns,
        "regime_labels": regime_labels,
        "equity_curve": equity_curve,
        "weights_history": weights_history,
        "metrics": metrics,
        "regime_detector": regime_detector,
        "risk_controller": risk_controller,
    })

    # Compute Model Scores
    try:
        scorer = ModelScorer()
        try:
            sa = SentimentAnalyzer()
            s_df, s_overall, s_signal = sa.analyze_portfolio_sentiment(tickers)
        except Exception:
            s_df, s_overall, s_signal = None, 0.0, "NEUTRAL"
            
        model_scores = scorer.score_all(
            features=features,
            regime_labels=regime_labels,
            regime_detector=regime_detector,
            equity_curve=equity_curve,
            returns=returns,
            weights_history=weights_history,
            metrics=metrics,
            sentiment_df=s_df,
            overall_sentiment=s_overall,
            market_signal=s_signal
        )
        engine_state["model_scores"] = model_scores
    except Exception as e:
        print(f"Scoring error: {e}")

    return metrics

# ─── API Routes ───────────────────────────────────────────────────

@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "initialized": engine_state["initialized"],
    }

@app.post("/api/initialize")
async def api_initialize():
    """Initialize the portfolio engine."""
    try:
        metrics = initialize_engine_logic()
        return {
            "status": "success",
            "metrics": sanitize(metrics),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/metrics")
async def get_metrics():
    """Get current performance metrics."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    return {
        "metrics": sanitize(engine_state["metrics"]),
    }

@app.get("/api/equity-curve")
async def get_equity_curve():
    """Get the equity curve data."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    equity = engine_state["equity_curve"]
    return {
        "equity_curve": sanitize(equity),
        "length": len(equity),
    }

@app.get("/api/allocations")
async def get_allocations():
    """Get current and historical allocations."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    weights = engine_state["weights_history"]
    tickers = engine_state["tickers"]

    current = weights[-1] if weights else []
    current_dict = {}
    if hasattr(current, '__iter__'):
        for i, t in enumerate(tickers):
            w = float(current[i]) if i < len(current) else 0
            current_dict[t] = w

    return {
        "current_weights": current_dict,
        "tickers": tickers,
        "history_length": len(weights),
    }

@app.get("/api/regime")
async def get_regime():
    """Get current market regime."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    labels = engine_state["regime_labels"]
    current = int(labels[-1]) if labels is not None and len(labels) > 0 else -1

    regime_names = {0: "Low Volatility / Bullish", 1: "Transitional", 2: "High Volatility / Bearish"}

    return {
        "current_regime": current,
        "regime_name": regime_names.get(current, "Unknown"),
        "regime_history": sanitize(labels) if labels is not None else [],
    }

@app.post("/api/stress-test")
async def run_stress_test():
    """Run stress testing suite."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    risk_cfg = load_config("config/risk_config.yaml")

    framework = StressTestFramework(
        engine_state["returns"],
        engine_state["equity_curve"],
        engine_state["weights_history"],
        engine_state["risk_controller"],
    )

    results = framework.run_all_tests(risk_cfg)
    engine_state["stress_results"] = results

    return {
        "status": "success",
        "results": sanitize(results),
        "report": framework.generate_report(),
    }

@app.post("/api/benchmark")
async def run_benchmark():
    """Run benchmark comparison suite."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    suite = BenchmarkSuite(engine_state["returns"])
    benchmarks = suite.run_all_benchmarks()
    engine_state["benchmark_results"] = benchmarks

    comparison = suite.compare_with_strategy(engine_state["equity_curve"])

    return {
        "status": "success",
        "comparison": comparison.to_dict(orient="records"),
        "report": suite.generate_report(engine_state["equity_curve"]),
    }

@app.get("/api/report")
async def generate_report_api():
    """Generate AI-powered investment report."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    generator = LLMReportGenerator()

    weights = engine_state["weights_history"]
    current_weights = weights[-1] if weights else []
    regime_labels = engine_state["regime_labels"]
    current_regime = int(regime_labels[-1]) if regime_labels is not None and len(regime_labels) > 0 else 0

    portfolio_data = {
        "metrics": engine_state["metrics"],
        "current_weights": sanitize(current_weights),
        "regime": current_regime,
        "tickers": engine_state["tickers"],
        "stress_results": engine_state.get("stress_results", {}),
    }

    report = generator.generate_report(portfolio_data)

    return {
        "status": "success",
        "report": report,
    }

@app.get("/api/scorecard")
async def get_scorecard():
    """Get model accuracy and confidence scorecard."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    scores = engine_state.get("model_scores")
    if not scores:
        raise HTTPException(status_code=404, detail="Scores not available")

    return {
        "status": "success",
        "scorecard": sanitize(scores),
    }

@app.get("/api/risk")
async def get_risk_metrics():
    """Get current risk monitoring data."""
    if not engine_state["initialized"]:
        raise HTTPException(status_code=400, detail="Engine not initialized")

    equity = engine_state["equity_curve"]
    metrics = engine_state["metrics"]

    # Calculate current drawdown
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    current_dd = float(drawdown.iloc[-1])

    # Recent volatility
    recent_returns = equity.pct_change().dropna().tail(20)
    recent_vol = float(recent_returns.std() * np.sqrt(252))

    return {
        "current_drawdown": current_dd,
        "max_drawdown": float(metrics.get("Max Drawdown", 0)),
        "recent_volatility": recent_vol,
        "target_volatility": 0.08,
        "cvar": float(metrics.get("CVaR", 0)),
        "sharpe": float(metrics.get("Sharpe", 0)),
    }

# ─── Main ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    print("Starting Adaptive Portfolio AI API (FastAPI)...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
