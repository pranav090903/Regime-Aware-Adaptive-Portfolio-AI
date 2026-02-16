# 🚀 Adaptive Portfolio AI

**Autonomous Adaptive Portfolio & Risk Management Engine**

*Quant + Deep Learning + Reinforcement Learning + Generative AI*

---

## 📌 Executive Summary

Adaptive Portfolio AI is a fully modular, research-grade autonomous portfolio management system that integrates:

- 📊 **Quantitative Finance** — Walk-forward backtesting, risk management
- 🧠 **Deep Learning** — Temporal Fusion Transformer forecasting
- 🎯 **Reinforcement Learning** — Autonomous portfolio allocation
- 🛡 **Advanced Risk Control** — **[HACKATHON WINNER]** Dual Risk Engine with HMM Regime Detection
- 📉 **Walk-Forward Validation** — Comparative analysis (With vs. Without Risk Engine)
- 🎲 **Market Regimes** — **[ADVANCED]** Hidden Markov Model (HMM) for temporal regime switching
- 🤖 **Generative AI** — Natural language reports explaining the "Regime -> Allocation -> Risk" chain
-  **Sentiment Analysis** — FinBERT-powered news analysis

The system learns from historical financial data, forecasts future market conditions, dynamically allocates capital, controls risk exposure, and generates natural-language investment explanations.

---

## 📁 Project Structure

```
adaptive_portfolio_ai/
│
├── main.py                          # 🚀 Main pipeline orchestrator
├── requirements.txt                 # Python dependencies
├── Dockerfile                       # Docker containerization
├── docker-compose.yml               # Docker Compose config
├── .env.example                     # Environment variable template
│
├── config/                          # ⚙️ Configuration
│   ├── config.yml                   #   General configuration
│   ├── model_config.yaml            #   Model hyperparameters
│   ├── risk_config.yaml             #   Risk management settings
│   └── training_config.yaml         #   Training parameters
│
├── src/                             # 📦 Source Code (Core Engine)
│   ├── __init__.py
│   │
│   ├── data/                        # 📥 Data Ingestion & Processing
│   │   ├── __init__.py
│   │   ├── downloader.py            #   Market data download (yfinance)
│   │   ├── validator.py             #   Data quality checks
│   │   └── feature_builder.py       #   Feature engineering pipeline
│   │
│   ├── models/                      # 🧠 ML Models
│   │   ├── __init__.py
│   │   ├── regime_detector.py       #   HMM market regime detection
│   │   └── tft_model.py             #   Temporal Fusion Transformer
│   │
│   ├── risk/                        # 🛡️ Risk Management
│   │   ├── __init__.py
│   │   └── risk_controller.py       #   Vol targeting, drawdown protection
│   │
│   ├── rl/                          # 🎯 Reinforcement Learning
│   │   ├── __init__.py
│   │   ├── rl_environment.py        #   Custom Gymnasium environment
│   │   └── rl_agent.py              #   PPO & SAC agents (SB3)
│   │
│   ├── ai/                          # 🤖 Generative AI
│   │   ├── __init__.py
│   │   └── sentiment_analyzer.py    #   FinBERT sentiment analysis
│   │
│   ├── evaluation/                  # 📊 Backtesting & Evaluation
│   │   ├── __init__.py
│   │   ├── backtester.py            #   Walk-forward backtester
│   │   ├── performance_metrics.py   #   CAGR, Sharpe, Sortino, etc.
│   │   ├── stress_testing.py        #   Crisis scenario simulation
│   │   ├── benchmark.py             #   Benchmark comparison suite
│   │   └── model_scorer.py          #   Model accuracy & confidence scoring
│   │
│   ├── explainability/              # 📖 Explainability & Reporting
│   │   ├── __init__.py
│   │   ├── shap_explainer.py        #   SHAP feature attribution
│   │   ├── attention_visualizer.py  #   TFT attention weights
│   │   ├── decission_logger.py      #   Decision audit trail
│   │   └── llm_report_generator.py  #   LLM-based report generation
│   │
│   ├── training/                    # 🏋️ Model Training
│   │   ├── __init__.py
│   │   ├── train_tft.py             #   TFT training pipeline
│   │   ├── train_rl.py              #   RL agent training pipeline
│   │   └── hyperparameter_tuning.py #   Hyperparameter optimization
│   │
│   └── utils/                       # 🔧 Shared Utilities
│       ├── __init__.py
│       ├── logger.py                #   Logging configuration
│       ├── config_loader.py         #   YAML config loader
│       └── data_utils.py            #   Data helper functions
│
├── app/                             # 🌐 Web Application
│   ├── dashboard.py                 #   Streamlit dashboard (7 tabs)
│   ├── api.py                       #   Flask REST API
│   └── app.py                       #   Landing page
│
├── data/                            # 📂 Data Storage
│   ├── raw/                         #   Raw downloaded market data
│   ├── features/                    #   Engineered features
│   └── processed/                   #   Pipeline outputs & reports
│
├── models/                          # 💾 Saved Models
│   ├── checkpoints/                 #   Training checkpoints
│   ├── trained_tft/                 #   Trained TFT models
│   └── trained_rl/                  #   Trained RL agents
│
├── tests/                           # 🧪 Test Suite
│   └── __init__.py
│
├── notebooks/                       # 📓 Research Notebooks
│   └── research_experiments.ipynb   #   Exploratory analysis
│
└── docs/                            # 📚 Documentation
```

---

## 🧠 System Architecture

```
Market Data (yfinance)
     ↓
Data Validation & Cleaning         ─── src/data/
     ↓
Feature Engineering
     ↓
Temporal Fusion Transformer        ─── src/models/tft_model.py
     ↓
Predicted Returns + Volatility
     ↓
Regime Detection (HMM)            ─── src/models/regime_detector.py
     ↓
RL Allocator (PPO/SAC)            ─── src/rl/
     ↓
Risk Controller                    ─── src/risk/
     ↓
Walk-Forward Backtester            ─── src/evaluation/
     ↓
Sentiment Analysis (FinBERT)       ─── src/ai/sentiment_analyzer.py
     ↓
Explainability + LLM Reports      ─── src/explainability/
     ↓
Dashboard + API                  ─── app/
```

---

## 📦 Module Guide

### `src/data/` — Data Ingestion & Processing
Handles market data download via yfinance, validation, and feature engineering (returns, volatility, momentum, drawdown).

### `src/models/` — Core ML Models
Contains the regime detector (KMeans/HMM clustering) and Temporal Fusion Transformer for multi-horizon forecasting.

### `src/risk/` — Risk Management
Portfolio risk controller with:
- Volatility targeting (scale exposure to match target vol)
- Graduated drawdown protection (25-100% exposure based on DD severity)
- Position limits and leverage constraints

### `src/rl/` — Reinforcement Learning
Custom Gymnasium environment and PPO/SAC agents for autonomous portfolio allocation.
- **State space:** Returns, volatility, momentum, regime, correlations, drawdown
- **Action space:** Continuous portfolio weights (softmax-normalized)
- **Reward:** Return − λ₁·Vol − λ₂·Drawdown − λ₃·Turnover

### `src/ai/` — Generative AI
- **Sentiment Analyzer:** FinBERT (Hugging Face) for financial news sentiment, with keyword-based fallback

### `src/evaluation/` — Backtesting & Evaluation
Walk-forward backtester, performance metrics calculation, stress testing (crisis scenarios), and benchmark comparison suite.

### `src/explainability/` — Explainability & Reporting
SHAP feature attribution, TFT attention visualization, decision logging, and LLM-generated investment reports.

### `src/training/` — Model Training
Training pipelines for TFT and RL models, plus hyperparameter tuning.

### `app/` — Web Application
- **Dashboard** (Streamlit): 7 interactive tabs — Equity, Allocations, Risk, Stress Tests, Benchmarks, Model Accuracy, AI Insights
- **API** (Flask): REST endpoints for predictions, allocations, risk, and model scores

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full pipeline
python main.py

# 3. Launch the dashboard
streamlit run app/dashboard.py

# 4. Launch the API
python app/api.py
```

# For FinBERT sentiment analysis
pip install transformers torch

---

## 📊 Dashboard Tabs

| Tab | Description |
|-----|-------------|
| 📈 **Equity & Performance** | Equity curve, drawdown chart, returns distribution |
| 📊 **Allocations** | Current & historical portfolio weights |
| 🛡 **Risk Management** | Regime indicator, risk metrics, position limits |
| ⚡ **Stress Testing** | Crisis scenario simulations (crash, volatility spike, etc.) |
| 📋 **Benchmarks** | Comparison vs equal-weight, 60/40, buy & hold, etc. |
| 🎯 **Model Accuracy** | **NEW:** Detailed scorecard for each AI component |
| 🤖 **AI Insights** | LLM-generated reports, SHAP analysis, feature importance |

---

## 📉 Stress Testing Scenarios

| Scenario | Description |
|----------|-------------|
| Volatility Spike | 3x volatility increase |
| Correlation Breakdown | All correlations → 0.9 |
| Market Crash | -5% single-day shock |
| Prolonged Bear | 50 days of -0.1% daily returns |
| Liquidity Crisis | 3x transaction costs + 50% vol increase |

---

## 🧪 Validation Methodology

```
Walk-Forward Testing:
  Train: 2 years rolling window
  Test:  1 month forward
  Slide forward → Repeat

  ✓ No look-ahead bias
  ✓ No overfitting
  ✓ Real-world robustness
```

---

## 📊 Performance Metrics

| Metric | Description |
|--------|-------------|
| CAGR | Compound Annual Growth Rate |
| Volatility | Annualized standard deviation |
| Sharpe Ratio | Risk-adjusted return |
| Sortino Ratio | Downside risk-adjusted return |
| Calmar Ratio | Return / Max Drawdown |
| Max Drawdown | Worst peak-to-trough decline |
| CVaR (95%) | Expected loss in worst 5% of days |

---

## 🔬 Research Contributions

This project demonstrates:
- Forward-looking allocation using probabilistic forecasting
- Integration of Deep Learning + Reinforcement Learning
- Risk-aware reward shaping for RL agents
- AI-driven regime detection and adaptation
- Generative AI explainability in quantitative finance
- Financial news sentiment analysis with FinBERT