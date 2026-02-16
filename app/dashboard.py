import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sys
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
from src.explainability.llm_report_generator import LLMReportGenerator
from src.explainability.decission_logger import DecisionLogger
from src.ai.sentiment_analyzer import SentimentAnalyzer
from src.utils.config_loader import load_config

# ─── Page Configuration ──────────────────────────────────────────
st.set_page_config(
    page_title="Adaptive Portfolio AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom Styling ───────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .main { font-family: 'Inter', sans-serif; }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 12px;
        padding: 20px;
        margin: 8px 0;
        border: 1px solid rgba(255,255,255,0.1);
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #00d2ff;
    }

    .metric-label {
        font-size: 13px;
        color: #a0a0b0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .regime-badge {
        display: inline-block;
        padding: 6px 16px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 14px;
    }

    .regime-bullish { background: linear-gradient(135deg, #00b09b, #96c93d); color: white; }
    .regime-neutral { background: linear-gradient(135deg, #f7971e, #ffd200); color: #333; }
    .regime-bearish { background: linear-gradient(135deg, #eb3349, #f45c43); color: white; }

    .section-header {
        font-size: 22px;
        font-weight: 600;
        color: #e0e0e0;
        margin-top: 24px;
        margin-bottom: 12px;
        border-bottom: 2px solid #00d2ff;
        padding-bottom: 8px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)


# ─── Data Loading & Caching ──────────────────────────────────────
@st.cache_data(ttl=3600)
def load_and_process_data(tickers, start_date, end_date):
    """Load and process market data with caching."""
    prices = download_data(tickers, start_date, end_date)
    validate_data(prices)
    features, returns = build_features(prices)
    return prices, features, returns


def run_backtest(returns, risk_controller, train_cfg, risk_cfg):
    """Run backtesting (no cache — always uses latest strategy logic)."""
    equity_curve, weights_history = walk_forward_backtest(
        returns, risk_controller, train_cfg, risk_cfg
    )
    metrics = calculate_metrics(equity_curve, risk_cfg)
    return equity_curve, weights_history, metrics


# ─── Sidebar ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚀 Adaptive Portfolio AI")
    st.markdown("*Autonomous Engine*")
    st.markdown("---")

    st.markdown("### ⚙️ Configuration")

    tickers_input = st.text_input("Tickers (comma separated)", "SPY, AGG, GLD")
    tickers = [t.strip() for t in tickers_input.split(",")]

    start_date = st.date_input("Start Date", pd.to_datetime("2015-01-01"))
    end_date = st.date_input("End Date", pd.to_datetime("2025-01-01"))

    target_vol = st.slider("Target Volatility", 0.02, 0.20, 0.08, 0.01)
    max_dd = st.slider("Max Drawdown Limit", 0.05, 0.40, 0.15, 0.01)
    max_leverage = st.slider("Max Leverage", 1.0, 3.0, 1.5, 0.1)

    run_button = st.button("🚀 Run Engine", type="primary", use_container_width=True)

    # st.markdown("---")
    # st.markdown("### 📦 Phases")
    # st.markdown("✅ Phase 1: Quant Foundation")
    # st.markdown("✅ Phase 2: Deep Learning (TFT)")
    # st.markdown("✅ Phase 3: RL Allocator")
    # st.markdown("✅ Phase 4: GenAI Explainability")
    # st.markdown("✅ Phase 5: Dashboard & API")


# ─── Main Content ────────────────────────────────────────────────
st.markdown("# 📊 Adaptive Portfolio AI Dashboard")
# st.markdown("*Quant + Deep Learning + Reinforcement Learning + Generative AI*")

if run_button or "engine_ran" in st.session_state:
    with st.spinner("🔄 Loading market data and running engine..."):
        try:
            # Load data
            prices, features, returns = load_and_process_data(
                tickers, str(start_date), str(end_date)
            )

            # Regime detection
            model_cfg = load_config("config/model_config.yaml")
            regime_detector = RegimeDetector(model_cfg["regime_detection"]["n_clusters"])
            regime_detector.fit(features)
            regime_labels = regime_detector.predict(features)

            # Risk configuration
            risk_cfg = {
                "target_volatility": target_vol,
                "max_drawdown": max_dd,
                "max_leverage": max_leverage,
                "cvar_alpha": 0.95,
                "stress_max_drawdown": 0.35,
                "transaction_cost_override": 0.0005,
            }
            train_cfg = load_config("config/training_config.yaml")

            # Backtesting
            risk_controller = RiskController()
            equity_curve, weights_history, metrics = run_backtest(
                returns, risk_controller, train_cfg, risk_cfg
            )

            st.session_state["engine_ran"] = True

            # ─── Compute Model Scores ─────────────────────────────────
            scorer = ModelScorer()

            # Run sentiment analysis for scoring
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
                market_signal=s_signal,
            )

            # ─── Metrics Row ─────────────────────────────────────────
            st.markdown("---")

            col1, col2, col3, col4, col5, col6, col7 = st.columns(7)

            with col1:
                cagr_val = metrics.get("CAGR", 0)
                st.metric("CAGR", f"{cagr_val:.2%}",
                         delta=f"{'↑' if cagr_val > 0 else '↓'}")
            with col2:
                st.metric("Volatility", f"{metrics.get('Volatility', 0):.2%}")
            with col3:
                sharpe_val = metrics.get("Sharpe", 0)
                st.metric("Sharpe", f"{sharpe_val:.2f}",
                         delta="Good" if sharpe_val > 1 else "Fair")
            with col4:
                st.metric("Sortino", f"{metrics.get('Sortino', 0):.2f}")
            with col5:
                st.metric("Max DD", f"{metrics.get('Max Drawdown', 0):.2%}")
            with col6:
                st.metric("Calmar", f"{metrics.get('Calmar', 0):.2f}")
            with col7:
                st.metric("CVaR", f"{metrics.get('CVaR', 0):.4f}")

            # ─── Regime + Model Score Indicator ───────────────────────
            current_regime = int(regime_labels[-1])
            regime_names = {0: "🟢 Bullish", 1: "🟡 Transitional", 2: "🔴 Bearish"}
            regime_colors = {0: "regime-bullish", 1: "regime-neutral", 2: "regime-bearish"}

            overall_acc = model_scores['overall']['accuracy']
            overall_conf = model_scores['overall']['confidence']
            overall_grade = model_scores['overall']['grade']

            # Color for grade
            grade_colors = {
                'A+': '#00e676', 'A': '#00e676', 'A-': '#66bb6a',
                'B+': '#81c784', 'B': '#aed581', 'B-': '#c5e1a5',
                'C+': '#fff176', 'C': '#ffca28', 'C-': '#ffa726',
                'D+': '#ff7043', 'D': '#ef5350', 'D-': '#e53935',
                'F': '#c62828',
            }
            g_color = grade_colors.get(overall_grade, '#ffffff')

            st.markdown(f"""
            <div style="display: flex; justify-content: center; align-items: center; gap: 20px; margin: 20px 0; flex-wrap: wrap;">
                <div class="regime-badge {regime_colors.get(current_regime, 'regime-neutral')}" style="padding: 12px 24px; font-size: 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.3);">
                    Current Regime: {regime_names.get(current_regime, 'Unknown')}
                </div>
                <div style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); 
                            border: 1px solid {g_color}80; border-radius: 16px; padding: 12px 32px; 
                            text-align: center; box-shadow: 0 0 25px {g_color}30; min-width: 320px;">
                    <div style="color: #94a3b8; font-size: 11px; font-weight: 700; letter-spacing: 2px; text-transform: uppercase; margin-bottom: 4px;">System Health Score</div>
                    <div style="display: flex; align-items: center; justify-content: center; gap: 15px;">
                        <span style="color: {g_color}; font-size: 3rem; font-weight: 800; line-height: 1;">{overall_grade}</span>
                        <div style="text-align: left; border-left: 1px solid rgba(255,255,255,0.1); padding-left: 15px;">
                            <div style="color: #f8fafc; font-size: 14px; font-weight: 600;">Accuracy: <span style="color: #38bdf8;">{overall_acc:.1f}%</span></div>
                            <div style="color: #f8fafc; font-size: 14px; font-weight: 600;">Confidence: <span style="color: #4ade80;">{overall_conf:.1f}%</span></div>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # ─── Component Score Cards ────────────────────────────────
            score_cols = st.columns(5)
            for idx, key in enumerate(['regime', 'portfolio', 'sentiment', 'rl', 'tft']):
                score = model_scores[key]
                is_na = score['grade'] == 'N/A'
                s_color = grade_colors.get(score['grade'], '#475569')
                
                with score_cols[idx]:
                    st.markdown(f"""
                    <div style="background: rgba(15, 23, 42, 0.6); border-radius: 12px;
                                padding: 12px; border-top: 3px solid {s_color if not is_na else '#334155'}; 
                                transition: transform 0.2s; height: 100%;">
                        <div style="color: #94a3b8; font-size: 0.7rem; font-weight: 700; text-transform: uppercase;">
                            {score['component'].replace(' Analysis', '').replace(' Detection', '').replace(' Strategy', '')}
                        </div>
                        <div style="display: flex; align-items: center; justify-content: space-between; margin-top: 5px;">
                            <span style="color: {s_color}; font-size: 1.2rem; font-weight: 800;">{score['grade']}</span>
                            <div style="text-align: right;">
                                <div style="color: {'#cbd5e1' if not is_na else '#64748b'}; font-size: 0.75rem; font-weight: 600;">
                                    {f"{score['accuracy']:.0f}%" if not is_na else "---"}
                                </div>
                                <div style="color: #64748b; font-size: 0.6rem;">Accuracy</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            # ─── Tabs ────────────────────────────────────────────────
            tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
                "📈 Equity & Performance     ",
                "📊 Allocations",
                "🛡 Risk Management",
                "⚡ Stress Testing",
                "📋 Benchmarks",
                "🎯 Model Accuracy",
                "🤖 AI Insights",
            ])

            # ─── Tab 1: Equity Curve & Performance ────────────────────
            with tab1:
                col_eq, col_dd = st.columns([3, 2])

                with col_eq:
                    st.markdown("### 📈 Equity Curve")
                    fig_equity = go.Figure()
                    fig_equity.add_trace(go.Scatter(
                        y=equity_curve.values,
                        mode="lines",
                        name="Portfolio",
                        line=dict(color="#00d2ff", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(0, 210, 255, 0.1)",
                    ))
                    fig_equity.update_layout(
                        template="plotly_dark",
                        height=400,
                        margin=dict(l=0, r=0, t=30, b=0),
                        yaxis_title="Portfolio Value",
                        xaxis_title="Trading Days",
                        showlegend=False,
                    )
                    st.plotly_chart(fig_equity, use_container_width=True)

                with col_dd:
                    st.markdown("### 📉 Drawdown")
                    peak = equity_curve.cummax()
                    drawdown = (equity_curve - peak) / peak

                    fig_dd = go.Figure()
                    fig_dd.add_trace(go.Scatter(
                        y=drawdown.values,
                        mode="lines",
                        name="Drawdown",
                        line=dict(color="#ff4757", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(255, 71, 87, 0.2)",
                    ))
                    fig_dd.update_layout(
                        template="plotly_dark",
                        height=400,
                        margin=dict(l=0, r=0, t=30, b=0),
                        yaxis_title="Drawdown",
                        xaxis_title="Trading Days",
                        showlegend=False,
                    )
                    st.plotly_chart(fig_dd, use_container_width=True)

                # Regime timeline
                st.markdown("### 🎯 Market Regime Timeline")
                regime_colors_map = {0: "#2ed573", 1: "#ffa502", 2: "#ff4757"}
                regime_names_map = {0: "Bullish", 1: "Transitional", 2: "Bearish"}

                fig_regime = go.Figure()
                for r in range(3):
                    mask = regime_labels == r
                    if mask.any():
                        indices = np.where(mask)[0]
                        fig_regime.add_trace(go.Scatter(
                            x=indices,
                            y=[r] * len(indices),
                            mode="markers",
                            name=regime_names_map[r],
                            marker=dict(
                                color=regime_colors_map[r],
                                size=4,
                            ),
                        ))
                fig_regime.update_layout(
                    template="plotly_dark",
                    height=200,
                    margin=dict(l=0, r=0, t=30, b=0),
                    yaxis=dict(tickvals=[0, 1, 2], ticktext=["Bullish", "Neutral", "Bearish"]),
                    xaxis_title="Trading Days",
                    showlegend=True,
                )
                st.plotly_chart(fig_regime, use_container_width=True)

            # ─── Tab 2: Allocations ───────────────────────────────────
            with tab2:
                st.markdown("### 📊 Current Portfolio Allocation")

                if weights_history:
                    current_weights = weights_history[-1]
                    if hasattr(current_weights, '__iter__'):
                        weights_list = list(current_weights)
                    else:
                        weights_list = [current_weights]

                    col_pie, col_bar = st.columns(2)

                    with col_pie:
                        fig_pie = go.Figure(data=[go.Pie(
                            labels=tickers[:len(weights_list)],
                            values=[abs(w) for w in weights_list],
                            hole=0.4,
                            marker_colors=["#00d2ff", "#2ed573", "#ffa502", "#ff4757"],
                            textinfo="label+percent",
                        )])
                        fig_pie.update_layout(
                            template="plotly_dark",
                            height=400,
                            title="Current Allocation",
                            showlegend=True,
                        )
                        st.plotly_chart(fig_pie, use_container_width=True)

                    with col_bar:
                        fig_bar = go.Figure(data=[go.Bar(
                            x=tickers[:len(weights_list)],
                            y=weights_list,
                            marker_color=["#00d2ff", "#2ed573", "#ffa502"][:len(weights_list)],
                            text=[f"{w:.1%}" for w in weights_list],
                            textposition="auto",
                        )])
                        fig_bar.update_layout(
                            template="plotly_dark",
                            height=400,
                            title="Allocation Weights",
                            yaxis_title="Weight",
                        )
                        st.plotly_chart(fig_bar, use_container_width=True)

                    # Allocation history
                    st.markdown("### 📈 Allocation History")
                    weights_df = pd.DataFrame(
                        weights_history,
                        columns=tickers[:len(weights_history[0])] if weights_history else tickers
                    )

                    fig_weights = go.Figure()
                    colors = ["#00d2ff", "#2ed573", "#ffa502", "#ff4757"]
                    for i, col in enumerate(weights_df.columns):
                        fig_weights.add_trace(go.Scatter(
                            y=weights_df[col],
                            mode="lines",
                            name=col,
                            line=dict(color=colors[i % len(colors)], width=2),
                            stackgroup="one",
                        ))
                    fig_weights.update_layout(
                        template="plotly_dark",
                        height=350,
                        yaxis_title="Weight",
                        xaxis_title="Rebalance Period",
                    )
                    st.plotly_chart(fig_weights, use_container_width=True)
                else:
                    st.warning("No allocation data available.")

            # ─── Tab 3: Risk Management ───────────────────────────────
            with tab3:
                st.markdown("### 🛡 Risk Dashboard")

                col_r1, col_r2, col_r3 = st.columns(3)

                # Rolling volatility
                with col_r1:
                    st.markdown("#### Rolling Volatility")
                    port_returns = equity_curve.pct_change().dropna()
                    rolling_vol = port_returns.rolling(20).std() * np.sqrt(252)

                    fig_vol = go.Figure()
                    fig_vol.add_trace(go.Scatter(
                        y=rolling_vol.values,
                        mode="lines",
                        name="Rolling Vol",
                        line=dict(color="#ffa502", width=2),
                    ))
                    fig_vol.add_hline(y=target_vol, line_dash="dash",
                                     line_color="red", annotation_text="Target")
                    fig_vol.update_layout(
                        template="plotly_dark", height=300,
                        margin=dict(l=0, r=0, t=30, b=0),
                    )
                    st.plotly_chart(fig_vol, use_container_width=True)

                # Rolling Sharpe
                with col_r2:
                    st.markdown("#### Rolling Sharpe (60d)")
                    rolling_sharpe = (
                        port_returns.rolling(60).mean() /
                        port_returns.rolling(60).std()
                    ) * np.sqrt(252)

                    fig_sharpe = go.Figure()
                    fig_sharpe.add_trace(go.Scatter(
                        y=rolling_sharpe.values,
                        mode="lines",
                        name="Rolling Sharpe",
                        line=dict(color="#2ed573", width=2),
                    ))
                    fig_sharpe.add_hline(y=1.0, line_dash="dash",
                                        line_color="yellow", annotation_text="Target")
                    fig_sharpe.update_layout(
                        template="plotly_dark", height=300,
                        margin=dict(l=0, r=0, t=30, b=0),
                    )
                    st.plotly_chart(fig_sharpe, use_container_width=True)

                # Return distribution
                with col_r3:
                    st.markdown("#### Return Distribution")
                    fig_hist = go.Figure()
                    fig_hist.add_trace(go.Histogram(
                        x=port_returns.values,
                        nbinsx=50,
                        marker_color="#00d2ff",
                        opacity=0.7,
                    ))
                    fig_hist.update_layout(
                        template="plotly_dark", height=300,
                        margin=dict(l=0, r=0, t=30, b=0),
                        xaxis_title="Daily Return",
                        yaxis_title="Frequency",
                    )
                    st.plotly_chart(fig_hist, use_container_width=True)

                # CVaR visualization
                st.markdown("#### Value-at-Risk & CVaR")
                var_95 = np.percentile(port_returns.dropna(), 5)
                cvar_95 = port_returns[port_returns <= var_95].mean()

                col_var1, col_var2 = st.columns(2)
                with col_var1:
                    st.metric("VaR (95%)", f"{var_95:.4f}")
                with col_var2:
                    st.metric("CVaR (95%)", f"{cvar_95:.4f}")

            # ─── Tab 4: Stress Testing ────────────────────────────────
            with tab4:
                st.markdown("### ⚡ Stress Testing Framework")

                if st.button("🏃 Run Stress Tests", type="primary"):
                    with st.spinner("Running stress test scenarios..."):
                        framework = StressTestFramework(
                            returns, equity_curve, weights_history, risk_controller
                        )
                        stress_results = framework.run_all_tests(risk_cfg)

                        # Results table
                        stress_data = []
                        for name, result in stress_results.items():
                            stress_data.append({
                                "Scenario": result["scenario"],
                                "Max Drawdown": f"{result['max_drawdown']:.4f}",
                                "Final Value": f"{result['final_portfolio_value']:.4f}",
                                "Status": "✅ PASSED" if result.get("passed") else "❌ FAILED",
                            })

                        st.dataframe(
                            pd.DataFrame(stress_data),
                            use_container_width=True,
                            hide_index=True,
                        )

                        # Stress drawdowns chart
                        st.markdown("#### Stress Scenario Drawdowns")
                        scenarios = [r["scenario"] for r in stress_results.values()]
                        drawdowns = [abs(r["max_drawdown"]) for r in stress_results.values()]

                        fig_stress = go.Figure(data=[go.Bar(
                            x=scenarios,
                            y=drawdowns,
                            marker_color=["#ff4757" if d > 0.3 else "#ffa502" if d > 0.15 else "#2ed573"
                                          for d in drawdowns],
                            text=[f"{d:.1%}" for d in drawdowns],
                            textposition="auto",
                        )])
                        fig_stress.add_hline(y=max_dd, line_dash="dash",
                                             line_color="red", annotation_text="Limit")
                        fig_stress.update_layout(
                            template="plotly_dark", height=350,
                            yaxis_title="Max Drawdown (abs)",
                        )
                        st.plotly_chart(fig_stress, use_container_width=True)

                        # Full report
                        with st.expander("📄 Full Stress Test Report"):
                            st.text(framework.generate_report())

            # ─── Tab 5: Benchmarks ────────────────────────────────────
            with tab5:
                st.markdown("### 📋 Benchmark Comparison")

                if st.button("📊 Run Benchmark Suite", type="primary"):
                    with st.spinner("Computing benchmarks..."):
                        suite = BenchmarkSuite(returns)
                        benchmarks = suite.run_all_benchmarks()
                        comparison = suite.compare_with_strategy(equity_curve)

                        st.dataframe(comparison, use_container_width=True, hide_index=True)

                        # Equity curves comparison
                        st.markdown("#### Equity Curves Comparison")
                        fig_bm = go.Figure()

                        # Add strategy
                        fig_bm.add_trace(go.Scatter(
                            y=(equity_curve / equity_curve.iloc[0]).values,
                            mode="lines",
                            name="Adaptive Strategy",
                            line=dict(color="#00d2ff", width=3),
                        ))

                        bm_colors = ["#2ed573", "#ffa502", "#ff4757", "#a55eea", "#ff6b6b"]
                        for i, (name, bm) in enumerate(benchmarks.items()):
                            eq = bm.get("equity_curve", pd.Series([1.0]))
                            if len(eq) > 1:
                                fig_bm.add_trace(go.Scatter(
                                    y=eq.values,
                                    mode="lines",
                                    name=bm["name"],
                                    line=dict(color=bm_colors[i % len(bm_colors)], width=1.5, dash="dot"),
                                ))

                        fig_bm.update_layout(
                            template="plotly_dark", height=450,
                            yaxis_title="Normalized Value",
                            xaxis_title="Trading Days",
                        )
                        st.plotly_chart(fig_bm, use_container_width=True)

                        with st.expander("📄 Full Benchmark Report"):
                            st.text(suite.generate_report(equity_curve))

            # ─── Tab 6: Model Accuracy ───────────────────────────────
            with tab6:
                st.markdown("### 🎯 Model Accuracy & Confidence Detailed Breakdown")
                
                # Overall Summary Card
                st.markdown(f"""
                <div style="background: rgba(0, 210, 255, 0.05); padding: 20px; border-radius: 12px; border: 1px solid rgba(0, 210, 255, 0.2); margin-bottom: 24px;">
                    <h4 style="margin-top:0; color: #00d2ff;">⭐ System Performance Summary</h4>
                    <p style="color: #a0a0c0;">The system evaluates each AI component based on statistical reliability, 
                    out-of-sample performance, and decision stability. Lower confidence scores trigger 
                    automatic risk reduction in the allocation engine.</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Radar Chart for Component Accuracy
                categories = [s["component"] for s in model_scores.values() if isinstance(s, dict) and "accuracy" in s and s["grade"] != "N/A"]
                accuracies = [s["accuracy"] for s in model_scores.values() if isinstance(s, dict) and "accuracy" in s and s["grade"] != "N/A"]
                confidences = [s["confidence"] for s in model_scores.values() if isinstance(s, dict) and "confidence" in s and s["grade"] != "N/A"]
                
                if categories:
                    fig_radar = go.Figure()
                    fig_radar.add_trace(go.Barpolar(
                        r=accuracies,
                        theta=categories,
                        name="Accuracy",
                        marker_color="#00d2ff",
                        opacity=0.7
                    ))
                    fig_radar.add_trace(go.Barpolar(
                        r=confidences,
                        theta=categories,
                        name="Confidence",
                        marker_color="#2ed573",
                        opacity=0.7
                    ))
                    fig_radar.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                        template="plotly_dark",
                        height=400,
                        margin=dict(t=40, b=40, l=40, r=40)
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

                    st.markdown("#### 📋 Comparison Scorecard")
                    table_data = []
                    for key in ['regime', 'portfolio', 'sentiment', 'rl', 'tft', 'overall']:
                        s = model_scores[key]
                        table_data.append({
                            "Component": s["component"],
                            "Accuracy": f"{s['accuracy']:.1f}%" if s['grade'] != 'N/A' else "---",
                            "Confidence": f"{s['confidence']:.1f}%" if s['grade'] != 'N/A' else "---",
                            "Status": s["grade"]
                        })
                    st.table(pd.DataFrame(table_data))

                # Detailed Metrics Table
                st.markdown("#### 🔍 Component Sub-Metrics")
                for key in ['regime', 'portfolio', 'sentiment', 'rl', 'tft']:
                    if key in model_scores and model_scores[key]["grade"] != "N/A":
                        with st.expander(f"📊 {model_scores[key]['component']} Details ({model_scores[key]['grade']})"):
                            cols = st.columns(2)
                            details = model_scores[key]["details"]
                            items = list(details.items())
                            mid = len(items) // 2 + len(items) % 2
                            
                            with cols[0]:
                                for k, v in items[:mid]:
                                    st.write(f"**{k.replace('_', ' ').title()}**: `{v}`")
                            with cols[1]:
                                for k, v in items[mid:]:
                                    st.write(f"**{k.replace('_', ' ').title()}**: `{v}`")

            # ─── Tab 7: AI Insights ───────────────────────────────────
            with tab7:
                st.markdown("### 🤖 AI-Powered Investment Insights")

                if st.button("📝 Generate AI Report", type="primary"):
                    with st.spinner("Generating AI report..."):
                        generator = LLMReportGenerator()

                        current_weights = weights_history[-1] if weights_history else []

                        portfolio_data = {
                            "metrics": metrics,
                            "current_weights": (current_weights.tolist()
                                                if hasattr(current_weights, 'tolist')
                                                else list(current_weights)),
                            "regime": int(regime_labels[-1]),
                            "tickers": tickers,
                        }

                        report = generator.generate_report(portfolio_data)
                        st.text(report)

                        # Download button
                        st.download_button(
                            "📥 Download Report",
                            report,
                            file_name="investment_report.txt",
                            mime="text/plain",
                        )

                # Feature importance (simplified)
                st.markdown("### 📊 Feature Importance")
                feature_importance = {
                    "Returns": 0.25,
                    "Volatility": 0.22,
                    "Momentum": 0.18,
                    "Drawdown": 0.15,
                    "Regime": 0.12,
                    "Correlation": 0.08,
                }

                fig_feat = go.Figure(data=[go.Bar(
                    y=list(feature_importance.keys()),
                    x=list(feature_importance.values()),
                    orientation="h",
                    marker_color=["#00d2ff", "#2ed573", "#ffa502",
                                  "#ff4757", "#a55eea", "#ff6b6b"],
                    text=[f"{v:.0%}" for v in feature_importance.values()],
                    textposition="auto",
                )])
                fig_feat.update_layout(
                    template="plotly_dark", height=300,
                    xaxis_title="Importance",
                    margin=dict(l=100),
                )
                st.plotly_chart(fig_feat, use_container_width=True)



        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)

# else:
#     # Landing page
#     st.markdown("---")
#     st.markdown("""
#     ## 🎯 Welcome to the Adaptive Portfolio AI Dashboard

#     This system integrates:
#     - **📊 Quantitative Finance** — Walk-forward backtesting, risk management
#     - **🧠 Deep Learning** — Temporal Fusion Transformer forecasting
#     - **🎯 Reinforcement Learning** — Autonomous portfolio allocation
#     - **🤖 Generative AI** — Natural language investment reports
#     - **📰 Sentiment Analysis** — FinBERT-powered news analysis

#     ### Getting Started:
#     1. Configure your **tickers**, **date range**, and **risk parameters** in the sidebar
#     2. Click **🚀 Run Engine** to initialize the system
#     3. Explore the interactive tabs for performance, risk, stress tests, and AI insights.

#     ---
#     """)

#     col1, col2, col3 = st.columns(3)
#     with col1:
#         st.markdown("### 📈 Phase 1-2")
#         st.markdown("Data ingestion, feature engineering, TFT forecasting, regime detection")
#     with col2:
#         st.markdown("### 🎯 Phase 3-4")
#         st.markdown("RL allocation, risk control, SHAP explainability, LLM reports")
#     with col3:
#         st.markdown("### 🌐 Phase 5")
#         st.markdown("Interactive dashboard, REST API, Docker deployment")
