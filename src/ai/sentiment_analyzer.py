"""
Financial Sentiment Analyzer
=============================
Uses Generative AI (FinBERT / Hugging Face Transformers) to analyze
market sentiment from financial news headlines.

Sentiment scores are used as additional signals for portfolio allocation:
  - Positive sentiment → higher weight (risk-on)
  - Negative sentiment → lower weight (risk-off / defensive)

Supports:
  1. FinBERT (ProsusAI/finbert) — fine-tuned for financial text
  2. Fallback: keyword-based financial sentiment (no dependencies)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from src.utils.logger import get_logger

logger = get_logger("sentiment_analyzer")


class SentimentAnalyzer:
    """
    Financial news sentiment analyzer using Hugging Face transformers.

    Uses FinBERT for financial-domain sentiment classification,
    with a robust keyword-based fallback.
    """

    def __init__(self, model_name="ProsusAI/finbert"):
        """
        Args:
            model_name: Hugging Face model for sentiment analysis.
                        Default: ProsusAI/finbert (financial domain)
        """
        self.model_name = model_name
        self.pipeline = None
        self.sentiment_cache = {}

        self._load_model()

    def _load_model(self):
        """Attempt to load the Hugging Face sentiment pipeline."""
        try:
            from transformers import pipeline
            self.pipeline = pipeline(
                "sentiment-analysis",
                model=self.model_name,
                tokenizer=self.model_name,
                top_k=None,  # Return all scores
            )
            logger.info(f"Sentiment model loaded: {self.model_name}")
        except Exception as e:
            logger.warning(f"Could not load sentiment model: {e}")
            logger.info("Using keyword-based financial sentiment (no ML model).")
            self.pipeline = None

    # ─── News Fetching ────────────────────────────────────────────────

    def fetch_news(self, tickers):
        news_by_ticker = {}
        try:
            import yfinance as yf
            for ticker in tickers:
                try:
                    news = yf.Ticker(ticker).news
                    headlines = []
                    for item in (news[:10] if news else []):
                        title = item.get("title") or (item.get("content") or {}).get("title") or item.get("headline")
                        if title and len(title.strip()) > 5: headlines.append(title.strip())
                    news_by_ticker[ticker] = headlines or [f"{ticker} market stable"]
                    logger.info(f"  {ticker}: {len(news_by_ticker[ticker])} headlines")
                except Exception as e:
                    news_by_ticker[ticker] = [f"{ticker} update"]
        except ImportError:
            news_by_ticker = {t: [f"{t} stable"] for t in tickers}
        return news_by_ticker

    def analyze_sentiment(self, text):
        return self._analyze_with_model(text) if self.pipeline else self._analyze_with_keywords(text)

    def _analyze_with_model(self, text):
        try:
            res = self.pipeline(text[:512])[0]
            scores = {r["label"].lower(): r["score"] for r in (res if isinstance(res, list) else [res])}
            pos, neg = scores.get("positive", 0), scores.get("negative", 0)
            return {"positive": pos, "negative": neg, "neutral": scores.get("neutral", 0), "compound": pos - neg}
        except Exception: return self._analyze_with_keywords(text)

    def _analyze_with_keywords(self, text):
        text = text.lower()
        pos_words = {"surge", "soar", "rally", "boom", "breakout", "bullish", "beat", "outperform", "upgrade", "profit", "gain", "rise", "growth"}
        neg_words = {"crash", "plunge", "collapse", "crisis", "recession", "bearish", "bankrupt", "miss", "sell-off", "decline", "fall", "drop", "loss"}
        pos_count = sum(1 for w in pos_words if w in text)
        neg_count = sum(1 for w in neg_words if w in text)
        total = pos_count + neg_count
        if total == 0: return {"positive": 0.33, "negative": 0.33, "neutral": 0.34, "compound": 0.0}
        pos, neg = pos_count/(total+1), neg_count/(total+1)
        return {"positive": pos, "negative": neg, "neutral": 1/(total+1), "compound": np.clip((pos_count-neg_count)/(total+1), -1, 1)}

    # ─── Aggregation ──────────────────────────────────────────────────

    def analyze_ticker_sentiment(self, ticker, headlines):
        """
        Analyze all headlines for a ticker and return aggregated sentiment.

        Args:
            ticker: Stock ticker symbol
            headlines: List of headline strings

        Returns:
            Dict with aggregated sentiment scores
        """
        if not headlines:
            return {
                "ticker": ticker,
                "positive": 0.33, "negative": 0.33, "neutral": 0.34,
                "compound": 0.0, "n_articles": 0, "signal": "NEUTRAL",
            }

        sentiments = [self.analyze_sentiment(h) for h in headlines]

        # Average scores across all headlines
        avg_positive = np.mean([s["positive"] for s in sentiments])
        avg_negative = np.mean([s["negative"] for s in sentiments])
        avg_neutral = np.mean([s["neutral"] for s in sentiments])
        avg_compound = np.mean([s["compound"] for s in sentiments])

        # Determine signal
        if avg_compound > 0.15:
            signal = "BULLISH"
        elif avg_compound > 0.05:
            signal = "SLIGHTLY BULLISH"
        elif avg_compound < -0.15:
            signal = "BEARISH"
        elif avg_compound < -0.05:
            signal = "SLIGHTLY BEARISH"
        else:
            signal = "NEUTRAL"

        result = {
            "ticker": ticker,
            "positive": float(avg_positive),
            "negative": float(avg_negative),
            "neutral": float(avg_neutral),
            "compound": float(avg_compound),
            "n_articles": len(headlines),
            "signal": signal,
        }

        self.sentiment_cache[ticker] = result
        return result

    def analyze_portfolio_sentiment(self, tickers):
        """
        Full pipeline: fetch news + analyze sentiment for all tickers.

        Args:
            tickers: List of ticker symbols

        Returns:
            pd.DataFrame with sentiment data per ticker,
            and an overall market sentiment score
        """
        logger.info("Analyzing portfolio sentiment...")

        # Fetch news
        news = self.fetch_news(tickers)

        # Analyze each ticker
        results = []
        for ticker in tickers:
            headlines = news.get(ticker, [])
            result = self.analyze_ticker_sentiment(ticker, headlines)
            results.append(result)
            logger.info(f"  {ticker}: compound={result['compound']:.3f} "
                        f"({result['signal']}) [{result['n_articles']} articles]")

        df = pd.DataFrame(results)

        # Overall market sentiment
        overall_compound = df["compound"].mean()
        if overall_compound > 0.1:
            market_signal = "RISK-ON"
        elif overall_compound < -0.1:
            market_signal = "RISK-OFF"
        else:
            market_signal = "NEUTRAL"

        logger.info(f"  Overall sentiment: {overall_compound:.3f} ({market_signal})")

        return df, overall_compound, market_signal

    def get_sentiment_weights_adjustment(self, tickers, base_weights):
        """
        Adjust portfolio weights based on sentiment analysis.

        Positive sentiment → increase weight (up to +20%)
        Negative sentiment → decrease weight (up to -20%)
        The adjustments are normalized to maintain sum=1.

        Args:
            tickers: List of ticker symbols
            base_weights: Current portfolio weights (numpy array)

        Returns:
            adjusted_weights: Sentiment-adjusted weights
            sentiment_df: DataFrame with sentiment data
        """
        sentiment_df, overall_compound, market_signal = \
            self.analyze_portfolio_sentiment(tickers)

        adjusted = base_weights.copy()

        for i, ticker in enumerate(tickers):
            if i >= len(adjusted):
                break

            # Get compound sentiment for this ticker
            ticker_data = sentiment_df[sentiment_df["ticker"] == ticker]
            if ticker_data.empty:
                continue

            compound = ticker_data["compound"].values[0]

            # Sentiment adjustment: max +/-20% of current weight
            max_adjustment = 0.20
            adjustment = compound * max_adjustment

            adjusted[i] *= (1 + adjustment)

        # Re-normalize
        adjusted = np.maximum(adjusted, 0)
        if adjusted.sum() > 0:
            adjusted = adjusted / adjusted.sum()
        else:
            adjusted = base_weights.copy()

        logger.info(f"  Weight adjustment: {dict(zip(tickers, adjusted.round(4)))}")

        return adjusted, sentiment_df

    def generate_sentiment_report(self, tickers):
        """
        Generate a formatted sentiment analysis report.

        Args:
            tickers: List of ticker symbols

        Returns:
            Formatted string report
        """
        sentiment_df, overall, market_signal = \
            self.analyze_portfolio_sentiment(tickers)

        separator = "=" * 60
        lines = [
            separator,
            "    SENTIMENT ANALYSIS REPORT",
            "    Powered by Generative AI",
            separator,
            "",
        ]

        # Per-ticker sentiment
        for _, row in sentiment_df.iterrows():
            compound = row["compound"]
            bar_len = int(abs(compound) * 20)
            if compound >= 0:
                bar = "[+] " + "|" * bar_len + " " * (20 - bar_len)
            else:
                bar = "[-] " + " " * (20 - bar_len) + "|" * bar_len

            lines.append(f"  {row['ticker']:6s}  {bar}  {compound:+.3f}  {row['signal']}")
            lines.append(f"          Pos: {row['positive']:.1%}  "
                         f"Neg: {row['negative']:.1%}  "
                         f"Neutral: {row['neutral']:.1%}  "
                         f"({row['n_articles']} articles)")
            lines.append("")

        # Overall
        lines.append("-" * 60)
        lines.append(f"  OVERALL MARKET SENTIMENT: {overall:+.3f} ({market_signal})")
        lines.append("")

        # Interpretation
        if market_signal == "RISK-ON":
            lines.append("  Interpretation: Positive news flow supports risk-taking.")
            lines.append("  Action: Consider increasing equity exposure.")
        elif market_signal == "RISK-OFF":
            lines.append("  Interpretation: Negative news flow suggests caution.")
            lines.append("  Action: Consider increasing defensive/safe-haven allocation.")
        else:
            lines.append("  Interpretation: Mixed sentiment. No strong directional bias.")
            lines.append("  Action: Maintain balanced positioning.")

        lines.append("")
        lines.append(f"  Model: {self.model_name if self.pipeline else 'Keyword-based (fallback)'}")
        lines.append(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(separator)

        return "\n".join(lines)
