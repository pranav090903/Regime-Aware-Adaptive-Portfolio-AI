import yfinance as yf
import pandas as pd

def download_data(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end)

    # Handle newer yfinance versions that removed "Adj Close"
    if isinstance(raw.columns, pd.MultiIndex):
        # Multi-ticker download returns MultiIndex columns
        if "Adj Close" in raw.columns.get_level_values(0):
            data = raw["Adj Close"]
        elif "Close" in raw.columns.get_level_values(0):
            data = raw["Close"]
        else:
            raise KeyError("Neither 'Adj Close' nor 'Close' found in downloaded data")
    else:
        # Single ticker download
        if "Adj Close" in raw.columns:
            data = raw["Adj Close"]
        elif "Close" in raw.columns:
            data = raw["Close"]
        else:
            raise KeyError("Neither 'Adj Close' nor 'Close' found in downloaded data")

    data = data.dropna()
    return data
