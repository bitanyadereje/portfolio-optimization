import yfinance as yf
import pandas as pd

def fetch_data(tickers, start, end):
    """
    Download adjusted close prices for multiple tickers.
    Handles empty data and missing values.
    """
    adj_close = pd.DataFrame()
    for t in tickers:
        print(f"  Fetching {t}...")
        df = yf.Ticker(t).history(start=start, end=end)
        if df.empty:
            raise ValueError(f"No data returned for {t}. Check ticker or date range.")
        adj_close[t] = df['Close']
    
    adj_close = adj_close.ffill()
    
    if adj_close.isnull().sum().sum() > 0:
        raise ValueError("Missing values remain after forward fill.")
    
    returns = adj_close.pct_change().dropna()
    return adj_close, returns