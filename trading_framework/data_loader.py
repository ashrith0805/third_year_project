import os
import pandas as pd
import yfinance as yf
from pathlib import Path
from datetime import datetime
from trading_framework.config import DATA_CONFIG, RAW_DATA_DIR, PROCESSED_DATA_DIR


class DataLoader:
    """
    Handles downloading, caching, and preprocessing of financial time series data.
    Supports Yahoo Finance by default, but can be extended to other sources.

    Attributes
    ----------
    symbol : str
        Asset ticker symbol (e.g. 'SPY', 'AAPL', 'BTC-USD').
    start : str
        Start date for the historical period.
    end : str
        End date for the historical period.
    interval : str
        Data frequency (e.g. '1d', '1h').
    """

    def __init__(self,
                 symbol: str = DATA_CONFIG.symbol,
                 start: str = DATA_CONFIG.start,
                 end: str = DATA_CONFIG.end,
                 interval: str = DATA_CONFIG.interval):
        self.symbol = symbol
        self.start = start
        self.end = end
        self.interval = interval
        self.raw_path = RAW_DATA_DIR / f"{self.symbol}_{self.interval}.csv"
        self.processed_path = PROCESSED_DATA_DIR / f"{self.symbol}_{self.interval}_clean.csv"

    def download(self, force: bool = False) -> pd.DataFrame:
        """
        Downloads OHLCV data from Yahoo Finance unless cached locally.
        """

        if self.raw_path.exists() and not force:
            df = pd.read_csv(self.raw_path, index_col=0, parse_dates=True)
            if not df.empty:
                return df

        df = yf.download(
            self.symbol,
            start=self.start,
            end=self.end,
            interval=self.interval,
            progress=False,
            auto_adjust=True
        )

        if df.empty:
            raise ValueError(f"Failed to download data for {self.symbol}")

        df.to_csv(self.raw_path)
        return df

    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans and enriches data for model and backtesting use.
        Adds log returns and rolling volatility as base features.
        """

        df = df.copy()
        df.columns = [c.lower() for c in df.columns]
        df = df.dropna(subset=["close"])

        df["returns"] = df["close"].pct_change().fillna(0)
        df["log_return"] = (1 + df["returns"]).apply(lambda x: 0 if x <= 0 else pd.np.log(x))
        df["volatility"] = df["returns"].rolling(window=20).std().fillna(0)

        df = df.dropna()
        df.to_csv(self.processed_path)
        return df

    def load(self, split: bool = True) -> dict:
        """
        Loads processed data and returns splits for train/validation/test.
        """

        if self.processed_path.exists():
            df = pd.read_csv(self.processed_path, index_col=0, parse_dates=True)
        else:
            df = self.download()
            df = self.preprocess(df)

        if not split:
            return {"full": df}

        train = df.loc[:'2018-12-31']
        valid = df.loc['2019-01-01':'2021-12-31']
        test = df.loc['2022-01-01':]
        return {"train": train, "valid": valid, "test": test}


if __name__ == "__main__":
    loader = DataLoader()
    splits = loader.load()
    for name, df in splits.items():
        print(f"{name}: {df.shape} rows from {df.index.min().date()} to {df.index.max().date()}")
