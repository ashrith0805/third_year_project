import pandas as pd
from .base import BaseStrategy


class MovingAverageCrossStrategy(BaseStrategy):
    """
    Simple moving average crossover strategy:
    - Buy when short MA crosses above long MA
    - Sell when short MA crosses below long MA
    """

    def __init__(self, short_window=20, long_window=100):
        self.short_window = short_window
        self.long_window = long_window

    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        short_ma = data["close"].rolling(self.short_window).mean()
        long_ma = data["close"].rolling(self.long_window).mean()
        signals = (short_ma > long_ma).astype(float)
        return signals.diff().fillna(0).cumsum().clip(-1, 1)
