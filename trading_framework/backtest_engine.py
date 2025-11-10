import pandas as pd
import numpy as np
from trading_framework.config import TRADING_CONFIG


class BacktestEngine:
    """
    Simple event-driven backtesting engine.

    Supports long-only or long/short signal-based trading with
    transaction costs and slippage. Designed to be lightweight
    and extensible for integration with both rule-based and ML strategies.

    Expected input:
        - DataFrame with 'close' prices and 'signal' column
          (signal ∈ {-1, 0, 1})
    """

    def __init__(self,
                 initial_capital: float = TRADING_CONFIG.initial_capital,
                 transaction_cost: float = TRADING_CONFIG.transaction_cost,
                 slippage: float = TRADING_CONFIG.slippage):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.slippage = slippage

    def _apply_slippage(self, price: float, signal: int) -> float:
        """
        Adjusts price to simulate slippage.
        Positive signal → buy higher; negative → sell lower.
        """
        if signal > 0:
            return price * (1 + self.slippage)
        elif signal < 0:
            return price * (1 - self.slippage)
        return price

    def run(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Runs backtest given data containing:
            'close' - closing prices
            'signal' - trading signal {-1, 0, 1}

        Returns a DataFrame with portfolio value and metrics.
        """

        df = data.copy()
        if 'signal' not in df.columns:
            raise ValueError("Input data must contain a 'signal' column")

        df['price_exec'] = [
            self._apply_slippage(p, s) for p, s in zip(df['close'], df['signal'])
        ]
        df['position'] = df['signal'].shift(1).fillna(0)

        df['strategy_return'] = df['position'] * df['returns']
        df['transaction_cost'] = np.where(
            df['signal'] != df['signal'].shift(1),
            self.transaction_cost,
            0
        )
        df['net_return'] = df['strategy_return'] - df['transaction_cost']

        df['equity'] = (1 + df['net_return']).cumprod() * self.initial_capital
        df['drawdown'] = df['equity'] / df['equity'].cummax() - 1

        return df

    @staticmethod
    def performance_summary(df: pd.DataFrame) -> dict:
        """
        Computes core performance metrics.
        """

        total_return = df['equity'].iloc[-1] / df['equity'].iloc[0] - 1
        annualized_return = (1 + total_return) ** (252 / len(df)) - 1
        volatility = df['net_return'].std() * np.sqrt(252)
        sharpe_ratio = np.nan if volatility == 0 else annualized_return / volatility
        max_drawdown = df['drawdown'].min()

        return {
            "Total Return": total_return,
            "Annualized Return": annualized_return,
            "Volatility": volatility,
            "Sharpe Ratio": sharpe_ratio,
            "Max Drawdown": max_drawdown
        }


if __name__ == "__main__":
    # Example usage for quick testing
    from trading_framework.data_loader import DataLoader

    loader = DataLoader(symbol="AAPL")
    data_splits = loader.load(split=False)
    df = data_splits["full"]

    # Generate a dummy signal (buy when return > 0)
    df["signal"] = np.where(df["returns"] > 0, 1, -1)

    engine = BacktestEngine()
    result = engine.run(df)
    stats = engine.performance_summary(result)

    print(pd.Series(stats))
