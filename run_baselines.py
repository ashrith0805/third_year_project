from trading_framework.data_loader import DataLoader
from trading_framework.strategies.moving_average import MovingAverageCrossStrategy
from trading_framework.backtest_engine import BacktestEngine
from trading_framework.metrics import sharpe_ratio, sortino_ratio, max_drawdown

import pandas as pd

if __name__ == "__main__":
    loader = DataLoader()
    data_splits = loader.load()
    data = data_splits["test"]

    strat = MovingAverageCrossStrategy(short_window=20, long_window=100)
    signals = strat.generate_signals(data)

    engine = BacktestEngine()
    results = engine.run(data, signals)

    results["returns"] = results["portfolio"].pct_change().fillna(0)
    print("Sharpe:", sharpe_ratio(results["returns"]))
    print("Sortino:", sortino_ratio(results["returns"]))
    print("Max DD:", max_drawdown(results["portfolio"]))
