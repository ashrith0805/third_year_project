#!/bin/bash
# ==============================================================
#  Project Bootstrap Script — Intelligent Algorithmic Trading
#  Creates project folders and base Python files
# ==============================================================
# Usage:  bash setup_trading_framework.sh
# ==============================================================

echo "📦 Setting up project structure..."

mkdir -p trading_framework/{data,strategies,ml_models,rl_agents,utils,tests}
mkdir -p notebooks reports data/raw data/processed

# -----------------------------
# Root files
# -----------------------------
cat > README.md <<'EOF'
# Intelligent Algorithmic Trading Framework

A modular Python framework for comparing rule-based, machine learning,
and reinforcement learning trading strategies under controlled and reproducible conditions.
EOF

cat > requirements.txt <<'EOF'
pandas
numpy
matplotlib
yfinance
scikit-learn
torch
gymnasium
stable-baselines3
EOF

cat > .gitignore <<'EOF'
__pycache__/
*.pyc
*.pyo
*.pkl
*.log
data/raw/*
data/processed/*
.ipynb_checkpoints/
EOF

# -----------------------------
# Package: trading_framework
# -----------------------------
cat > trading_framework/__init__.py <<'EOF'
"""
Core package for the Algorithmic Trading Comparison Framework.
Provides backtesting, evaluation, and model orchestration modules.
"""
EOF

# -----------------------------
# Data Loader
# -----------------------------
cat > trading_framework/data_loader.py <<'EOF'
import os
import pandas as pd
import yfinance as yf
from pathlib import Path


class DataLoader:
    """
    Handles dataset retrieval, caching, and standardisation.
    Default dataset: SPY daily OHLCV (2010–2024).
    """

    def __init__(self, symbol="SPY", start="2010-01-01", end="2024-12-31"):
        self.symbol = symbol
        self.start = start
        self.end = end
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def _data_path(self):
        return self.data_dir / f"{self.symbol}.csv"

    def download(self, force=False):
        path = self._data_path()
        if path.exists() and not force:
            return pd.read_csv(path, index_col=0, parse_dates=True)

        print(f"Downloading {self.symbol} data from Yahoo Finance...")
        df = yf.download(
            self.symbol,
            start=self.start,
            end=self.end,
            progress=False,
            auto_adjust=True
        )
        df = df.rename(columns=str.lower)
        df.to_csv(path)
        return df

    def load(self, split=True):
        df = self.download()
        if not split:
            return df
        train = df.loc[:'2018-12-31']
        valid = df.loc['2019-01-01':'2021-12-31']
        test = df.loc['2022-01-01':]
        return {"train": train, "valid": valid, "test": test}
EOF

# -----------------------------
# Backtesting Engine
# -----------------------------
cat > trading_framework/backtest_engine.py <<'EOF'
import numpy as np
import pandas as pd


class BacktestEngine:
    """
    Lightweight daily backtesting engine for single-asset strategies.
    """

    def __init__(self, initial_capital=100_000, transaction_cost=0.0005):
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost

    def run(self, data: pd.DataFrame, signals: pd.Series):
        prices = data["close"].astype(float)
        signals = signals.reindex(prices.index).fillna(0.0)

        portfolio = np.zeros(len(prices))
        cash = np.zeros(len(prices))
        holdings = np.zeros(len(prices))

        cash[0] = self.initial_capital
        for i in range(1, len(prices)):
            target = signals.iloc[i]
            prev_hold = holdings[i - 1]
            trade = target - prev_hold

            trade_cost = abs(trade) * self.transaction_cost * prices.iloc[i]
            cash[i] = cash[i - 1] - trade * prices.iloc[i] - trade_cost
            holdings[i] = target
            portfolio[i] = cash[i] + holdings[i] * prices.iloc[i]

        return pd.DataFrame({
            "cash": cash,
            "holdings": holdings * prices.values,
            "portfolio": portfolio
        }, index=prices.index)
EOF

# -----------------------------
# Strategies
# -----------------------------
cat > trading_framework/strategies/__init__.py <<'EOF'
from .moving_average import MovingAverageCrossStrategy
EOF

cat > trading_framework/strategies/base.py <<'EOF'
import pandas as pd
from abc import ABC, abstractmethod


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies."""

    @abstractmethod
    def generate_signals(self, data: pd.DataFrame) -> pd.Series:
        pass
EOF

cat > trading_framework/strategies/moving_average.py <<'EOF'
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
EOF

# -----------------------------
# Metrics
# -----------------------------
cat > trading_framework/metrics.py <<'EOF'
import numpy as np
import pandas as pd


def sharpe_ratio(returns: pd.Series, risk_free=0.0, periods=252):
    excess = returns - risk_free / periods
    return np.sqrt(periods) * excess.mean() / excess.std() if excess.std() != 0 else 0


def sortino_ratio(returns: pd.Series, risk_free=0.0, periods=252):
    downside = returns[returns < 0]
    return np.sqrt(periods) * (returns.mean() - risk_free / periods) / downside.std() if downside.std() != 0 else 0


def max_drawdown(equity: pd.Series):
    roll_max = equity.cummax()
    drawdown = equity / roll_max - 1
    return drawdown.min()
EOF

# -----------------------------
# Demo Script
# -----------------------------
cat > run_baselines.py <<'EOF'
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
EOF


echo "✅ Project structure created successfully!"
tree -L 2
EOF
