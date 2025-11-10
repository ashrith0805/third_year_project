"""
Configuration and Global Settings
=================================

Centralised configuration module for the trading framework.
Defines default symbols, data locations, trading parameters, and
reproducibility settings.

This file contains *no runtime logic* — only constants and dataclasses
that are imported throughout the framework.
"""

from dataclasses import dataclass
from pathlib import Path
import random
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _dir in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, LOGS_DIR, REPORTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------
# Global Constants
# ---------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------
# Trading Environment Parameters
# ---------------------------------------------------------------------

@dataclass
class TradingConfig:
    """
    Encapsulates default trading simulation parameters.

    Attributes
    ----------
    initial_capital : float
        Starting portfolio value in USD.
    transaction_cost : float
        Fractional cost per trade (0.0005 = 0.05% per side).
    slippage : float
        Fractional price slippage model for realistic execution.
    """

    initial_capital: float = 100_000.0
    transaction_cost: float = 0.0005
    slippage: float = 0.0002


TRADING_CONFIG = TradingConfig()

# ---------------------------------------------------------------------
# Dataset Configuration
# ---------------------------------------------------------------------

@dataclass
class DataConfig:
    """
    Default dataset parameters and paths.

    Attributes
    ----------
    symbol : str
        Ticker symbol used for backtesting.
    start : str
        Start date for historical data.
    end : str
        End date for historical data.
    interval : str
        Data frequency (e.g., '1d', '1h').
    """

    symbol: str = "SPY"
    start: str = "2010-01-01"
    end: str = "2024-12-31"
    interval: str = "1d"

    @property
    def raw_path(self) -> Path:
        return RAW_DATA_DIR / f"{self.symbol}_{self.interval}.csv"

    @property
    def processed_path(self) -> Path:
        return PROCESSED_DATA_DIR / f"{self.symbol}_{self.interval}_clean.csv"


DATA_CONFIG = DataConfig()

# ---------------------------------------------------------------------
# Logging Settings
# ---------------------------------------------------------------------

LOG_FILE = LOGS_DIR / "trading_framework.log"

# ---------------------------------------------------------------------
# Utility: Print summary
# ---------------------------------------------------------------------

def summary():
    """Quick helper to print active configuration for debugging."""
    print(f"Project root:       {PROJECT_ROOT}")
    print(f"Data source:        {DATA_CONFIG.symbol}")
    print(f"Date range:         {DATA_CONFIG.start} → {DATA_CONFIG.end}")
    print(f"Initial capital:    ${TRADING_CONFIG.initial_capital:,.2f}")
    print(f"Transaction cost:   {TRADING_CONFIG.transaction_cost*100:.3f}%")
    print(f"Slippage:           {TRADING_CONFIG.slippage*100:.3f}%")
    print(f"Random seed:        {SEED}")


if __name__ == "__main__":
    summary()
