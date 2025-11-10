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
