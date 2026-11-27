"""技术指标与信号。

铁律：指标只能在这里用确定性代码算，**绝不允许 LLM 心算**。
LLM 只能读这里算好的数，不能自己产生数值。
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def realized_vol(series: pd.Series, window: int = 20, periods_per_year: int = 252) -> pd.Series:
    return series.pct_change().rolling(window, min_periods=window).std() * np.sqrt(periods_per_year)


def momentum(close_matrix: pd.DataFrame, lookback: int) -> pd.Series:
    """横截面动量：最新收盘 / lookback 前收盘 - 1。"""
    if len(close_matrix) < lookback + 1:
        return pd.Series(dtype="float64")
    past = close_matrix.iloc[-lookback - 1]
    now = close_matrix.iloc[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = now / past - 1.0
    return ret.replace([np.inf, -np.inf], np.nan).dropna()


def select_top_k(close_matrix: pd.DataFrame, lookback: int, top_k: int) -> list[str]:
    """选动量最强的 top_k 只。纯函数，无随机性，无未来数据（传入矩阵已截断）。"""
    ret = momentum(close_matrix, lookback)
    if ret.empty:
        return []
    return ret.nlargest(min(top_k, len(ret))).index.tolist()
