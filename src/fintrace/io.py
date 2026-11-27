"""产物读写。

存在的理由（一个真实的坑）：
  `trades.csv` 里的 `symbol` 是 `000333` 这种带前导零的字符串，但 CSV 是无类型的，
  pandas 读回来会推断成整数 `333`。于是"成交记录"和"原始行情"对不上号——
  这直接破坏了可追溯性。

  这不是 pandas 的 bug，是格式选择的代价：**CSV 不携带类型信息**。
  处理方式有两条路：
    1. 换 parquet 这类带 schema 的格式（P2，需要 pyarrow）；
    2. 所有读入口强制 dtype（本模块的做法）。

  P1 选 2，并把这条写进 README —— 因为"知道自己的产物在哪会失真"比产物本身重要。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_trades(path: str | Path) -> pd.DataFrame:
    """读成交流水。symbol 强制为 6 位字符串。"""
    df = pd.read_csv(path, dtype={"symbol": str}, parse_dates=["date"])
    df["symbol"] = df["symbol"].str.zfill(6)
    return df


def load_nav(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def load_metrics(path: str | Path) -> dict:
    import json

    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
