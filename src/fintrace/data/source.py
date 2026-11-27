"""数据获取与本地缓存。

原则：
  1. 只拉一次，落盘为 parquet/csv，之后所有实验读缓存 —— 保证可复现。
  2. 缓存文件名带 adjust 口径，防止把不复权数据当前复权用。
  3. 每次读取都记录 fetched_at 与源标识，写进快照元数据。
"""
from __future__ import annotations

import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")

CN_COLUMN_MAP = {
    "日期": "date",
    "股票代码": "symbol",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",     # 单位：手
    "成交额": "amount",     # 单位：元
    "涨跌幅": "pct_chg",    # 单位：%
    "换手率": "turnover",   # 单位：%
}

STANDARD_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]


def _cache_path(cache_dir: Path, symbol: str, start: str, end: str, adjust: str) -> Path:
    tag = adjust if adjust else "raw"
    return cache_dir / f"{symbol}_{start}_{end}_{tag}.csv"


def _normalize(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    df = raw.rename(columns=CN_COLUMN_MAP)
    if "symbol" not in df.columns:
        df["symbol"] = symbol
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for col in ("open", "high", "low", "close", "volume", "amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[STANDARD_COLUMNS].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    return df


def fetch_symbol(
    symbol: str,
    start: str,
    end: str,
    adjust: str = "qfq",
    cache_dir: str | Path = "data_cache",
    force: bool = False,
    retries: int = 3,
) -> pd.DataFrame:
    """拉取单只标的日线，带磁盘缓存与重试。

    返回列：date, symbol, open, high, low, close, volume, amount
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _cache_path(cache_dir, symbol, start, end, adjust)

    if path.exists() and not force:
        df = pd.read_csv(path, dtype={"symbol": str})
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return df

    import akshare as ak

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            raw = ak.stock_zh_a_hist_em(
                symbol=symbol,
                period="daily",
                start_date=start,
                end_date=end,
                adjust=adjust,
            )
            if raw is None or raw.empty:
                raise ValueError(f"empty response for {symbol}")
            df = _normalize(raw, symbol)
            df.to_csv(path, index=False, encoding="utf-8")
            return df
        except Exception as exc:  # noqa: BLE001 - 网络源不稳定，需要宽捕获
            last_err = exc
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"fetch failed for {symbol} after {retries} attempts: {last_err}")


def fetch_index(
    symbol: str,
    start: str,
    end: str,
    cache_dir: str | Path = "data_cache",
    force: bool = False,
    retries: int = 3,
) -> pd.DataFrame:
    """拉取指数日线（沪深300 等）。

    注意：index_zh_hist_em 内部按时间段分片请求，比个股接口慢约 20 倍。
    因此必须缓存——一次拉取约 20 秒，重复拉取毫无意义。
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"IDX_{symbol}_{start}_{end}.csv"

    if path.exists() and not force:
        df = pd.read_csv(path)
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return df

    import akshare as ak

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            raw = ak.index_zh_hist_em(symbol=symbol, period="daily",
                                      start_date=start, end_date=end)
            if raw is None or raw.empty:
                raise ValueError(f"empty index response for {symbol}")
            df = raw.rename(columns={"日期": "date", "开盘": "open", "收盘": "close",
                                     "最高": "high", "最低": "low",
                                     "成交量": "volume", "成交额": "amount"})
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
            for col in ("open", "high", "low", "close", "volume", "amount"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df[["date", "open", "high", "low", "close", "volume", "amount"]] \
                .sort_values("date").reset_index(drop=True)
            df.to_csv(path, index=False, encoding="utf-8")
            return df
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"index fetch failed for {symbol}: {last_err}")


def fetch_panel(
    symbols: tuple[str, ...] | list[str],
    start: str,
    end: str,
    adjust: str = "qfq",
    cache_dir: str | Path = "data_cache",
    force: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """批量拉取并拼接成长表。单只失败不中断，但要显式报告。"""
    frames: list[pd.DataFrame] = []
    failed: list[str] = []
    for i, sym in enumerate(symbols, 1):
        if verbose:
            print(f"  [{i}/{len(symbols)}] {sym} ...", end=" ", flush=True)
        try:
            one = fetch_symbol(sym, start, end, adjust, cache_dir, force)
            frames.append(one)
            if verbose:
                print(f"{len(one)} rows")
        except Exception as exc:  # noqa: BLE001
            failed.append(sym)
            if verbose:
                print(f"FAILED ({exc})")
    if failed:
        print(f"[WARN] {len(failed)} symbol(s) failed: {failed}")
    if not frames:
        raise RuntimeError("no data fetched at all")
    panel = pd.concat(frames, ignore_index=True)
    panel["fetched_at"] = datetime.now().isoformat(timespec="seconds")
    return panel
