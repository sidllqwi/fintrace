"""DataSnapshot：as-of 物理隔离 + 可复现 hash。

核心设计（面试必问点）：
  未来函数不是靠"约定不用"来防的，是靠**对象里根本没有那些数据**来防的。
  `DataSnapshot.as_of(t)` 返回的 `PriceView` 在构造时就已把 t 之后的行丢弃，
  下游函数拿到的是一个物理上不存在未来数据的对象。

可复现性：
  snapshot_id = sha256(canonical_bytes(prices) + canonical_json(params))
  同一份原始数据 + 同一组参数 → 同一个 ID。改任何一个字节，ID 就变。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

PRICE_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]


def canonical_bytes(df: pd.DataFrame, columns: list[str] | None = None) -> bytes:
    """把 DataFrame 序列化成稳定的字节串：固定列序、固定行序、固定浮点精度。"""
    cols = columns or [c for c in PRICE_COLUMNS if c in df.columns]
    d = df[cols].copy()
    if "date" in d.columns:
        d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    sort_keys = [c for c in ("date", "symbol") if c in d.columns]
    if sort_keys:
        d = d.sort_values(sort_keys).reset_index(drop=True)
    for col in d.columns:
        if pd.api.types.is_float_dtype(d[col]):
            d[col] = d[col].round(6)
    return d.to_csv(index=False, lineterminator="\n").encode("utf-8")


def canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def compute_id(payload: list[bytes]) -> str:
    h = hashlib.sha256()
    for p in payload:
        h.update(p)
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class PriceView:
    """某个决策日能看到的全部数据。构造后不可变，且不含未来数据。"""

    prices: pd.DataFrame
    benchmark: pd.DataFrame
    asof: pd.Timestamp

    def __post_init__(self) -> None:
        for df, name in ((self.prices, "prices"), (self.benchmark, "benchmark")):
            if not df.empty and "date" in df.columns:
                latest = pd.to_datetime(df["date"]).max()
                if latest > self.asof:
                    raise ValueError(
                        f"{name} contains data after asof={self.asof.date()} (latest={latest.date()}). "
                        "This means the as-of isolation was bypassed."
                    )

    def symbols(self) -> list[str]:
        return sorted(self.prices["symbol"].unique().tolist())

    def history(self, symbol: str, lookback: int) -> pd.DataFrame:
        """取某标的最近 lookback 根 K 线（升序）。不足则返回全部。"""
        g = self.prices.loc[self.prices["symbol"] == symbol].sort_values("date")
        return g.tail(lookback).reset_index(drop=True)

    def close_matrix(self) -> pd.DataFrame:
        """date x symbol 的收盘价透视表。"""
        return self.prices.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()

    def last_close(self) -> pd.Series:
        m = self.close_matrix()
        return m.iloc[-1] if len(m) else pd.Series(dtype="float64")


@dataclass(frozen=True)
class DataSnapshot:
    """一份带指纹的数据快照。内部持全量，对外只通过 as_of() 暴露截断视图。"""

    snapshot_id: str
    asof: pd.Timestamp
    params_fingerprint: dict
    _prices: pd.DataFrame
    _benchmark: pd.DataFrame
    meta: dict = field(default_factory=dict)

    # -- 构造 ---------------------------------------------------------------
    @classmethod
    def build(
        cls,
        prices: pd.DataFrame,
        benchmark: pd.DataFrame,
        params: dict,
        meta: dict | None = None,
    ) -> "DataSnapshot":
        p = prices.copy()
        b = benchmark.copy()
        p["date"] = pd.to_datetime(p["date"])
        b["date"] = pd.to_datetime(b["date"])
        p = p[PRICE_COLUMNS].sort_values(["symbol", "date"]).reset_index(drop=True)
        b = b[BENCH_COLUMNS].sort_values("date").reset_index(drop=True)

        asof = max(p["date"].max(), b["date"].max())
        sid = compute_id([canonical_bytes(p), canonical_bytes(b, BENCH_COLUMNS), canonical_json(params)])
        return cls(
            snapshot_id=sid,
            asof=asof,
            params_fingerprint=params,
            _prices=p,
            _benchmark=b,
            meta=meta or {},
        )

    # -- 访问 ---------------------------------------------------------------
    def as_of(self, t: str | pd.Timestamp) -> PriceView:
        """返回 t 日收盘后可见的数据视图。t 超过快照末日直接报错。"""
        ts = pd.Timestamp(t).normalize()
        if ts > self.asof:
            raise ValueError(f"as_of({ts.date()}) is beyond snapshot asof({self.asof.date()})")
        p = self._prices.loc[self._prices["date"] <= ts].copy()
        b = self._benchmark.loc[self._benchmark["date"] <= ts].copy()
        return PriceView(prices=p, benchmark=b, asof=ts)

    def full_view(self) -> PriceView:
        return self.as_of(self.asof)

    def trading_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(self._benchmark["date"].unique()))

    @property
    def n_rows(self) -> int:
        return len(self._prices)

    @property
    def n_symbols(self) -> int:
        return int(self._prices["symbol"].nunique())

    def describe(self) -> str:
        return (
            f"DataSnapshot(id={self.snapshot_id}, asof={self.asof.date()}, "
            f"rows={self.n_rows}, symbols={self.n_symbols}, "
            f"dates={len(self.trading_dates())})"
        )


BENCH_COLUMNS = ["date", "open", "high", "low", "close", "volume", "amount"]
