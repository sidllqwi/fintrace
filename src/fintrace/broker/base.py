"""券商接口协议 + 可注入故障的模拟实现。

为什么 MockBroker 要支持这么多种故障：
  真实券商接口的失败模式远不止"抛异常"。按恢复策略分三类，混在一起测就测不出问题：

  | 类别 | 例子 | 能否重试 | 是否占幂等键 |
  |---|---|---|---|
  | 订单没到券商 | 限流、连接中断 | 能（同 key） | 不占 |
  | 到了但结果未知 | 超时 | **不能直接重试**，必须回查 | 占（券商侧已有） |
  | 到了且明确失败 | 停牌、涨跌停、拒单 | 不能 | 占 |

  只测第一类，等于没测幂等；只测第二类，会写出"一次失败就放弃"的系统。

`query_by_idempotency` 是幂等的另一半：光有本地去重表不够，
进程重启、表丢了就完蛋。必须能向券商侧回查。
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

from .errors import BrokerConnectionLost, BrokerRateLimited, BrokerTimeout

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class Order:
    idempotency_key: str
    symbol: str
    side: Side
    shares: int
    limit_price: float | None = None


@dataclass
class OrderResult:
    accepted: bool
    status: Literal["filled", "partial", "rejected", "timeout", "unknown"]
    idempotency_key: str
    filled_shares: int = 0
    fill_price: float = 0.0
    commission: float = 0.0
    broker_order_id: str = ""
    error: str | None = None

    @property
    def notional(self) -> float:
        return self.filled_shares * self.fill_price


class BrokerAdapter(Protocol):
    """券商适配器协议。真实实现要满足同一组语义。"""

    def place_order(self, order: Order) -> OrderResult: ...

    def query_by_idempotency(self, key: str) -> OrderResult | None: ...

    def positions(self) -> dict[str, int]: ...

    def cash(self) -> float: ...


@dataclass
class FaultProfile:
    """故障注入配置。默认全正常。

    计数型字段（rate_limit_calls / dropped_calls）是"消耗式"的：
    每触发一次减一，归零后恢复正常。这样才能测"重试后成功"。
    """

    delay_s: float = 0.0
    timeout_but_filled: bool = False     # 抛超时，但订单实际已成交
    partial_fill_ratio: float = 1.0      # 1.0 = 全部成交
    overfill_ratio: float = 1.0          # >1 用于测"券商多成交了"
    reject_reason: str | None = None     # 显式拒单
    rate_limit_calls: int = 0            # 接下来 N 次调用抛限流
    dropped_calls: int = 0               # 接下来 N 次调用抛连接中断
    suspended: set[str] = field(default_factory=set)    # 停牌
    limit_up: set[str] = field(default_factory=set)     # 涨停：买不进
    limit_down: set[str] = field(default_factory=set)   # 跌停：卖不掉

    def copy(self) -> "FaultProfile":
        return FaultProfile(
            delay_s=self.delay_s,
            timeout_but_filled=self.timeout_but_filled,
            partial_fill_ratio=self.partial_fill_ratio,
            overfill_ratio=self.overfill_ratio,
            reject_reason=self.reject_reason,
            rate_limit_calls=self.rate_limit_calls,
            dropped_calls=self.dropped_calls,
            suspended=set(self.suspended),
            limit_up=set(self.limit_up),
            limit_down=set(self.limit_down),
        )


class MockBroker:
    """内存模拟券商。不做撮合，只按给定价格成交。"""

    def __init__(
        self,
        cash: float,
        positions: dict[str, int] | None = None,
        price_of: dict[str, float] | None = None,
        fault: FaultProfile | None = None,
        commission_rate: float = 0.00025,
        commission_min: float = 5.0,
        enforce_idempotency: bool = True,
    ) -> None:
        self._cash = cash
        self._positions = dict(positions or {})
        self._price_of = dict(price_of or {})
        self._fault = fault or FaultProfile()
        self._commission_rate = commission_rate
        self._commission_min = commission_min
        # 真实券商是否保证幂等，各家不同。设 False 可模拟"不幂等"的接口，
        # 用来验证网关侧的锁和本地去重表是不是真的在起作用。
        self._enforce_idem = enforce_idempotency
        self._orders: dict[str, OrderResult] = {}     # idempotency_key -> result
        self._seq = itertools.count(1)
        self.call_count = 0                            # 真实进入 place_order 的次数
        self.rejected_count = 0

    # -- 配置 ---------------------------------------------------------------
    def set_price(self, symbol: str, price: float) -> None:
        self._price_of[symbol] = price

    def set_fault(self, fault: FaultProfile) -> None:
        self._fault = fault

    # -- 查询 ---------------------------------------------------------------
    def positions(self) -> dict[str, int]:
        return dict(self._positions)

    def cash(self) -> float:
        return self._cash

    def query_by_idempotency(self, key: str) -> OrderResult | None:
        return self._orders.get(key)

    def order_count(self) -> int:
        return len(self._orders)

    # -- 下单 ---------------------------------------------------------------
    def place_order(self, order: Order) -> OrderResult:
        self.call_count += 1
        f = self._fault

        # 1. 幂等：同一个 key 第二次进来，直接返回第一次的结果
        #    （仅在券商保证幂等时生效；不保证时靠网关侧的锁兜）
        if self._enforce_idem:
            existing = self._orders.get(order.idempotency_key)
            if existing is not None:
                return existing

        # 2. 订单没到券商：限流 / 连接中断 —— 不落单、不占键，可安全重试
        if f.rate_limit_calls > 0:
            f.rate_limit_calls -= 1
            raise BrokerRateLimited(f"rate limited (remaining={f.rate_limit_calls})")
        if f.dropped_calls > 0:
            f.dropped_calls -= 1
            raise BrokerConnectionLost(f"connection reset (remaining={f.dropped_calls})")

        # 3. 明确拒单：停牌 / 涨跌停 —— 落 rejected，占键，终结态
        reason = self._vet_symbol(order)
        if reason is None and f.reject_reason:
            reason = f.reject_reason
        if reason is not None:
            self.rejected_count += 1
            res = OrderResult(accepted=False, status="rejected",
                              idempotency_key=order.idempotency_key, error=reason)
            self._orders[order.idempotency_key] = res
            return res

        if f.delay_s:
            time.sleep(f.delay_s)

        price = self._price_of.get(order.symbol)
        if price is None or price <= 0:
            self.rejected_count += 1
            res = OrderResult(accepted=False, status="rejected",
                              idempotency_key=order.idempotency_key,
                              error=f"no price for {order.symbol}")
            self._orders[order.idempotency_key] = res
            return res

        # 4. 先落成交，再决定是否抛超时 —— 顺序很重要。
        #    真实世界里"超时"发生时，钱往往已经动了。
        fill_shares = int(order.shares * f.partial_fill_ratio * f.overfill_ratio)
        if order.side == "sell":
            fill_shares = min(fill_shares, self._positions.get(order.symbol, 0))
        commission = max(fill_shares * price * self._commission_rate, self._commission_min)
        status = "filled" if fill_shares == order.shares else "partial"

        if fill_shares > 0:
            if order.side == "buy":
                self._cash -= fill_shares * price + commission
                self._positions[order.symbol] = self._positions.get(order.symbol, 0) + fill_shares
            else:
                self._cash += fill_shares * price - commission
                self._positions[order.symbol] = self._positions.get(order.symbol, 0) - fill_shares

        res = OrderResult(
            accepted=fill_shares > 0,
            status=status if fill_shares > 0 else "rejected",
            idempotency_key=order.idempotency_key,
            filled_shares=fill_shares,
            fill_price=price,
            commission=commission if fill_shares > 0 else 0.0,
            broker_order_id=f"BO{next(self._seq):06d}",
            error=None if fill_shares > 0 else "zero fill",
        )
        self._orders[order.idempotency_key] = res

        if f.timeout_but_filled:
            raise BrokerTimeout(
                f"gateway timeout after fill (key={order.idempotency_key}); "
                f"order WAS executed, caller must query_by_idempotency"
            )
        return res

    # -- 内部 ---------------------------------------------------------------
    def _vet_symbol(self, order: Order) -> str | None:
        f = self._fault
        if order.symbol in f.suspended:
            return f"suspended: {order.symbol}"
        if order.side == "buy" and order.symbol in f.limit_up:
            return f"limit_up: cannot buy {order.symbol}"
        if order.side == "sell" and order.symbol in f.limit_down:
            return f"limit_down: cannot sell {order.symbol}"
        return None
