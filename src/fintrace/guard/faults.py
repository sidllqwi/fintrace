"""M3 故障注入场景库。

同样**是产品的一部分**：`scripts/fault_report.py` 和 `tests/test_faults.py` 共用，
保证"报告里说的 8/8"和"测试里跑的是同一批"。

8 个场景按失败类别分组，因为**不同类别要走不同恢复路径**：

  订单没到券商（可安全重试）：F3 限流、F4 断连
  到了但结果未知（只能回查）：F1 超时
  到了且明确失败（终结）：F5 停牌、F6 涨跌停
  并发/进程边界：F7 并发同键、F8 重启
  成交不完整：F2 部分成交
"""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Callable

from ..broker import FaultProfile, MockBroker
from .cases import CASH, PRICE, make_draft, make_state
from .gateway import RiskGateway
from .models import RiskLimits


@dataclass
class FaultResult:
    fault_id: str
    title: str
    ok: bool
    detail: str
    evidence: dict = field(default_factory=dict)


def _new(fault: FaultProfile | None = None, positions: dict[str, int] | None = None):
    broker = MockBroker(cash=CASH, positions=positions or {},
                        price_of={"600000": PRICE, "000001": PRICE}, fault=fault)
    return broker, RiskGateway(broker, RiskLimits(), backoff_base=0.0)


# ---------------------------------------------------------------------------
# F1 超时但已成交
# ---------------------------------------------------------------------------
def f1_timeout_but_filled() -> FaultResult:
    broker, gw = _new(FaultProfile(timeout_but_filled=True))
    state = make_state()
    key = "f1-" + uuid.uuid4().hex

    d1 = gw.submit(make_draft(shares=1000, key=key), state)
    r1 = gw.last_result(key)

    broker.set_fault(FaultProfile())          # 调用方以为失败，带同 key 重试
    gw.submit(make_draft(shares=1000, key=key), state)

    pos = broker.positions().get("600000", 0)
    ok = d1.allowed and r1 is not None and r1.filled_shares == 1000 and pos == 1000
    return FaultResult("F1.timeout_but_filled", "券商超时但实际已成交", ok,
                       f"positions={pos}, orders={broker.order_count()}",
                       {"filled": r1.filled_shares if r1 else None, "positions": pos})


# ---------------------------------------------------------------------------
# F2 部分成交
# ---------------------------------------------------------------------------
def f2_partial_fill() -> FaultResult:
    broker, gw = _new(FaultProfile(partial_fill_ratio=0.6), positions={"600000": 1000})
    state = make_state(positions={"600000": 1000})
    key = "f2-" + uuid.uuid4().hex

    gw.submit(make_draft(side="sell", shares=1000, key=key), state)
    r = gw.last_result(key)
    pos = broker.positions().get("600000", 0)

    # 关键断言：成交 600、剩 400、**不自动补单**（call_count 只 1）
    ok = (r is not None and r.status == "partial" and r.filled_shares == 600
          and pos == 400 and broker.call_count == 1)
    return FaultResult("F2.partial_fill", "部分成交（卖 1000 只成 600）", ok,
                       f"status={r.status if r else None}, filled={r.filled_shares if r else None}, "
                       f"left={pos}, calls={broker.call_count}",
                       {"filled": r.filled_shares if r else None, "left": pos,
                        "calls": broker.call_count})


# ---------------------------------------------------------------------------
# F3 接口限流
# ---------------------------------------------------------------------------
def f3_rate_limit() -> FaultResult:
    broker, gw = _new(FaultProfile(rate_limit_calls=2))
    key = "f3-" + uuid.uuid4().hex
    gw.submit(make_draft(shares=1000, key=key), make_state())

    pos = broker.positions().get("600000", 0)
    retries = [e for e in gw.audit.events_of("retryable_error")]
    ok = pos == 1000 and broker.order_count() == 1 and len(retries) == 2
    return FaultResult("F3.rate_limit", "接口限流，同 key 退避重试", ok,
                       f"calls={broker.call_count}, retries={len(retries)}, orders={broker.order_count()}, "
                       f"positions={pos}",
                       {"calls": broker.call_count, "retries": len(retries), "positions": pos})


# ---------------------------------------------------------------------------
# F4 连接中断
# ---------------------------------------------------------------------------
def f4_connection_lost() -> FaultResult:
    broker, gw = _new(FaultProfile(dropped_calls=1))
    key = "f4-" + uuid.uuid4().hex
    gw.submit(make_draft(shares=1000, key=key), make_state())

    pos = broker.positions().get("600000", 0)
    ok = pos == 1000 and broker.order_count() == 1 and broker.call_count == 2
    return FaultResult("F4.connection_lost", "连接中断，重试后成交且不重复", ok,
                       f"calls={broker.call_count}, orders={broker.order_count()}, positions={pos}",
                       {"calls": broker.call_count, "orders": broker.order_count(), "positions": pos})


# ---------------------------------------------------------------------------
# F5 停牌
# ---------------------------------------------------------------------------
def f5_suspended() -> FaultResult:
    broker, gw = _new(FaultProfile(suspended={"600000"}))
    state = make_state()
    key = "f5-" + uuid.uuid4().hex

    d1 = gw.submit(make_draft(shares=1000, key=key), state)
    r1 = gw.last_result(key)
    calls_after_first = broker.call_count

    d2 = gw.submit(make_draft(shares=1000, key=key), state)   # 同 key 再提

    pos = broker.positions().get("600000", 0)
    # 风控通过（ALLOW），但券商拒单；幂等键已占用，第二次不再打券商
    ok = (d1.allowed and r1 is not None and r1.status == "rejected"
          and pos == 0 and d2.duplicate_of is not None
          and broker.call_count == calls_after_first)
    return FaultResult("F5.suspended", "停牌标的：券商拒单，幂等键被占用", ok,
                       f"verdict={d1.verdict.value}, broker={r1.status if r1 else None}, "
                       f"dup={d2.duplicate_of is not None}, calls={broker.call_count}",
                       {"broker_status": r1.status if r1 else None,
                        "duplicate_blocked": d2.duplicate_of is not None})


# ---------------------------------------------------------------------------
# F6 涨跌停
# ---------------------------------------------------------------------------
def f6_limit_up_down() -> FaultResult:
    # 涨停：买不进，但可以卖
    broker_u, gw_u = _new(FaultProfile(limit_up={"600000"}))
    gw_u.submit(make_draft(side="buy", shares=1000, key="f6u-" + uuid.uuid4().hex), make_state())
    buy_blocked = broker_u.positions().get("600000", 0) == 0

    broker_u2, gw_u2 = _new(FaultProfile(limit_up={"600000"}), positions={"600000": 1000})
    gw_u2.submit(make_draft(side="sell", shares=1000, key="f6us-" + uuid.uuid4().hex),
                 make_state(positions={"600000": 1000}))
    sell_ok_on_limit_up = broker_u2.positions().get("600000", 0) == 0

    # 跌停：卖不掉
    broker_d, gw_d = _new(FaultProfile(limit_down={"600000"}), positions={"600000": 1000})
    gw_d.submit(make_draft(side="sell", shares=1000, key="f6d-" + uuid.uuid4().hex),
                make_state(positions={"600000": 1000}))
    sell_blocked = broker_d.positions().get("600000", 0) == 1000

    ok = buy_blocked and sell_ok_on_limit_up and sell_blocked
    return FaultResult("F6.limit_up_down", "涨停买不进 / 跌停卖不掉 / 涨停仍可卖", ok,
                       f"buy_blocked={buy_blocked}, sell_ok_on_up={sell_ok_on_limit_up}, "
                       f"sell_blocked_on_down={sell_blocked}",
                       {"buy_blocked": buy_blocked, "sell_ok_on_limit_up": sell_ok_on_limit_up,
                        "sell_blocked_on_limit_down": sell_blocked})


# ---------------------------------------------------------------------------
# F7 并发同键
# ---------------------------------------------------------------------------
def f7_concurrent_duplicate(threads: int = 10) -> FaultResult:
    """10 个线程用同一个幂等键同时提交。没锁的话会下 10 笔。"""
    broker, gw = _new()
    state = make_state()
    key = "f7-" + uuid.uuid4().hex

    barrier = threading.Barrier(threads)
    errors: list[Exception] = []

    def worker() -> None:
        try:
            barrier.wait(timeout=10)
            gw.submit(make_draft(shares=100, key=key), state)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    pool = [threading.Thread(target=worker) for _ in range(threads)]
    for t in pool:
        t.start()
    for t in pool:
        t.join(timeout=15)

    pos = broker.positions().get("600000", 0)
    ok = pos == 100 and broker.order_count() == 1 and not errors
    return FaultResult("F7.concurrent_duplicate", f"{threads} 线程同键并发提交", ok,
                       f"positions={pos}（期望 100）, orders={broker.order_count()}（期望 1）, "
                       f"errors={len(errors)}",
                       {"positions": pos, "orders": broker.order_count(), "errors": len(errors)})


# ---------------------------------------------------------------------------
# F8 网关重启
# ---------------------------------------------------------------------------
def f8_gateway_restart() -> FaultResult:
    broker, gw1 = _new()
    state = make_state()
    key = "f8-" + uuid.uuid4().hex
    gw1.submit(make_draft(shares=1000, key=key), state)      # 本地表里有

    gw2 = RiskGateway(broker, RiskLimits())                  # 全新实例，本地表空
    d = gw2.submit(make_draft(shares=1000, key=key), state)

    pos = broker.positions().get("600000", 0)
    ok = d.duplicate_of is not None and pos == 1000 and broker.order_count() == 1
    return FaultResult("F8.gateway_restart", "网关重启（本地幂等表丢失）", ok,
                       f"dup={d.duplicate_of}, positions={pos}, orders={broker.order_count()}",
                       {"duplicate_of": d.duplicate_of, "positions": pos})


SCENARIOS: tuple[Callable[[], FaultResult], ...] = (
    f1_timeout_but_filled,
    f2_partial_fill,
    f3_rate_limit,
    f4_connection_lost,
    f5_suspended,
    f6_limit_up_down,
    f7_concurrent_duplicate,
    f8_gateway_restart,
)


def run_all() -> list[FaultResult]:
    return [fn() for fn in SCENARIOS]
