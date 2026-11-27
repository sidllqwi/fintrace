"""故障注入测试（M3）。

8 个场景来自 `fintrace.guard.faults`，与 `scripts/fault_report.py` 共用同一份。

额外加了 4 项"证明测试本身有效"的检查：
  - 键级锁真的互斥（去掉它并发就会重复下单）
  - 规则层不依赖系统时钟
  - 重试耗尽时不会假装成功
  - 部分成交不会被自动补单
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from fintrace.broker import FaultProfile, MockBroker
from fintrace.guard import RiskGateway, RiskLimits
from fintrace.guard import faults as F
from fintrace.guard.cases import CASH, PRICE, make_draft, make_state


@pytest.mark.parametrize("scenario", F.SCENARIOS, ids=[s.__name__ for s in F.SCENARIOS])
def test_fault_scenario(scenario):
    result = scenario()
    assert result.ok, f"{result.fault_id}: {result.detail}"


def test_scenario_count_is_8():
    assert len(F.SCENARIOS) == 8


# ---------------------------------------------------------------------------
# 证明测试有效性
# ---------------------------------------------------------------------------
def test_key_lock_is_mutually_exclusive():
    """同一个 key 的两个临界区不能交错。这是 F7 能过的底层原因。"""
    broker = MockBroker(cash=CASH, price_of={"600000": PRICE})
    gw = RiskGateway(broker, RiskLimits())
    log: list[str] = []
    barrier = threading.Barrier(2)

    def worker(name: str) -> None:
        barrier.wait(timeout=5)
        with gw._key_lock("SAME-KEY"):
            log.append(f"{name}:enter")
            time.sleep(0.02)
            log.append(f"{name}:exit")

    ts = [threading.Thread(target=worker, args=(n,)) for n in ("A", "B")]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=5)

    # 合法序列只有 enter-exit-enter-exit（谁先无所谓），不能交错
    assert log[0].endswith(":enter")
    assert log[1].endswith(":exit")
    assert log[2].endswith(":enter")
    assert log[3].endswith(":exit")
    assert log[0].split(":")[0] == log[1].split(":")[0], "临界区被交错，锁失效"


def test_concurrent_without_lock_would_duplicate(monkeypatch):
    """反证：券商不保证幂等 + 网关锁被拆掉，并发同键就会重复下单。

    这个测试跑得通，说明 F7 的通过不是"运气好"。
    注意必须用 enforce_idempotency=False 的 broker —— 不然券商侧那一层
    会把重复挡住，测不出网关锁的作用。
    """
    from fintrace.guard import gateway as gwmod

    @contextmanager
    def _noop(self, key):
        yield

    monkeypatch.setattr(gwmod.RiskGateway, "_key_lock", _noop, raising=True)

    # delay_s 让 place_order 真正阻塞并释放 GIL —— 否则纯 Python 代码段
    # 在 GIL 下几乎不会切线程，竞争窗口根本打不开，测试就永远"通过"。
    broker = MockBroker(cash=CASH, price_of={"600000": PRICE},
                        fault=FaultProfile(delay_s=0.01),
                        enforce_idempotency=False)
    gw = RiskGateway(broker, RiskLimits())
    state = make_state()
    key = "race-key-0001"

    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait(timeout=5)
        gw.submit(make_draft(shares=100, key=key), state)

    ts = [threading.Thread(target=worker) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10)

    assert broker.positions().get("600000", 0) > 100, (
        "去锁后仍未重复 —— 这个反证测试本身失效了，需要重新设计"
    )


def test_gateway_lock_protects_non_idempotent_broker():
    """反过来：券商不幂等，但网关锁还在，就必须挡住。

    这才是 F7 真正验证的东西——不是"券商帮我们兜住了"。
    """
    broker = MockBroker(cash=CASH, price_of={"600000": PRICE},
                        fault=FaultProfile(delay_s=0.01),
                        enforce_idempotency=False)
    gw = RiskGateway(broker, RiskLimits())
    state = make_state()
    key = "race-key-0002"

    barrier = threading.Barrier(8)

    def worker() -> None:
        barrier.wait(timeout=5)
        gw.submit(make_draft(shares=100, key=key), state)

    ts = [threading.Thread(target=worker) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10)

    assert broker.positions().get("600000", 0) == 100


def test_rules_do_not_read_system_clock():
    """交易时段判定必须只看 state.now，不能碰系统时钟。

    时钟偏移在真实环境很常见（容器时区、NTP 漂移、夏令时），
    如果规则里写了 datetime.now()，测试就会随机器时间漂移。
    """
    from fintrace.guard import rules

    src = Path(rules.__file__).read_text(encoding="utf-8")
    assert "datetime.now(" not in src, "rules.py 不应直接读系统时钟"
    assert "date.today(" not in src


def test_clock_skew_does_not_change_verdict():
    """夜晚的 state.now 必须被拒，与机器当前几点无关。"""
    from datetime import datetime

    broker = MockBroker(cash=CASH, price_of={"600000": PRICE})
    gw = RiskGateway(broker, RiskLimits())

    night = make_state(now=datetime(2026, 11, 26, 2, 0))
    d = gw.submit(make_draft(shares=1000), night)
    assert d.verdict.value == "reject"
    assert any("trading_window" in r for r in d.reasons())


def test_retry_exhaustion_does_not_pretend_success():
    """限流一直不恢复时，结果必须是 unknown，不能假装成交。"""
    broker = MockBroker(cash=CASH, price_of={"600000": PRICE},
                        fault=FaultProfile(rate_limit_calls=99))
    gw = RiskGateway(broker, RiskLimits(), max_retries=3, backoff_base=0.0)
    key = "exhaust-" + "x" * 8
    gw.submit(make_draft(shares=1000, key=key), make_state())

    r = gw.last_result(key)
    assert r is not None and r.status == "unknown"
    assert r.filled_shares == 0
    assert broker.positions().get("600000", 0) == 0


def test_partial_fill_is_not_auto_topped_up():
    """部分成交后不得自动补单——那是最容易造成超量持仓的地方。"""
    result = F.f2_partial_fill()
    assert result.ok
    assert result.evidence["calls"] == 1
    assert result.evidence["filled"] < 1000
