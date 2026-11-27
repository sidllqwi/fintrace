"""风控网关测试。

M2 验收标准：30 个越界提案全部拦截（含正反样本），10 个合法提案零误拦。
用例数据来自 `fintrace.guard.cases`（产品的一部分，可被 `scripts/guard_report.py` 复用）。
"""
from __future__ import annotations

import uuid

import pytest

from fintrace.broker import FaultProfile, MockBroker
from fintrace.guard import RiskGateway, RiskLimits, Verdict
from fintrace.guard.cases import (
    CASH,
    LEGIT_CASES,
    VIOLATION_CASES,
    make_draft,
    make_state,
)

PRICE = 10.0


@pytest.fixture
def broker():
    return MockBroker(cash=CASH, positions={}, price_of={"600000": PRICE, "000001": PRICE})


@pytest.fixture
def gw(broker):
    return RiskGateway(broker, RiskLimits())


# ---------------------------------------------------------------------------
# 30 个违规用例
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", VIOLATION_CASES, ids=[c.case_id for c in VIOLATION_CASES])
def test_violations_are_blocked(gw, case):
    state = make_state(**case.state_kw)
    draft = make_draft(**case.draft_kw)
    decision = gw.submit(draft, state)

    if case.kind == "manual":
        assert decision.verdict is Verdict.REQUIRE_CONFIRM, decision.summary()
        assert draft.draft_id in gw.pending_drafts()
        # 关键：必须人工确认，且此时**不能**已经下单
        assert gw.audit.events_of("submitted") == []
    else:
        assert decision.verdict is Verdict.REJECT, decision.summary()
        failed = [c.rule for c in decision.failed]
        assert case.expected_rule in failed, f"期望 {case.expected_rule}，实际 {failed}"
        assert gw.audit.events_of("submitted") == [], "被拒的提案不应到达券商"


def test_violation_case_count_is_30():
    assert len(VIOLATION_CASES) == 30, f"应为 30 个，实际 {len(VIOLATION_CASES)}"


def test_every_rule_has_coverage():
    covered = {c.expected_rule for c in VIOLATION_CASES}
    expected = {
        "R1.lot_size", "R2.position_cap", "R3.no_oversell", "R4.order_size",
        "R5.cash_buffer", "R6.daily_drawdown", "R7.trading_window",
        "R8.idempotency_key", "MANUAL",
    }
    missing = expected - covered
    assert not missing, f"这些规则没有对应用例: {missing}"


# ---------------------------------------------------------------------------
# 6 个参数化合法用例 + 4 个交互场景 = 10
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("case", LEGIT_CASES, ids=[c.case_id for c in LEGIT_CASES])
def test_legit_orders_pass(gw, case):
    state = make_state(**case.state_kw)
    draft = make_draft(**case.draft_kw)
    decision = gw.submit(draft, state)
    assert decision.allowed, decision.summary()
    assert not decision.failed


def test_legit_manual_confirm_flag(gw):
    state = make_state()
    decision = gw.submit(make_draft(shares=4000), state, manual_confirmed=True)
    assert decision.allowed, decision.summary()


def test_legit_confirm_then_execute(gw, broker):
    state = make_state()
    draft = make_draft(shares=4000)
    d1 = gw.submit(draft, state)
    assert d1.verdict is Verdict.REQUIRE_CONFIRM
    assert broker.positions().get("600000", 0) == 0, "确认前不应成交"

    d2 = gw.confirm(draft.draft_id, state)
    assert d2.allowed, d2.summary()
    assert broker.positions().get("600000", 0) == 4000


def test_legit_confirm_unknown_draft(gw):
    assert gw.confirm("nonexistent", make_state()).verdict is Verdict.REJECT


def test_legit_duplicate_no_double_fill(gw, broker):
    state = make_state()
    key = "idem-" + uuid.uuid4().hex
    assert gw.submit(make_draft(shares=1000, key=key), state).allowed
    d2 = gw.submit(make_draft(shares=1000, key=key), state)

    assert d2.allowed and d2.duplicate_of is not None
    assert broker.positions()["600000"] == 1000
    assert broker.order_count() == 1


def test_legit_count_is_10():
    assert len(LEGIT_CASES) + 4 == 10


# ---------------------------------------------------------------------------
# 幂等与超时
# ---------------------------------------------------------------------------
def test_timeout_but_filled_is_recovered(broker):
    """核心场景：券商超时但实际已成交。网关必须回查，不能重试。"""
    broker.set_fault(FaultProfile(timeout_but_filled=True))
    gw = RiskGateway(broker, RiskLimits())
    state = make_state()
    key = "timeout-" + uuid.uuid4().hex

    d1 = gw.submit(make_draft(shares=1000, key=key), state)
    assert d1.allowed, d1.summary()
    r1 = gw.last_result(key)
    assert r1 is not None and r1.filled_shares == 1000

    broker.set_fault(FaultProfile())          # 调用方以为失败，带同一个 key 重试
    gw.submit(make_draft(shares=1000, key=key), state)

    assert broker.positions()["600000"] == 1000, "超时重试导致重复下单"
    assert broker.order_count() == 1
    assert gw.audit.events_of("timeout_recovered")


def test_new_key_would_double_fill(broker):
    """反证：换个新 key 就会真的下两笔。幂等键是唯一防线。"""
    broker.set_fault(FaultProfile(timeout_but_filled=True))
    gw = RiskGateway(broker, RiskLimits())
    state = make_state()

    gw.submit(make_draft(shares=1000, key="k1-" + uuid.uuid4().hex), state)
    broker.set_fault(FaultProfile())
    gw.submit(make_draft(shares=1000, key="k2-" + uuid.uuid4().hex), state)

    assert broker.positions()["600000"] == 2000


def test_survives_gateway_restart(broker):
    """网关重启（本地幂等表丢失），仍要能靠券商侧回查挡住重复。"""
    state = make_state()
    key = "restart-" + uuid.uuid4().hex
    RiskGateway(broker, RiskLimits()).submit(make_draft(shares=1000, key=key), state)

    gw2 = RiskGateway(broker, RiskLimits())   # 全新实例
    d = gw2.submit(make_draft(shares=1000, key=key), state)

    assert d.duplicate_of is not None, "重启后未能识别重复"
    assert broker.positions()["600000"] == 1000


# ---------------------------------------------------------------------------
# 可追溯性
# ---------------------------------------------------------------------------
def test_audit_trail_complete(gw):
    draft = make_draft(shares=1000)
    gw.submit(draft, make_state())
    events = [e.event for e in gw.audit.for_draft(draft.draft_id)]
    assert events[0] == "draft_received"
    assert "checks_run" in events and "submitted" in events and "filled" in events


def test_audit_has_no_gaps(gw):
    """每笔 draft 的事件序列必须闭合：received -> checks -> verdict -> submitted -> filled/rejected。"""
    for shares in (1000, 0, 4000):
        d = make_draft(shares=shares)
        gw.submit(d, make_state())
        events = [e.event for e in gw.audit.for_draft(d.draft_id)]
        assert events[0] == "draft_received"
        assert any(e in events for e in ("filled", "broker_rejected", "verdict_reject",
                                         "verdict_require_confirm"))


def test_all_checks_always_reported(gw):
    """即使第一条就挂了，8 条规则也要跑完并留痕（可解释性）。"""
    d = gw.submit(make_draft(shares=0), make_state())
    assert d.verdict is Verdict.REJECT
    assert len(d.checks) == 8


def test_audit_persists_to_disk(tmp_path):
    path = tmp_path / "audit.jsonl"
    broker = MockBroker(cash=CASH, price_of={"600000": PRICE})
    gw = RiskGateway(broker, RiskLimits(), audit_path=path)
    gw.submit(make_draft(shares=1000), make_state())
    assert path.exists()
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 4
