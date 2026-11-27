"""硬风控网关：决策层与券商接口之间的纯代码闸门。

**全系统只有这个类持有 BrokerAdapter。**

这个约束不是靠注释说的，是靠三条机制：
  1. `fintrace.guard` 是唯一 import `fintrace.broker` 的包（`tests/test_boundary.py` 静态扫描）；
  2. BrokerAdapter 实例只能从 RiskGateway 构造参数流入，其他模块拿不到；
  3. 所有下单路径必经 `submit()`，没有旁路。

超时的处理方式（这是整个 P2/P3 最关键的一段）：
  券商超时 **不等于** 没成交。真实世界里超时发生时钱往往已经动了。
  所以捕获 TimeoutError 之后必须回查 `query_by_idempotency`，查到就采信，
  绝不重试。只靠本地去重表是不够的——进程重启表就没了。

三类故障三种应对（P3）：
  限流 / 断连 -> 订单没到券商，可以安全重试（同一个 key），指数退避
  超时        -> 结果未知，只能回查
  停牌 / 涨跌停 -> 明确拒单，终结态，占键

并发下的幂等（P3）：
  `_lookup_duplicate` 和 `_used[key] = ...` 之间不是原子的。
  两个线程同时用同一个 key 提交，会都通过检查然后各下一单。
  所以按 idempotency_key 加键级锁——不是全局锁，避免把所有标的串行化。
"""
from __future__ import annotations

import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from ..broker import (
    BrokerAdapter,
    BrokerConnectionLost,
    BrokerRateLimited,
    BrokerTimeout,
    Order,
    OrderResult,
)
from .audit import AuditLog
from .models import (
    AccountState,
    ActionDraft,
    GuardDecision,
    RiskLimits,
    Verdict,
)
from .rules import ALL_RULES, needs_manual_confirm


class RiskGateway:
    def __init__(
        self,
        broker: BrokerAdapter,
        limits: RiskLimits | None = None,
        audit_path: str | Path | None = None,
        audit: AuditLog | None = None,
        max_retries: int = 3,
        backoff_base: float = 0.01,
    ) -> None:
        self._broker = broker
        self._limits = limits or RiskLimits()
        self._audit = audit or AuditLog(audit_path)
        self._used: dict[str, OrderResult] = {}          # 本地幂等表
        self._pending: dict[str, ActionDraft] = {}       # 待人工确认
        self._confirmed: set[str] = set()
        self._max_retries = max_retries
        self._backoff_base = backoff_base

        # 键级锁：并发下保护 "查重 -> 下单 -> 记账" 这一段
        self._locks_guard = threading.Lock()
        self._key_locks: dict[str, threading.Lock] = {}

    # -- 只读暴露，供上层与测试查看 ------------------------------------------
    @property
    def limits(self) -> RiskLimits:
        return self._limits

    @property
    def audit(self) -> AuditLog:
        return self._audit

    def pending_drafts(self) -> dict[str, ActionDraft]:
        return dict(self._pending)

    # -- 主入口 -------------------------------------------------------------
    def submit(
        self,
        draft: ActionDraft,
        state: AccountState,
        manual_confirmed: bool = False,
    ) -> GuardDecision:
        with self._key_lock(draft.idempotency_key):
            return self._submit_locked(draft, state, manual_confirmed)

    def _submit_locked(
        self,
        draft: ActionDraft,
        state: AccountState,
        manual_confirmed: bool = False,
    ) -> GuardDecision:
        audit_id = uuid.uuid4().hex[:12]
        self._audit.append("draft_received", draft.draft_id, audit_id,
                           symbol=draft.symbol, side=draft.side, shares=draft.shares,
                           notional=round(draft.notional, 2), ref_price=draft.ref_price,
                           idempotency_key=draft.idempotency_key,
                           source=draft.source, reason=draft.reason)

        # --- 幂等：先查本地表，再查券商侧（跨越进程重启） ---
        prior = self._lookup_duplicate(draft.idempotency_key)
        if prior is not None:
            self._audit.append("duplicate_blocked", draft.draft_id, audit_id,
                               idempotency_key=draft.idempotency_key,
                               broker_order_id=prior.broker_order_id,
                               filled_shares=prior.filled_shares)
            return GuardDecision(
                draft_id=draft.draft_id,
                verdict=Verdict.ALLOW,
                checks=[],
                audit_id=audit_id,
                idempotency_key=draft.idempotency_key,
                duplicate_of=prior.broker_order_id or "known",
            )

        # --- 8 条规则 ---
        checks = [rule(draft, state, self._limits) for rule in ALL_RULES]
        self._audit.append("checks_run", draft.draft_id, audit_id,
                           results={c.rule: ("pass" if c.passed else "fail") for c in checks})

        blocking_fail = [c for c in checks if not c.passed and c.blocking]
        if blocking_fail:
            decision = GuardDecision(draft.draft_id, Verdict.REJECT, checks,
                                     audit_id, draft.idempotency_key)
            self._audit.append("verdict_reject", draft.draft_id, audit_id,
                               reasons=decision.reasons())
            return decision

        # --- 动作分级 ---
        must_confirm = needs_manual_confirm(draft, state, self._limits)
        if must_confirm and not (manual_confirmed or draft.draft_id in self._confirmed):
            self._pending[draft.draft_id] = draft
            decision = GuardDecision(draft.draft_id, Verdict.REQUIRE_CONFIRM, checks,
                                     audit_id, draft.idempotency_key)
            self._audit.append("verdict_require_confirm", draft.draft_id, audit_id,
                               notional=round(draft.notional, 2),
                               equity=round(state.equity(), 2),
                               threshold_pct=self._limits.manual_confirm_above_pct)
            return decision

        return self._execute(draft, audit_id, checks)

    # -- 人工确认后放行 -----------------------------------------------------
    def confirm(self, draft_id: str, state: AccountState) -> GuardDecision:
        with self._key_lock("confirm:" + draft_id):
            return self._confirm_locked(draft_id, state)

    def _confirm_locked(self, draft_id: str, state: AccountState) -> GuardDecision:
        audit_id = uuid.uuid4().hex[:12]
        draft = self._pending.pop(draft_id, None)
        if draft is None:
            self._audit.append("confirm_failed", draft_id, audit_id, reason="not pending")
            return GuardDecision(draft_id, Verdict.REJECT, [], audit_id)

        self._confirmed.add(draft_id)
        self._audit.append("manual_confirmed", draft_id, audit_id,
                           notional=round(draft.notional, 2))

        prior = self._lookup_duplicate(draft.idempotency_key)
        if prior is not None:
            return GuardDecision(draft_id, Verdict.ALLOW, [], audit_id,
                                 draft.idempotency_key, prior.broker_order_id)

        checks = [rule(draft, state, self._limits) for rule in ALL_RULES]
        blocking = [c for c in checks if not c.passed and c.blocking]
        if blocking:
            self._audit.append("verdict_reject", draft_id, audit_id,
                               reasons=[f"{c.rule}: {c.detail}" for c in blocking])
            return GuardDecision(draft_id, Verdict.REJECT, checks, audit_id,
                                 draft.idempotency_key)
        return self._execute(draft, audit_id, checks)

    # -- 内部 ---------------------------------------------------------------
    @contextmanager
    def _key_lock(self, key: str):
        """按 key 加锁。空 key 不加锁（会被 R8 直接拒掉）。

        为什么不用一把全局锁：那会把所有标的的提交串行化，
        高频场景下吞吐直接塌掉。键级锁只锁同一个幂等键。
        """
        if not key:
            yield
            return
        with self._locks_guard:
            lk = self._key_locks.setdefault(key, threading.Lock())
        with lk:
            yield

    def _lookup_duplicate(self, key: str) -> OrderResult | None:
        if not key:
            return None
        local = self._used.get(key)
        if local is not None:
            return local
        remote = self._broker.query_by_idempotency(key)
        if remote is not None:
            self._used[key] = remote
            return remote
        return None

    def _execute(self, draft: ActionDraft, audit_id: str, checks: list) -> GuardDecision:
        order = Order(
            idempotency_key=draft.idempotency_key,
            symbol=draft.symbol,
            side=draft.side,
            shares=draft.shares,
            limit_price=draft.ref_price,
        )
        self._audit.append("submitted", draft.draft_id, audit_id,
                           idempotency_key=draft.idempotency_key,
                           symbol=draft.symbol, side=draft.side, shares=draft.shares)

        timeout = False
        result: OrderResult | None = None

        for attempt in range(1, self._max_retries + 1):
            try:
                result = self._broker.place_order(order)
                break
            except BrokerTimeout as exc:
                # 结果未知：只能回查，绝不重试。
                timeout = True
                result = self._broker.query_by_idempotency(draft.idempotency_key)
                if result is None:
                    result = OrderResult(accepted=False, status="timeout",
                                         idempotency_key=draft.idempotency_key,
                                         error=str(exc))
                self._audit.append("timeout_recovered", draft.draft_id, audit_id,
                                   recovered=result.filled_shares > 0,
                                   filled_shares=result.filled_shares,
                                   broker_order_id=result.broker_order_id)
                break
            except (BrokerRateLimited, BrokerConnectionLost) as exc:
                # 订单没到券商：可以安全重试。但重试前也查一次，
                # 防"其实已经到了、只是回执丢了"这种半吊子情况。
                self._audit.append("retryable_error", draft.draft_id, audit_id,
                                   attempt=attempt, error=type(exc).__name__,
                                   message=str(exc))
                prior = self._broker.query_by_idempotency(draft.idempotency_key)
                if prior is not None:
                    result = prior
                    break
                if attempt >= self._max_retries:
                    result = OrderResult(accepted=False, status="unknown",
                                         idempotency_key=draft.idempotency_key,
                                         error=f"retries exhausted after {attempt}: {exc}")
                    break
                time.sleep(self._backoff_base * (2 ** (attempt - 1)))

        assert result is not None, "place_order loop exited without result"
        self._used[draft.idempotency_key] = result
        self._audit.append(
            "filled" if result.accepted else "broker_rejected",
            draft.draft_id, audit_id,
            status=result.status,
            filled_shares=result.filled_shares,
            fill_price=result.fill_price,
            commission=round(result.commission, 2),
            broker_order_id=result.broker_order_id,
            error=result.error,
            after_fault=timeout,
        )
        self._pending.pop(draft.draft_id, None)
        return GuardDecision(draft.draft_id, Verdict.ALLOW, checks, audit_id,
                             draft.idempotency_key)

    def last_result(self, idempotency_key: str) -> OrderResult | None:
        return self._used.get(idempotency_key)
