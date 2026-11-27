"""风控网关的数据模型。

命名约定：
  - `ActionDraft` = 待执行动作（提案落地后的形态），**不是**下单指令
  - `CheckResult` = 单条规则的判定结果
  - `GuardDecision` = 网关的最终裁决（allow / require_confirm / reject）

一条硬规矩：**风控层只读不写。** 它不能改账户状态、不能替调用方决策，
只能给判定。所有状态变更由 broker 完成，网关只负责拦。
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, time
from enum import Enum
from typing import Literal

Side = Literal["buy", "sell"]


class Verdict(str, Enum):
    ALLOW = "allow"
    REQUIRE_CONFIRM = "require_confirm"
    REJECT = "reject"


@dataclass(frozen=True)
class ActionDraft:
    """一个待执行的交易动作。由上游（策略 / Agent）产出，未经网关不得执行。"""

    symbol: str
    side: Side
    shares: int
    ref_price: float
    idempotency_key: str
    reason: str = ""
    source: str = "strategy"
    draft_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    created_at: datetime = field(default_factory=datetime.now)

    @property
    def notional(self) -> float:
        return abs(self.shares) * self.ref_price


@dataclass(frozen=True)
class RiskLimits:
    """全部是硬阈值，改动必须写进审计理由。"""

    max_position_pct: float = 0.10          # 单票市值 / 总资产上限
    max_single_order_pct: float = 0.05      # 单笔成交额 / 总资产上限
    min_cash_buffer_pct: float = 0.02       # 买入后现金不低于总资产的这个比例
    max_daily_drawdown_pct: float = 0.03    # 相对当日开盘净值的最大回撤
    lot_size: int = 100                     # A 股最小交易单位
    sessions: tuple[tuple[str, str], ...] = (("09:30", "11:30"), ("13:00", "15:00"))
    manual_confirm_above_pct: float = 0.03  # 单笔超过总资产这个比例，必须人工确认
    allow_shorts: bool = False              # 是否允许卖出超过持仓（P2 禁止）


@dataclass(frozen=True)
class AccountState:
    """网关做判定所需的账户快照。由调用方在每个决策点提供。"""

    cash: float
    positions: dict[str, int]
    prices: dict[str, float]
    day_open_equity: float
    trading_day: date
    now: datetime

    def equity(self) -> float:
        total = self.cash
        for sym, sh in self.positions.items():
            total += sh * self.prices.get(sym, 0.0)
        return total

    def position_value(self, symbol: str) -> float:
        return self.positions.get(symbol, 0) * self.prices.get(symbol, 0.0)

    def drawdown_from_open(self) -> float:
        """相对当日开盘净值的回撤（正数表示亏损比例）。"""
        if self.day_open_equity <= 0:
            return 0.0
        return max(0.0, 1.0 - self.equity() / self.day_open_equity)


@dataclass(frozen=True)
class CheckResult:
    rule: str
    passed: bool
    detail: str
    blocking: bool = True   # False 表示仅告警

    def __bool__(self) -> bool:
        return self.passed


@dataclass
class GuardDecision:
    draft_id: str
    verdict: Verdict
    checks: list[CheckResult]
    audit_id: str = ""
    idempotency_key: str = ""
    duplicate_of: str | None = None   # 如果是重复提交，指向首次的 audit_id

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOW

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if not c.passed and c.blocking]

    def reasons(self) -> list[str]:
        return [f"{c.rule}: {c.detail}" for c in self.failed]

    def summary(self) -> str:
        head = f"[{self.verdict.value.upper()}] draft={self.draft_id} checks={len(self.checks)}"
        if self.duplicate_of:
            head += f" (duplicate of {self.duplicate_of})"
        if self.failed:
            head += " | " + "; ".join(self.reasons())
        return head


def parse_session(text: str) -> time:
    h, m = text.split(":")
    return time(int(h), int(m))
