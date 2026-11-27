"""硬风控网关。

**全系统只有本包允许 import `fintrace.broker`。**
其他任何模块（engine / agent / data / cli）都拿不到下单接口。
这条边界由 `tests/test_boundary.py` 静态断言。
"""
from .audit import AuditEvent, AuditLog
from .gateway import RiskGateway
from .models import (
    AccountState,
    ActionDraft,
    CheckResult,
    GuardDecision,
    RiskLimits,
    Verdict,
)
from .rules import ALL_RULES

__all__ = [
    "RiskGateway",
    "RiskLimits",
    "ActionDraft",
    "AccountState",
    "CheckResult",
    "GuardDecision",
    "Verdict",
    "AuditLog",
    "AuditEvent",
    "ALL_RULES",
]
