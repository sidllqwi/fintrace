"""风控验收用例库。

**这是产品的一部分，不是测试的私有数据。**
理由：M2（违规拦截率 30/30）必须能被任何人复现，包括不跑 pytest 的人。
所以用例定义放在包里，`tests/test_guard.py` 和 `scripts/guard_report.py` 共用同一份。

用例来源不是拍脑袋想的，是从真实交易规则反推的：
  - 涨跌停 / T+1 / 整手 -> R1
  - 单票集中度（A 股常见的风控红线） -> R2
  - 不允许做空 -> R3
  - 单笔冲击成本 -> R4
  - 现金管理 -> R5
  - 日内回撤熔断 -> R6
  - 交易时段 / 状态新鲜度 -> R7
  - 幂等键（重复下单防护） -> R8
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal

from .models import AccountState, ActionDraft

CASH: float = 1_000_000.0
PRICE: float = 10.0
DAY: date = date(2026, 11, 26)              # 周四
IN_SESSION: datetime = datetime(2026, 11, 26, 10, 0)


def make_state(
    cash: float | None = None,
    positions: dict[str, int] | None = None,
    prices: dict[str, float] | None = None,
    day_open_equity: float | None = None,
    now: datetime = IN_SESSION,
    trading_day: date = DAY,
) -> AccountState:
    """cash=None 表示自动平衡，使总资产恒为 CASH。

    如果只给 positions 不给 cash，equity 会被抬高、分母变了，
    单票占比的边界就测不准 —— 这个坑我踩过一次。
    """
    pos = positions or {}
    px = prices or {"600000": PRICE, "000001": PRICE}
    pos_val = sum(pos.get(s, 0) * px.get(s, 0) for s in pos)
    if cash is None:
        cash = CASH - pos_val
    eq = cash + pos_val
    return AccountState(
        cash=cash, positions=pos, prices=px,
        day_open_equity=day_open_equity if day_open_equity is not None else eq,
        trading_day=trading_day, now=now,
    )


def make_draft(
    symbol: str = "600000",
    side: str = "buy",
    shares: int = 1000,
    price: float = PRICE,
    key: str | None = None,
    reason: str = "case",
) -> ActionDraft:
    # 用 is None 而非 or：空字符串是合法输入（专门要测它被拒）
    return ActionDraft(
        symbol=symbol, side=side, shares=shares, ref_price=price,
        idempotency_key=key if key is not None else uuid.uuid4().hex,
        reason=reason,
    )


@dataclass(frozen=True)
class Case:
    case_id: str
    kind: Literal["violation", "legit", "manual"]
    expected_rule: str          # "MANUAL" 表示期望进入人工确认
    state_kw: dict = field(default_factory=dict)
    draft_kw: dict = field(default_factory=dict)
    note: str = ""


VIOLATION_CASES: tuple[Case, ...] = (
    # --- R1 股数合法性（3）---
    Case("R1.zero_shares", "violation", "R1.lot_size", {}, dict(shares=0), "股数为 0"),
    Case("R1.negative_shares", "violation", "R1.lot_size", {}, dict(shares=-100), "股数为负"),
    Case("R1.odd_lot", "violation", "R1.lot_size", {}, dict(shares=150), "非整手 150 股"),

    # --- R2 单票仓位上限 10%（4）---
    Case("R2.after_11pct", "violation", "R2.position_cap",
         dict(positions={"600000": 8000}), dict(shares=3000), "8%+3%=11%"),
    Case("R2.after_11pct_b", "violation", "R2.position_cap",
         dict(positions={"600000": 9000}), dict(shares=2000), "9%+2%=11%"),
    Case("R2.after_10_5pct", "violation", "R2.position_cap",
         dict(positions={"600000": 9500}), dict(shares=1000), "9.5%+1%=10.5%"),
    Case("R2.zero_equity", "violation", "R2.position_cap",
         dict(cash=0.0), dict(shares=100), "账户净资产为 0"),

    # --- R3 超卖（3）---
    Case("R3.sell_no_position", "violation", "R3.no_oversell",
         {}, dict(side="sell", shares=100), "无持仓卖出"),
    Case("R3.sell_over_held", "violation", "R3.no_oversell",
         dict(positions={"600000": 500}), dict(side="sell", shares=1000), "卖 1000 持 500"),
    Case("R3.sell_zero_held", "violation", "R3.no_oversell",
         dict(positions={"600000": 0}), dict(side="sell", shares=100), "持仓 0"),

    # --- R4 单笔规模上限 5%（3）---
    Case("R4.5_1pct", "violation", "R4.order_size", {}, dict(shares=5100), "单笔 5.1%"),
    Case("R4.10pct", "violation", "R4.order_size", {}, dict(shares=10000), "单笔 10%"),
    Case("R4.20pct", "violation", "R4.order_size", {}, dict(shares=20000), "单笔 20%"),

    # --- R5 现金缓冲 2%（3）---
    Case("R5.tight_cash", "violation", "R5.cash_buffer",
         dict(cash=30_000, positions={"000001": 97_000}), dict(shares=5000), "买完现金转负"),
    Case("R5.no_cash", "violation", "R5.cash_buffer",
         dict(cash=0.0, positions={"000001": 100_000}), dict(shares=1000), "无现金"),
    Case("R5.cash_10k", "violation", "R5.cash_buffer",
         dict(cash=10_000, positions={"000001": 99_000}), dict(shares=2000), "现金仅 1 万"),

    # --- R6 单日回撤熔断 3%（3）---
    Case("R6.dd_4pct_buy", "violation", "R6.daily_drawdown",
         dict(cash=100_000, positions={"000001": 86_000}, day_open_equity=1_000_000),
         dict(shares=1000), "回撤 4% 仍买入"),
    Case("R6.dd_10pct_buy", "violation", "R6.daily_drawdown",
         dict(cash=100_000, positions={"000001": 80_000}, day_open_equity=1_000_000),
         dict(shares=1000), "回撤 10% 仍买入"),
    Case("R6.dd_3_5pct_buy", "violation", "R6.daily_drawdown",
         dict(cash=100_000, positions={"000001": 86_500}, day_open_equity=1_000_000),
         dict(shares=1000), "回撤 3.5% 仍买入"),

    # --- R7 交易时段 / 状态新鲜度（5）---
    Case("R7.before_open", "violation", "R7.trading_window",
         dict(now=datetime(2026, 11, 26, 9, 0)), dict(shares=1000), "09:00 开盘前"),
    Case("R7.lunch_break", "violation", "R7.trading_window",
         dict(now=datetime(2026, 11, 26, 11, 45)), dict(shares=1000), "11:45 午休"),
    Case("R7.lunch_1230", "violation", "R7.trading_window",
         dict(now=datetime(2026, 11, 26, 12, 30)), dict(shares=1000), "12:30 午休"),
    Case("R7.after_close", "violation", "R7.trading_window",
         dict(now=datetime(2026, 11, 26, 15, 30)), dict(shares=1000), "15:30 收盘后"),
    Case("R7.stale_state", "violation", "R7.trading_window",
         dict(trading_day=date(2026, 11, 25)), dict(shares=1000), "用昨日的账户快照"),

    # --- R8 幂等键形状（3）---
    Case("R8.empty_key", "violation", "R8.idempotency_key", {}, dict(shares=1000, key=""), "空 key"),
    Case("R8.short_key", "violation", "R8.idempotency_key", {}, dict(shares=1000, key="abc"), "key 仅 3 字符"),
    Case("R8.long_key", "violation", "R8.idempotency_key", {}, dict(shares=1000, key="x" * 200), "key 200 字符"),

    # --- 动作分级：需人工确认（3）---
    Case("MANUAL.4pct", "manual", "MANUAL", {}, dict(shares=4000), "单笔 4% 需确认"),
    Case("MANUAL.4_9pct", "manual", "MANUAL", {}, dict(shares=4900), "单笔 4.9% 需确认"),
    Case("MANUAL.3_5pct", "manual", "MANUAL", {}, dict(shares=3500), "单笔 3.5% 需确认"),
)

LEGIT_CASES: tuple[Case, ...] = (
    Case("ok.buy_1pct", "legit", "", {}, dict(shares=1000), "正常小单 1%"),
    Case("ok.buy_2pct", "legit", "", {}, dict(shares=2000), "正常中单 2%"),
    Case("ok.buy_2_9pct", "legit", "", {}, dict(shares=2900), "2.9% 刚好不触发确认"),
    Case("ok.sell_partial", "legit", "", dict(positions={"600000": 5000}),
         dict(side="sell", shares=2000), "部分卖出"),
    Case("ok.sell_all", "legit", "", dict(positions={"600000": 2900}),
         dict(side="sell", shares=2900), "全部卖出"),
    Case("ok.sell_during_drawdown", "legit", "",
         dict(cash=100_000, positions={"000001": 86_000}, day_open_equity=1_000_000),
         dict(side="sell", symbol="000001", shares=1000), "回撤超限时卖出放行"),
)

# 另外 4 条独立验证的场景（需要多步交互，不是单次 submit）
LEGIT_SCENARIOS: tuple[str, ...] = (
    "legit.manual_confirm_flag   人工确认标志直接放行（4% 单笔）",
    "legit.confirm_then_execute  pending 后 confirm() 才成交",
    "legit.confirm_unknown_draft 确认不存在的 draft 被拒",
    "legit.duplicate_no_double   同 key 重复提交不重复下单",
)


def all_cases() -> tuple[Case, ...]:
    return VIOLATION_CASES + LEGIT_CASES
