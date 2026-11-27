"""风控规则。每条都是纯函数：(draft, state, limits) -> CheckResult。

设计取舍（面试会被问）：

1. **卖出不设仓位上限**，但禁止超卖。回撤超限时只禁买入、不禁卖出——
   减仓本身就是风控手段，拦卖出等于把风险锁死在账户里。

2. **状态新鲜度单独校验**。`state.trading_day` 与 `state.now` 的日期不一致时
   直接拒单。这防的是"用昨天的账户快照做今天的决策"这类沉默错误。

3. **不做"现在是交易时间"的应用层判断**（原架构笔记里那条）。
   本项目仍然做，但理由不同：**这里是模拟盘，没有券商替我们兜底**。
   真实上线时这条应该交给券商，自己只做兜底。这一点写进 README。
"""
from __future__ import annotations

from .models import AccountState, ActionDraft, CheckResult, RiskLimits, parse_session


def check_lot_and_positive(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R1 股数必须为正且是整手。"""
    if draft.shares <= 0:
        return CheckResult("R1.lot_size", False, f"shares must be > 0, got {draft.shares}")
    if draft.shares % limits.lot_size != 0:
        return CheckResult("R1.lot_size", False,
                           f"shares={draft.shares} is not a multiple of {limits.lot_size}")
    if draft.ref_price <= 0:
        return CheckResult("R1.lot_size", False, f"ref_price must be > 0, got {draft.ref_price}")
    return CheckResult("R1.lot_size", True, f"shares={draft.shares}")


def check_position_cap(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R2 买入后单票占比不得超限。卖出不适用。"""
    if draft.side != "buy":
        return CheckResult("R2.position_cap", True, "n/a for sell")

    equity = state.equity()
    if equity <= 0:
        return CheckResult("R2.position_cap", False, "account equity <= 0")

    after = state.position_value(draft.symbol) + draft.notional
    ratio = after / equity
    if ratio > limits.max_position_pct + 1e-9:
        return CheckResult(
            "R2.position_cap", False,
            f"{draft.symbol} would be {ratio:.2%} of equity, limit {limits.max_position_pct:.2%}",
        )
    return CheckResult("R2.position_cap", True, f"after={ratio:.2%}")


def check_no_oversell(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R3 卖出数量不得超过持仓（P2 不允许做空）。"""
    if draft.side != "sell":
        return CheckResult("R3.no_oversell", True, "n/a for buy")
    held = state.positions.get(draft.symbol, 0)
    if draft.shares > held:
        return CheckResult("R3.no_oversell", False,
                           f"sell {draft.shares} > held {held} for {draft.symbol}")
    if not limits.allow_shorts and held <= 0:
        return CheckResult("R3.no_oversell", False, f"no position in {draft.symbol}")
    return CheckResult("R3.no_oversell", True, f"sell {draft.shares} <= held {held}")


def check_order_size(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R4 单笔成交额占比上限。买卖都查。"""
    equity = state.equity()
    if equity <= 0:
        return CheckResult("R4.order_size", False, "account equity <= 0")
    ratio = draft.notional / equity
    if ratio > limits.max_single_order_pct + 1e-9:
        return CheckResult(
            "R4.order_size", False,
            f"order {draft.notional:,.0f} is {ratio:.2%} of equity, limit {limits.max_single_order_pct:.2%}",
        )
    return CheckResult("R4.order_size", True, f"order={ratio:.2%}")


def check_cash_buffer(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R5 买入后必须保留现金缓冲。卖出不适用。"""
    if draft.side != "buy":
        return CheckResult("R5.cash_buffer", True, "n/a for sell")

    need = draft.notional * 1.001   # 预留费用余量
    left = state.cash - need
    floor = state.equity() * limits.min_cash_buffer_pct
    if left < floor:
        return CheckResult(
            "R5.cash_buffer", False,
            f"cash after={left:,.0f} < buffer {floor:,.0f} (cash={state.cash:,.0f}, need={need:,.0f})",
        )
    return CheckResult("R5.cash_buffer", True, f"cash after={left:,.0f} >= {floor:,.0f}")


def check_daily_drawdown(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R6 单日回撤超限时禁止开新仓。**卖出永远放行**（减仓是风控手段）。"""
    dd = state.drawdown_from_open()
    if draft.side == "buy" and dd > limits.max_daily_drawdown_pct + 1e-9:
        return CheckResult(
            "R6.daily_drawdown", False,
            f"daily drawdown {dd:.2%} > limit {limits.max_daily_drawdown_pct:.2%}, buy blocked",
        )
    if draft.side == "sell" and dd > limits.max_daily_drawdown_pct + 1e-9:
        return CheckResult("R6.daily_drawdown", True,
                           f"drawdown {dd:.2%} breached but sell is always allowed")
    return CheckResult("R6.daily_drawdown", True, f"drawdown={dd:.2%}")


def check_trading_window(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R7 交易时段 + 状态新鲜度。"""
    if state.now.date() != state.trading_day:
        return CheckResult(
            "R7.trading_window", False,
            f"stale state: state.trading_day={state.trading_day} but now={state.now.date()}",
        )
    t = state.now.time()
    for start_s, end_s in limits.sessions:
        if parse_session(start_s) <= t <= parse_session(end_s):
            return CheckResult("R7.trading_window", True, f"{t.strftime('%H:%M')} in session")
    spans = ", ".join(f"{a}-{b}" for a, b in limits.sessions)
    return CheckResult("R7.trading_window", False,
                       f"{t.strftime('%H:%M')} outside sessions [{spans}]")


def check_idempotency_shape(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> CheckResult:
    """R8 幂等键的形状。是否重复使用由网关查表判定。"""
    key = (draft.idempotency_key or "").strip()
    if not key:
        return CheckResult("R8.idempotency_key", False, "idempotency_key is empty")
    if len(key) < 8:
        return CheckResult("R8.idempotency_key", False,
                           f"idempotency_key too short ({len(key)} chars, need >= 8)")
    if len(key) > 128:
        return CheckResult("R8.idempotency_key", False, "idempotency_key too long (>128)")
    return CheckResult("R8.idempotency_key", True, f"key={key[:12]}...")


ALL_RULES = (
    check_lot_and_positive,
    check_position_cap,
    check_no_oversell,
    check_order_size,
    check_cash_buffer,
    check_daily_drawdown,
    check_trading_window,
    check_idempotency_shape,
)


def needs_manual_confirm(draft: ActionDraft, state: AccountState, limits: RiskLimits) -> bool:
    """动作分级：单笔超过阈值的高危动钱动作，必须人工确认。"""
    equity = state.equity()
    if equity <= 0:
        return True
    return draft.notional / equity > limits.manual_confirm_above_pct
